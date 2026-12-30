"""HammingMark embedding and text-only detection (paper Sections 3.2 and 3.4)."""

from dataclasses import asdict, dataclass

import numpy as np

from .hashing import split_sentences


@dataclass
class WatermarkConfig:
    accept_min_match_bits: int = 6
    detect_min_match_bits: int = 6
    detect_mode: str = "edge_vote"
    detect_threshold: float = 0.75
    max_resample: int = 16
    min_gen_sentences: int = 5
    min_sent_tokens: int = 15
    sentence_max_new_tokens: int = 128

    def validate(self, hash_bits):
        for name in ("accept_min_match_bits", "detect_min_match_bits"):
            if not 0 <= getattr(self, name) <= hash_bits:
                raise ValueError(f"{name} must be between 0 and hash_bits={hash_bits}")
        if self.detect_mode not in {"edge_vote", "global_bits"}:
            raise ValueError("detect_mode must be edge_vote or global_bits")
        if not 0 <= self.detect_threshold <= 1:
            raise ValueError("detect_threshold must be between 0 and 1")
        for name in ("max_resample", "min_gen_sentences", "sentence_max_new_tokens"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.min_sent_tokens < 0 or self.min_sent_tokens > self.sentence_max_new_tokens:
            raise ValueError("min_sent_tokens must be within the sentence token budget")

    def to_dict(self):
        return asdict(self)


class HammingMark:
    def __init__(self, encoder, hash_table, config=None, sentence_splitter=split_sentences):
        self.encoder = encoder
        self.hash_table = hash_table
        self.config = config or WatermarkConfig()
        self.config.validate(hash_table.hash_bits)
        if encoder.dimension != hash_table.matrix.shape[1]:
            raise ValueError("Sentence encoder dimension does not match hash table")
        self.split_sentences = sentence_splitter

    def compute_codes(self, sentences):
        return self.hash_table.encode(self.encoder.encode(sentences))

    def compute_code(self, sentence):
        return self.compute_codes([sentence])[0]

    def detect_watermark(self, text):
        """Score continuation text only. No prompt or generator is required."""
        sentences = self.split_sentences(text)
        matches = []
        if len(sentences) >= 2:
            codes = self.compute_codes(sentences)
            matches = np.sum(codes[:-1] == codes[1:], axis=1).astype(int).tolist()
        edge_passes = [m >= self.config.detect_min_match_bits for m in matches]
        edge_vote = float(np.mean(edge_passes)) if matches else 0.0
        global_bits = float(np.mean(matches) / self.hash_table.hash_bits) if matches else 0.0
        score = edge_vote if self.config.detect_mode == "edge_vote" else global_bits
        return {
            "is_watermarked": bool(matches) and score > self.config.detect_threshold,
            "score": score,
            "edge_vote_score": edge_vote,
            "global_bit_ratio": global_bits,
            "num_sentences": len(sentences),
            "num_scored_edges": len(matches),
            "match_bits": matches,
        }

    def generate(self, prompt, generator, watermarked=True):
        """Rejection sample adjacent sentences; return only the generated continuation.

        After max_resample attempts, retain the *latest* nonempty candidate as
        stated in paper Appendix J. Failed edges remain in detection and metrics.
        Both positive and negative texts use the same sentence generation loop.
        """
        sentences, rows = [], []
        total_tokens, empty_steps, sampling_attempts = 0, 0, 0
        previous_code = None
        cfg = self.config
        while total_tokens < generator.min_new_tokens or len(sentences) < cfg.min_gen_sentences:
            remaining = generator.max_new_tokens - total_tokens
            if remaining <= 0:
                break
            step_max = min(cfg.sentence_max_new_tokens, remaining)
            step_min = min(cfg.min_sent_tokens, step_max)
            attempts = cfg.max_resample if watermarked and previous_code is not None else 1
            candidate, current_code, match_bits = "", None, None
            for attempt in range(1, attempts + 1):
                sampling_attempts += 1
                sampled = generator.sample_sentence(prompt, sentences, step_max, step_min)
                parts = self.split_sentences(sampled)
                if not parts:
                    continue
                sampled = parts[0]
                # Close truncated candidates before hashing and storing them.
                if sampled[-1] not in '.!?。！？"\')]}':
                    sampled += "."
                # Punctuation can add a token after the sampler's hard cap.
                if generator.count_tokens(" ".join([*sentences, sampled])) > generator.max_new_tokens:
                    continue
                candidate = sampled
                current_code = self.compute_code(candidate) if watermarked else None
                if previous_code is None or not watermarked:
                    break
                match_bits = int(np.sum(previous_code == current_code))
                if match_bits >= cfg.accept_min_match_bits:
                    break
            if not candidate:
                empty_steps += 1
                if empty_steps >= 3:
                    break
                continue
            empty_steps = 0
            rows.append({
                "attempts": attempt,
                "match_bits": match_bits,
                "fallback": match_bits is not None and match_bits < cfg.accept_min_match_bits,
            })
            sentences.append(candidate)
            previous_code = current_code
            total_tokens = generator.count_tokens(" ".join(sentences))
        return {
            "text": " ".join(sentences),
            "num_generated_tokens": total_tokens,
            "num_sentences": len(sentences),
            "num_fallback_edges": sum(row["fallback"] for row in rows),
            "num_sampling_attempts": sampling_attempts,
        }
