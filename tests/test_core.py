"""Functional tests; no downloaded models or accelerator required."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from hammingmark.data import load_prompts
from hammingmark.hashing import HashCodeTable
from hammingmark.metrics import detection_metrics
from hammingmark.watermark import HammingMark, WatermarkConfig


def table(bits=8):
    value = HashCodeTable.build(bits, bits, 42, "test-encoder")
    value.matrix = np.eye(bits, dtype=np.float32)
    return value


class Encoder:
    dimension = 8
    values = {
        "Start.": [1] * 8,
        "Close.": [1] * 6 + [-1] * 2,
        "Closer.": [1] * 5 + [-1] * 3,
        "Latest.": [1] * 3 + [-1] * 5,
        "End.": [1] * 3 + [-1] * 3 + [1] * 2,
    }

    def encode(self, sentences):
        return np.array([self.values[s] for s in sentences], dtype=np.float32)


def split(text):
    return [s.strip() + "." for s in text.split(".") if s.strip()]


class Generator:
    min_new_tokens = 2
    max_new_tokens = 2

    def __init__(self, candidates):
        self.candidates = iter(candidates)
        self.calls = []

    def count_tokens(self, text):
        return len(text.split())

    def sample_sentence(self, prompt, sentences, max_new_tokens, min_new_tokens):
        self.calls.append((prompt, list(sentences), max_new_tokens, min_new_tokens))
        return next(self.candidates)


class CoreTests(unittest.TestCase):
    def test_hash_matrix_matches_original_simhash_and_roundtrip(self):
        first = HashCodeTable.build(12, 8, 42, "test-encoder")
        expected = np.random.default_rng(42).standard_normal((8, 12), dtype=np.float32)
        np.testing.assert_array_equal(first.matrix, expected)
        inputs = np.arange(36, dtype=np.float32).reshape(3, 12)
        expected_codes = np.array([(expected @ e >= 0).astype(np.int8) for e in inputs])
        np.testing.assert_array_equal(first.encode(inputs), expected_codes)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "table.npz"
            first.save(path)
            restored = HashCodeTable.load(path)
        np.testing.assert_array_equal(restored.matrix, first.matrix)
        self.assertEqual(restored.metadata, first.metadata)
        with self.assertRaisesRegex(ValueError, "dimension"):
            restored.encode(np.ones(7))

    def test_detection_matches_paper_equations(self):
        wm = HammingMark(Encoder(), table(), sentence_splitter=split)
        result = wm.detect_watermark("Start. Close. End.")
        self.assertEqual(result["match_bits"], [6, 3])
        self.assertEqual(result["edge_vote_score"], 0.5)
        self.assertEqual(result["global_bit_ratio"], 9 / 16)
        self.assertEqual(result["score"], 0.5)
        wm.config.detect_mode = "global_bits"
        self.assertEqual(wm.detect_watermark("Start. Close. End.")["score"], 9 / 16)
        self.assertEqual(wm.detect_watermark("Start.")["num_scored_edges"], 0)
        self.assertFalse(wm.detect_watermark("")["is_watermarked"])

    def test_paper_fallback_keeps_latest_candidate_and_scores_failed_edge(self):
        config = WatermarkConfig(max_resample=2, min_gen_sentences=2,
                                 min_sent_tokens=1, sentence_max_new_tokens=8)
        wm = HammingMark(Encoder(), table(), config, split)
        generator = Generator(["Start.", "Closer.", "Latest."])
        result = wm.generate("PROMPT MUST BE EXCLUDED", generator)
        self.assertEqual(result["text"], "Start. Latest.")
        self.assertEqual(result["num_fallback_edges"], 1)
        self.assertEqual(result["num_sampling_attempts"], 3)
        self.assertEqual(wm.detect_watermark(result["text"])["match_bits"], [3])
        self.assertEqual(generator.calls[0][2:], (2, 1))
        self.assertEqual(generator.calls[-1][2:], (1, 1))

    def test_sampling_accepts_first_valid_candidate_and_negative_samples_once(self):
        cfg = WatermarkConfig(max_resample=4, min_gen_sentences=2, min_sent_tokens=1)
        wm = HammingMark(Encoder(), table(), cfg, split)
        result = wm.generate("prompt", Generator(["Start.", "Latest.", "Close."]))
        self.assertEqual(result["text"], "Start. Close.")
        self.assertEqual(result["num_fallback_edges"], 0)
        negative = wm.generate("prompt", Generator(["Start.", "Latest."]), watermarked=False)
        self.assertEqual(negative["num_sampling_attempts"], 2)
        self.assertEqual(negative["num_fallback_edges"], 0)

    def test_tied_scores_do_not_exceed_fpr_budget(self):
        result = detection_metrics([1, 1], [1, 1], 0.01)
        self.assertEqual(result["auc"], 0.5)
        self.assertEqual(result["tpr_at_target_fpr"], 0)
        self.assertEqual(result["empirical_fpr"], 0)
        self.assertIsNone(result["threshold"])
        perfect = detection_metrics([0.9, 1], [0.1, 0.2])
        self.assertEqual(perfect["auc"], 1)
        self.assertEqual(perfect["tpr_at_target_fpr"], 1)
        limited = detection_metrics([0.5, 0.9], [0.1] * 99 + [0.8])
        self.assertLessEqual(limited["empirical_fpr"], 0.01)
        self.assertEqual(limited["tpr_at_target_fpr"], 1)
        with self.assertRaises(ValueError):
            detection_metrics([float("nan")], [0])

    def test_dataset_formats_presets_and_slicing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for suffix, records in (("jsonl", '{"prompt":"a"}\n{"prompt":"b"}\n'),
                                    ("json", '[{"prompt":"a"},{"prompt":"b"}]'),
                                    ("csv", 'prompt\na\nb\n')):
                path = root / f"dataset.{suffix}"
                path.write_text(records)
                self.assertEqual(load_prompts(path, start_index=1), [(1, "b")])
            path = root / "historical_c4.json"
            path.write_text('{"prompt":"a"}\n{"prompt":"b"}\n')
            self.assertEqual(len(load_prompts(path, "c4")), 2)
            path.write_text(json.dumps({"input": "Why?", "context": "Article", "outputs": ["Answer"]}))
            self.assertEqual(load_prompts(path, "eli5"), [(0, "Please answer the question: Why?")])
            self.assertEqual(load_prompts(path, "multinews", global_prompt=""), [(0, "Article")])
            self.assertEqual(load_prompts(path, "json", prompt_field="outputs.0"), [(0, "Answer")])

    def test_generation_adapter_preserves_sentence_length_parameters(self):
        import torch
        from types import SimpleNamespace
        from hammingmark.generation import SentenceGenerator

        class Tokenizer:
            pad_token_id = 0

            def __call__(self, context, **kwargs):
                return {"input_ids": torch.tensor([[2, 3]]), "attention_mask": torch.ones((1, 2))}

            def decode(self, ids, **kwargs):
                self.decoded = ids.tolist()
                return "Start."

        class Model:
            config = SimpleNamespace(max_position_embeddings=100)

            def get_input_embeddings(self):
                return SimpleNamespace(weight=torch.empty(1))

            def generate(self, **kwargs):
                self.kwargs = kwargs
                return torch.tensor([[2, 3, 4]])

        model, tokenizer = Model(), Tokenizer()
        generator = SentenceGenerator(model, tokenizer)
        self.assertEqual(generator.sample_sentence("prompt", [], 7, 3), "Start.")
        self.assertEqual(model.kwargs["max_new_tokens"], 7)
        self.assertEqual(model.kwargs["min_new_tokens"], 3)
        self.assertEqual(tokenizer.decoded, [4])


if __name__ == "__main__":
    unittest.main()
