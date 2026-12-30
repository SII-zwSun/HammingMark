"""Frozen sentence encoder and the persisted random-hyperplane hash table."""

import json
from pathlib import Path

import numpy as np


class SentenceEncoder:
    def __init__(self, model_path, encoder_format="transformer_mean", device="cpu",
                 local_files_only=False):
        candidate = Path(model_path).expanduser()
        if candidate.is_absolute() or str(model_path).startswith((".", "~")) or candidate.exists():
            if not candidate.is_dir():
                raise FileNotFoundError(f"Sentence encoder directory does not exist: {candidate}")
            model_path = str(candidate)
        from sentence_transformers import SentenceTransformer, models

        if encoder_format == "transformer_mean":
            # Matches the local SemStamp SBERT loading in sentence_latent_chain.py.
            options = {"local_files_only": local_files_only}
            transformer = models.Transformer(str(model_path), model_args=options,
                                             tokenizer_args=options, config_args=options)
            pooling = models.Pooling(transformer.get_word_embedding_dimension(),
                                     pooling_mode_mean_tokens=True)
            self.model = SentenceTransformer(modules=[transformer, pooling], device=device)
        elif encoder_format == "sentence_transformer":
            self.model = SentenceTransformer(str(model_path), device=device,
                                             local_files_only=local_files_only)
        else:
            raise ValueError(f"Unknown encoder format: {encoder_format}")
        self.model.eval()
        self.dimension = int(self.model.get_sentence_embedding_dimension())

    def encode(self, sentences):
        return np.asarray(self.model.encode(sentences, normalize_embeddings=True,
                                           show_progress_bar=False), dtype=np.float32)


class HashCodeTable:
    """W is the hash table: code(sentence) = 1[W @ embedding(sentence) >= 0]."""

    def __init__(self, matrix, metadata):
        self.matrix = np.asarray(matrix, dtype=np.float32)
        self.metadata = dict(metadata)
        if self.matrix.ndim != 2 or min(self.matrix.shape) <= 0:
            raise ValueError("Projection matrix must have shape (hash_bits, embedding_dim)")
        if not np.isfinite(self.matrix).all():
            raise ValueError("Projection matrix must contain finite values")
        if self.metadata.get("format_version") != 1:
            raise ValueError("Unsupported hash table format")
        if (self.metadata.get("hash_bits"), self.metadata.get("embedding_dim")) != self.matrix.shape:
            raise ValueError("Hash table metadata does not match projection shape")
        if self.metadata.get("encoder_format") not in {"transformer_mean", "sentence_transformer"}:
            raise ValueError("Invalid hash table encoder format")
        if not self.metadata.get("sbert_model_path"):
            raise ValueError("Hash table must identify its sentence encoder")

    @property
    def hash_bits(self):
        return self.matrix.shape[0]

    @classmethod
    def build(cls, embedding_dim, hash_bits, seed, sbert_model_path,
              encoder_format="transformer_mean"):
        if embedding_dim <= 0 or hash_bits <= 0 or seed < 0:
            raise ValueError("Dimensions must be positive and seed must be nonnegative")
        rng = np.random.default_rng(seed)
        matrix = rng.standard_normal((hash_bits, embedding_dim), dtype=np.float32)
        return cls(matrix, {
            "format_version": 1,
            "hash_bits": hash_bits,
            "embedding_dim": embedding_dim,
            "simhash_seed": seed,
            "sbert_model_path": str(sbert_model_path),
            "encoder_format": encoder_format,
        })

    def encode(self, embeddings):
        values = np.asarray(embeddings, dtype=np.float32)
        if values.ndim not in (1, 2) or values.shape[-1] != self.matrix.shape[1]:
            raise ValueError("Sentence encoder dimension does not match hash table")
        if not np.isfinite(values).all():
            raise ValueError("Sentence embeddings must be finite")
        return (values @ self.matrix.T >= 0).astype(np.int8)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # File handle prevents numpy from silently appending another .npz suffix.
        with path.open("wb") as stream:
            np.savez_compressed(stream, matrix=self.matrix,
                                metadata=json.dumps(self.metadata, ensure_ascii=False))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["matrix"], json.loads(str(data["metadata"].item())))


def split_sentences(text):
    from nltk.tokenize import sent_tokenize

    text = " ".join((text or "").split())
    if not text:
        return []
    try:
        return [s.strip() for s in sent_tokenize(text, language="english") if s.strip()]
    except LookupError as exc:
        raise RuntimeError("Install sentence boundaries: python -m nltk.downloader punkt punkt_tab") from exc


def code_string(code):
    return "".join(str(int(bit)) for bit in code)
