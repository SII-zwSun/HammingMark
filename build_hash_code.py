"""Build the fixed SimHash table and optionally export sentence/code pairs."""

import argparse
import json
from pathlib import Path

from hammingmark.hashing import HashCodeTable, SentenceEncoder, code_string, split_sentences
from hammingmark.data import get_field, iter_records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sbert_model_path", required=True,
                        help="SemStamp SBERT directory or Hugging Face model ID")
    parser.add_argument("--encoder_format", choices=["transformer_mean", "sentence_transformer"],
                        default="transformer_mean")
    parser.add_argument("--hash_bits", type=int, default=8)
    parser.add_argument("--simhash_seed", type=int, default=42)
    parser.add_argument("--hash_code_path", default="artifacts/simhash_8bit.npz")
    parser.add_argument("--encoder_device", default="cpu")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--input_path", help="Optional JSON/JSONL/CSV sentence source")
    parser.add_argument("--text_field", default="prompt")
    parser.add_argument("--codes_output", default="artifacts/sentence_codes.jsonl")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    paths = [args.hash_code_path] + ([args.codes_output] if args.input_path else [])
    for path in paths:
        if Path(path).exists() and not args.overwrite:
            parser.error(f"Output exists: {path}; choose another path or use --overwrite")
    if len({Path(p).resolve() for p in paths}) != len(paths):
        parser.error("Hash table and exported codes need different output paths")
    if args.input_path and Path(args.input_path).resolve() in {Path(p).resolve() for p in paths}:
        parser.error("Outputs must not overwrite input_path")
    if args.hash_bits <= 0 or args.simhash_seed < 0:
        parser.error("hash_bits must be > 0 and simhash_seed must be >= 0")
    encoder = SentenceEncoder(args.sbert_model_path, args.encoder_format,
                              args.encoder_device, args.local_files_only)
    table = HashCodeTable.build(encoder.dimension, args.hash_bits, args.simhash_seed,
                                args.sbert_model_path, args.encoder_format)
    table.save(args.hash_code_path)
    if args.input_path:
        Path(args.codes_output).parent.mkdir(parents=True, exist_ok=True)
        with Path(args.codes_output).open("w", encoding="utf-8") as stream:
            for index, row in enumerate(iter_records(args.input_path)):
                sentences = split_sentences(get_field(row, args.text_field))
                if not sentences:
                    continue
                codes = table.encode(encoder.encode(sentences))
                for sentence_index, (sentence, code) in enumerate(zip(sentences, codes)):
                    stream.write(json.dumps({"id": index, "sentence_index": sentence_index,
                                              "sentence": sentence, "hash_code": code_string(code)},
                                             ensure_ascii=False) + "\n")
    print(json.dumps({"hash_code_path": str(Path(args.hash_code_path).resolve()),
                      **table.metadata}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
