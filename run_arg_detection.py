"""Run HammingMark clean-text experiments or detect a standalone continuation."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path

from hammingmark.data import load_prompts
from hammingmark.hashing import HashCodeTable, SentenceEncoder
from hammingmark.metrics import detection_metrics
from hammingmark.watermark import HammingMark, WatermarkConfig


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--mode", choices=["experiment", "detect"], default="experiment")
    parser.add_argument("--hash_code_path", required=True, help="Projection table from build_hash_code.py")
    parser.add_argument("--sbert_model_path", help="Relocated copy of the same encoder used to build the table")
    parser.add_argument("--encoder_device", default="cpu")
    parser.add_argument("--model_path", help="Causal LM directory or Hugging Face ID (experiment mode)")
    parser.add_argument("--dataset_path")
    parser.add_argument("--dataset_type", choices=["c4", "booksum", "multinews", "eli5", "jsonl", "json", "csv"], default="c4")
    parser.add_argument("--prompt_field", help="Override preset; dotted paths supported")
    parser.add_argument("--global_prompt", help="Override dataset-specific instruction prefix")
    parser.add_argument("--max_samples", type=int, default=100)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--device_map", default=None, help="For example auto, to dispatch a large model with Accelerate")
    parser.add_argument("--torch_dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--min_new_tokens", type=int, default=200)
    parser.add_argument("--max_new_tokens", type=int, default=210)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--no_repeat_ngram_size", type=int, default=4)
    parser.add_argument("--use_chat_template", action="store_true")
    parser.add_argument("--system_prompt", default="")
    parser.add_argument("--seed", type=int, default=42, help="Generation seed; independent from the persisted SimHash seed")
    parser.add_argument("--accept_min_match_bits", type=int, default=6)
    parser.add_argument("--detect_min_match_bits", type=int, default=None, help="Default: same as accept_min_match_bits")
    parser.add_argument("--detect_mode", choices=["edge_vote", "global_bits"], default="edge_vote")
    parser.add_argument("--detect_threshold", type=float, default=0.75, help="Fixed binary decision threshold; ROC metrics use score distributions")
    parser.add_argument("--max_resample", type=int, default=16)
    parser.add_argument("--min_gen_sentences", type=int, default=5)
    parser.add_argument("--min_sent_tokens", type=int, default=15)
    parser.add_argument("--sentence_max_new_tokens", "--detect_max_new_tokens", dest="sentence_max_new_tokens", type=int, default=128)
    parser.add_argument("--target_fpr", type=float, default=0.01)
    text = parser.add_mutually_exclusive_group()
    text.add_argument("--text", help="Continuation only, for detect mode")
    text.add_argument("--text_file", help="UTF-8 continuation file, for detect mode")
    parser.add_argument("--output_dir", default="results/hammingmark")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def validate_args(args, parser):
    if args.mode == "experiment" and (not args.model_path or not args.dataset_path):
        parser.error("experiment mode requires --model_path and --dataset_path")
    if args.mode == "detect" and args.text is None and args.text_file is None:
        parser.error("detect mode requires --text or --text_file")
    if args.max_samples <= 0 or args.start_index < 0 or not 0 <= args.seed < 2**32:
        parser.error("Require max_samples > 0, start_index >= 0, and 0 <= seed < 2**32")
    if not 0 <= args.target_fpr <= 1:
        parser.error("target_fpr must be between 0 and 1")
    if not 0 <= args.min_new_tokens <= args.max_new_tokens or args.max_new_tokens <= 0:
        parser.error("Require 0 <= min_new_tokens <= max_new_tokens and max_new_tokens > 0")
    if args.temperature <= 0 or not 0 < args.top_p <= 1 or args.top_k < 0 or args.no_repeat_ngram_size < 0:
        parser.error("Invalid decoding parameters")
    if args.system_prompt and not args.use_chat_template:
        parser.error("--system_prompt requires --use_chat_template")


def make_watermark(args, table):
    config = WatermarkConfig(
        accept_min_match_bits=args.accept_min_match_bits,
        detect_min_match_bits=(args.accept_min_match_bits if args.detect_min_match_bits is None
                               else args.detect_min_match_bits),
        detect_mode=args.detect_mode, detect_threshold=args.detect_threshold,
        max_resample=args.max_resample, min_gen_sentences=args.min_gen_sentences,
        min_sent_tokens=args.min_sent_tokens, sentence_max_new_tokens=args.sentence_max_new_tokens,
    )
    config.validate(table.hash_bits)
    model_path = args.sbert_model_path or table.metadata["sbert_model_path"]
    encoder = SentenceEncoder(model_path, table.metadata["encoder_format"],
                              args.encoder_device, args.local_files_only)
    return HammingMark(encoder, table, config)


def write_json(path, value):
    with Path(path).open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def run_experiment(args, watermark, generator, output_dir):
    from transformers import set_seed

    prompts = load_prompts(args.dataset_path, args.dataset_type, args.prompt_field,
                           args.global_prompt, args.start_index, args.max_samples)
    fields = ["id", "prompt"]
    for prefix in ("watermark", "unwatermark"):
        fields.extend(f"{prefix}_{name}" for name in (
            "text", "score", "is_watermarked", "num_scored_edges", "num_generated_tokens",
            "num_fallback_edges", "num_sampling_attempts"))
    positive, negative, short_texts = [], [], 0
    fallback_edges = 0
    with (output_dir / "evaluation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for number, (index, prompt) in enumerate(prompts, start=1):
            row = {"id": index, "prompt": prompt}
            for phase, prefix in enumerate(("watermark", "unwatermark")):
                set_seed((args.seed + 2 * index + phase) % 2**32)
                generated = watermark.generate(prompt, generator, watermarked=(phase == 0))
                detected = watermark.detect_watermark(generated["text"])
                (positive if phase == 0 else negative).append(detected["score"])
                short_texts += int(detected["num_scored_edges"] == 0)
                fallback_edges += generated["num_fallback_edges"]
                for name in ("text", "num_generated_tokens", "num_fallback_edges", "num_sampling_attempts"):
                    row[f"{prefix}_{name}"] = generated[name]
                for name in ("score", "is_watermarked", "num_scored_edges"):
                    row[f"{prefix}_{name}"] = detected[name]
            writer.writerow(row)
            stream.flush()
            print(f"[{number}/{len(prompts)}] id={index} watermark={row['watermark_score']:.4f} "
                  f"unwatermark={row['unwatermark_score']:.4f}", flush=True)
    metrics = detection_metrics(positive, negative, args.target_fpr)
    # Always report the requested TPR@1%, even when target_fpr is overridden.
    metrics["tpr_at_1pct_fpr"] = detection_metrics(positive, negative, 0.01)["tpr_at_target_fpr"]
    metrics["num_texts_without_scored_edges"] = short_texts
    metrics["num_fallback_edges"] = fallback_edges
    write_json(output_dir / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    output_dir = Path(args.output_dir)
    outputs = [output_dir / "config.json"] + ([output_dir / "detection.json"] if args.mode == "detect"
                                              else [output_dir / "evaluation.csv", output_dir / "metrics.json"])
    inputs = [args.hash_code_path, args.dataset_path, args.text_file]
    input_paths = {Path(p).resolve() for p in inputs if p}
    for path in outputs:
        if path.resolve() in input_paths:
            parser.error(f"Output must not overwrite an input file: {path}")
        if path.exists() and not args.overwrite:
            parser.error(f"Output exists: {path}; choose a new output_dir or use --overwrite")
    table = HashCodeTable.load(args.hash_code_path)
    watermark = make_watermark(args, table)
    # Fail on missing NLTK assets before loading a large generator.
    watermark.split_sentences("Sentence boundary check.")
    if args.mode == "experiment":
        load_prompts(args.dataset_path, args.dataset_type, args.prompt_field,
                     args.global_prompt, args.start_index, args.max_samples)
    output_dir.mkdir(parents=True, exist_ok=True)
    versions = {}
    for package in ("torch", "transformers", "sentence-transformers", "numpy", "nltk", "scikit-learn"):
        versions[package] = importlib.metadata.version(package)
    write_json(output_dir / "config.json", {
        "algorithm": "HammingMark", "arguments": vars(args),
        "watermark": watermark.config.to_dict(), "hash_table": table.metadata,
        "hash_code_sha256": hashlib.sha256(Path(args.hash_code_path).read_bytes()).hexdigest(),
        "package_versions": versions,
    })
    if args.mode == "detect":
        text = args.text if args.text is not None else Path(args.text_file).read_text(encoding="utf-8")
        result = watermark.detect_watermark(text)
        write_json(output_dir / "detection.json", result)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        from hammingmark.generation import load_generator

        run_experiment(args, watermark, load_generator(args), output_dir)
    print(f"Saved to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
