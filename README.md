# HammingMark

[![arXiv](https://img.shields.io/badge/arXiv-2609.37218-b31b1b.svg)](https://arxiv.org/abs/2609.37218)
![ICLR 2027](https://img.shields.io/badge/ICLR%202027-Accepted-brightgreen.svg)

🎉 **Accepted to ICLR 2027.**

Official implementation of **[Beyond Semantic Narrowing: Robust and Efficient LLM Watermarking with Hamming Neighborhoods](https://arxiv.org/abs/2609.37218)**.

📝 Build the hash table → embed watermarks → detect and evaluate **TPR@1% FPR / AUC**.

## 🛠️ 1. Environment Setup

Use Python 3.10 and run the following commands from the repository root:

```bash
conda create -n hammingmark python=3.10 -y
conda activate hammingmark
python -m pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab
```

Already using a MarkLLM environment? Run `conda activate markllm` instead of creating a new environment, then run the installation commands above.

Prepare a generation model and the SemStamp SBERT encoder, then replace the paths below:

```bash
export MODEL=/path/to/Mistral-7B-Instruct-v0.2
export SBERT=/path/to/AbeHouSemStamp-c4-sbert
export HASH_TABLE=artifacts/simhash_8bit_seed42.npz
export CUDA_VISIBLE_DEVICES=0
```

You can replace the generator with Qwen2.5-7B-Instruct or another compatible Hugging Face causal language model. Model weights must be obtained separately.

## 🚀 2. Run Experiments

### Step 1: Build the Hash Table

```bash
python build_hash_code.py \
  --sbert_model_path "$SBERT" \
  --hash_bits 8 --simhash_seed 42 \
  --hash_code_path "$HASH_TABLE" \
  --local_files_only
```

Build the table once and reuse it for both embedding and detection. Use a new filename when changing the hash length or projection seed.

### Step 2: Generate, Embed, and Detect

```bash
python run_arg_detection.py \
  --model_path "$MODEL" \
  --dataset_type booksum --dataset_path data/booksum.csv \
  --hash_code_path "$HASH_TABLE" \
  --max_samples 100 --start_index 0 \
  --min_new_tokens 200 --max_new_tokens 210 \
  --accept_min_match_bits 6 --detect_min_match_bits 6 \
  --detect_mode edge_vote --max_resample 16 \
  --device cuda:0 --torch_dtype float16 \
  --seed 42 --local_files_only \
  --output_dir results/mistral_booksum
```

The script generates paired watermarked and unwatermarked texts, runs detection, and computes the metrics.

**Switch datasets:** change `--dataset_type` and `--dataset_path`.

| Dataset | `--dataset_type` | `--dataset_path` |
| --- | --- | --- |
| BookSum | `booksum` | `data/booksum.csv` |
| Multi-News | `multinews` | `data/multi_news.jsonl` |
| ELI5 | `eli5` | `data/eli5.jsonl` |
| C4 | `c4` | `/path/to/processed_c4.json` |
| Custom JSONL | `jsonl` | `/path/to/custom.jsonl` |

Datasets are **not included** in this repository. Prepare them locally at the paths above. Custom JSONL files should contain one record per line, for example `{"prompt": "Your input text."}`. Use `--prompt_field` to select another field and `--global_prompt` to set an instruction prefix.

**Common options:**

| Argument | Purpose |
| --- | --- |
| `--model_path` | Generation model path |
| `--hash_code_path` | Hash table created in Step 1 |
| `--max_samples` / `--start_index` | Sample count / starting index, beginning at 0 |
| `--min_new_tokens` / `--max_new_tokens` | Generation length range |
| `--accept_min_match_bits` | Matching bits required for embedding; default: `6` |
| `--detect_mode` | `edge_vote` or `global_bits`; default: `edge_vote` |
| `--max_resample` | Maximum candidate attempts per sentence; default: `16` |
| `--seed` | Generation seed, independent of the hash projection seed |

For multi-GPU loading, replace `--device cuda:0` with `--device_map auto`. Add `--use_chat_template` to use the model's chat template.

### 📁 View Results

Results are saved under `--output_dir`:

- `metrics.json`: **`tpr_at_1pct_fpr`** and **`auc`**, along with other detection metrics.
- `evaluation.csv`: generated texts, detection scores, and decisions.
- `config.json`: settings used for the experiment.

Use a separate output directory for each experiment. Add `--overwrite` to replace existing results.

## 🔍 3. Detect Existing Text

No generation model is needed. Provide the hash table and a text file:

```bash
python run_arg_detection.py --mode detect \
  --hash_code_path "$HASH_TABLE" \
  --text_file /path/to/continuation.txt \
  --local_files_only \
  --output_dir results/detection
```

Provide only the generated continuation, without its original prompt. Results are saved to `detection.json`.

For all available options, run `python build_hash_code.py --help` or `python run_arg_detection.py --help`.

## 🚧 Robustness Tests

Robustness tests are coming soon.

## 📚 Citation

```bibtex
@article{sun2026hammingmark,
  title={Beyond Semantic Narrowing: Robust and Efficient LLM Watermarking with Hamming Neighborhoods},
  author={Sun, Zewen and Zhao, Tongyang and Xiang, Liyao and Ma, Mingxuan and Wang, Lingzhe and Li, Zhiyuan},
  journal={arXiv preprint arXiv:2609.37218},
  year={2026},
  note={Accepted to ICLR 2027},
  url={https://arxiv.org/abs/2609.37218}
}
```

---

Built on [MarkLLM](https://github.com/THU-BPM/MarkLLM). See [NOTICE](NOTICE) and [LICENSE](LICENSE) for attribution and licensing information.
