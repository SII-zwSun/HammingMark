# HammingMark

[![arXiv](https://img.shields.io/badge/arXiv-2609.37218-b31b1b.svg)](https://arxiv.org/abs/2609.37218)
![ICLR 2027](https://img.shields.io/badge/ICLR%202027-Accepted-brightgreen.svg)

🎉 **论文已被 ICLR 2027 接收。**

📄 **[Beyond Semantic Narrowing: Robust and Efficient LLM Watermarking with Hamming Neighborhoods](https://arxiv.org/abs/2609.37218)**

📝 主实验代码：构造 hash 表 → 嵌入水印 → 检测并计算 **TPR@1% FPR / AUC**。

## 🛠️ 1. 配置环境

使用 Python 3.10，在仓库根目录执行：

```bash
conda create -n hammingmark python=3.10 -y
conda activate hammingmark
python -m pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab
```

已有 MarkLLM 环境时，可跳过创建环境，使用 `conda activate markllm`，再执行上面的安装命令。

准备好生成模型与 SemStamp 的 SBERT 编码器，将下面的路径替换为实际位置：

```bash
export MODEL=/path/to/Mistral-7B-Instruct-v0.2
export SBERT=/path/to/AbeHouSemStamp-c4-sbert
export HASH_TABLE=artifacts/simhash_8bit_seed42.npz
export CUDA_VISIBLE_DEVICES=0
```

生成模型可换成 Qwen2.5-7B-Instruct 等 Hugging Face 因果语言模型。模型权重需自行准备。

## 🚀 2. 运行实验

### 第一步：构造 hash 表

```bash
python build_hash_code.py \
  --sbert_model_path "$SBERT" \
  --hash_bits 8 --simhash_seed 42 \
  --hash_code_path "$HASH_TABLE" \
  --local_files_only
```

生成的 hash 表供嵌入和检测共用，只需构造一次。更改位数或 hash 随机种子时，请使用新的文件名。

### 第二步：生成、嵌入与检测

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

程序自动生成水印文本与无水印文本，完成检测并输出指标。

**切换数据集：** 修改 `--dataset_type` 和 `--dataset_path`。

| 数据集 | `--dataset_type` | `--dataset_path` |
| --- | --- | --- |
| BookSum | `booksum` | `data/booksum.csv` |
| Multi-News | `multinews` | `data/multi_news.jsonl` |
| ELI5 | `eli5` | `data/eli5.jsonl` |
| C4 | `c4` | `/path/to/processed_c4.json`，需自行准备 |
| 自定义 JSONL | `jsonl` | `/path/to/custom.jsonl`，每行包含 `prompt` 字段 |

数据集需自行准备，并放到表中对应路径；公开仓库不包含数据集文件。自定义 JSONL 每行格式为 `{"prompt": "Your input text."}`。字段可通过 `--prompt_field` 指定，提示词前缀可通过 `--global_prompt` 设置。

**常用参数：**

| 参数 | 用途 |
| --- | --- |
| `--model_path` | 生成模型路径 |
| `--hash_code_path` | 第一步生成的 hash 表路径 |
| `--max_samples` / `--start_index` | 样本数 / 起始位置，从 0 开始 |
| `--min_new_tokens` / `--max_new_tokens` | 生成长度范围 |
| `--accept_min_match_bits` | 嵌入时的匹配位数，默认 `6` |
| `--detect_mode` | `edge_vote` 或 `global_bits`，默认 `edge_vote` |
| `--max_resample` | 每句最多采样次数，默认 `16` |
| `--seed` | 文本生成随机种子，与构造 hash 表的种子独立 |

多 GPU 加载可将 `--device cuda:0` 替换为 `--device_map auto`。需要模型的聊天模板时，添加 `--use_chat_template`。

### 📁 查看结果

结果保存在 `--output_dir` 指定的目录：

- `metrics.json`：**`tpr_at_1pct_fpr`** 和 **`auc`** 等检测指标。
- `evaluation.csv`：生成文本、检测分数和判定结果。
- `config.json`：本次实验的参数配置。

不同实验请使用不同输出目录；覆盖已有结果时添加 `--overwrite`。

## 🔍 3. 单独检测文本

不需要加载生成模型，只需提供 hash 表和待检测文本：

```bash
python run_arg_detection.py --mode detect \
  --hash_code_path "$HASH_TABLE" \
  --text_file /path/to/continuation.txt \
  --local_files_only \
  --output_dir results/detection
```

文本中不要包含原始 prompt。检测结果保存在 `detection.json`。

更多参数可通过 `python build_hash_code.py --help` 和 `python run_arg_detection.py --help` 查看。

## 🚧 鲁棒性测试

Robustness tests are coming soon.

## 📚 引用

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

基于 [MarkLLM](https://github.com/THU-BPM/MarkLLM) 整理，第三方声明与许可证见 [NOTICE](NOTICE) 和 [LICENSE](LICENSE)。
