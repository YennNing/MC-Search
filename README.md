<div align="center">

<img src="assets/MC-Search_Logo.png" alt="MC-Search Logo" width="180" />

<div align="center">
  <h1>
    MC-Search:<br/>
    Evaluating and Enhancing Multimodal Agentic Search with Structured Long Reasoning Chains
  </h1>
</div>


<sub> Multimodal Agentic Search + Long-Horizon Search-Enhanced Reasoning Benchmark</sub>

<br/>

[![Venue](https://img.shields.io/badge/ICLR-2026_Oral-ff6b6b?style=flat&labelColor=2f3542)](https://openreview.net/forum?id=JEGDp1E4OH)

[![Paper](https://img.shields.io/badge/OpenReview-MC--Search-1f6feb?style=flat&labelColor=2f3542)](https://openreview.net/pdf?id=JEGDp1E4OH)
[![Dataset](https://img.shields.io/badge/HuggingFace-YennNing%2FMC--Search-f59e0b?style=flat&labelColor=2f3542)](https://huggingface.co/datasets/YennNing/MC-Search)
[![Project Page](https://img.shields.io/badge/Project-Page-22c55e?style=flat&labelColor=2f3542)](https://mc-search-project.github.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&labelColor=2f3542&logo=python&logoColor=white)](#-installation)

<br/>

[🚀 Quick Start](#-quick-start) •
[📄 paper](#-paper) •
[📦 Dataset](#-dataset-card) •
[🧪 Run Experiments](#-run-experiments) •
[🗂️ Project Structure](#️-project-structure) •
[📝 Citation](#-citation)

</div>

---

## 🔥 Highlights

- **Structured long reasoning chains**: each sample includes ordered sub-questions and intermediate answers via `subqa_chain`.
- **Hybrid multimodal retrieval**: evidence comes from both large-scale text and image knowledge bases.
- **Agentic search setting**: requires iterative retrieval + reasoning, not single-step perception.
- **Unified runner included**: one command line for [`GPT`](https://openai.com/zh-Hans-CN/index/gpt-4-research/), [`Gemini`](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/2-5-flash?hl=zh-cn), [`InternVL`](https://huggingface.co/OpenGVLab/InternVL3_5-8B), [`QwenVL`](https://huggingface.co/collections/Qwen/qwen25-vl)

---

## 📄 paper

- **Title**: [*MC-Search: Evaluating and Enhancing Multimodal Agentic Search with Structured Long Reasoning Chains*](https://openreview.net/forum?id=JEGDp1E4OH
)
- **Venue**: *The Fourteenth International Conference on Learning Representations (ICLR 2026), Oral*

<div align="center">
  <img src="assets/teaser_fig_mc_search.png" alt="MC-Search teaser" width="900" />
</div>

---

## 📦 Dataset Card

### Description

[MC-Search](https://huggingface.co/datasets/YennNing/MC-Search) is a benchmark for **open-world multimodal agentic search**. Models must dynamically retrieve and reason over both text and images across multiple steps, following structured trajectories rather than relying on pre-provided evidence.


### Scale

| Component | Size |
|---|---:|
| Image knowledge base | 10,953 images |
| Document knowledge base | 14,037 passages |
| Reasoning trajectory | Structured `subqa_chain` |

### Load from Hugging Face

```python
from datasets import load_dataset

dataset = load_dataset("YennNing/MC-Search")
example = dataset["train"][0]

print("Question:", example["question"])
print("Sub-questions:", [q["subquestion"] for q in example["subqa_chain"]])
```

### Data Format

| Field | Type | Description |
|---|---|---|
| `index` | `int64` | Sequential unique identifier |
| `image` | `list(image)` | Decoded PIL images for this task |
| `question` | `string` | Complex multi-step multimodal question |
| `answer` | `string` | Ground-truth final answer |
| `image_titles` | `list(string)` | Titles/captions aligned with images |
| `image_ids` | `list(string)` | Original IDs for images |
| `graph_type` | `string` | Reasoning structure type |
| `subqa_chain` | `list(struct)` | Ordered sub-questions + modality + intermediate answers |


### Comparison
<div align="center">
  <img src="assets/datacard.png" alt="MC-Search Data Card" width="900" />
</div>

---

## ⚙️ Installation

```bash
# 1) Create environment (recommended)
conda create -n mc-search python=3.10 -y
conda activate mc-search

# 2) Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Quick Start

### 1) Prepare Local Data

```bash
bash data/data_process.sh
```

This pipeline will:
1. Download `Visualized_base_en_v1.5.pth`
2. Download and export MC-Search dataset to `data/merged_dataset_all.json`
3. Remove intermediate cache folder (`data/merged_dataset`)
4. Extract KB embeddings to `data/KB/knowledge_base_emb`

Useful toggles:

```bash
DOWNLOAD_MODEL=0 bash data/data_process.sh
REMOVE_TAR_AFTER_EXTRACT=0 bash data/data_process.sh
KEEP_MERGED_DATASET_DIR=1 bash data/data_process.sh
```

### 2) Run Unified Pipeline

```bash
bash run.sh --backbone <gpt|gemini|internvl|qwenvl> --mode <agent|eval|all>
```

---

## 🧪 Run Experiments

### GPT

```bash
bash run.sh --backbone gpt --mode all --openai-api-key "YOUR_OPENAI_KEY"
```

### Gemini

```bash
bash run.sh --backbone gemini --mode all --gemini-api-key "YOUR_GEMINI_KEY" --cuda 0
```

### InternVL

```bash
bash run.sh --backbone internvl --mode all --cuda 0 --internvl-backend lmdeploy
```

### QwenVL

```bash
bash run.sh --backbone qwenvl --mode all --cuda 0 --qwen-dtype bfloat16
```

### Common Options

```bash
--dataset <path>          # default: data/merged_dataset_all.json
--data-root <dir>         # default: data/KB
--output-root <dir>       # default: outputs
--run-name <name>         # default: mcsearch_local_<backbone>
--max-workers <n>         # default: 1
--launch-llm-judge        # optional eval-time LLM-as-Judge
```

---

## 🗂️ Project Structure

```text
.
├── README.md
├── run.sh
├── requirements.txt
├── data/
│   ├── data_process.sh
│   └── download_mc_search_data.py
├── src/
│   ├── agent_launch.py
│   ├── eval_launch.py
│   ├── gpt/
│   ├── gemini/
│   ├── internvl/
│   ├── qwenvl/
│   └── llm_as_judge/
├── assets/
└── outputs/
```

---

## 📌 Notes

- Default test dataset path: `data/merged_dataset_all.json`
- Default KB root: `data/KB`
- Default output root: `outputs/`
- API key can be passed by CLI (`--openai-api-key`, `--gemini-api-key`) and persisted with `--save-keys`

---

## 📝 Citation

If you find MC-Search useful, please cite:

```bibtex
@inproceedings{
    ning2026mcsearch,
    title={{MC}-Search: Evaluating and Enhancing Multimodal Agentic Search with Structured Long Reasoning Chains},
    author={Xuying Ning and Dongqi Fu and Tianxin Wei and Mengting Ai and Jiaru Zou and Ting-Wei Li and Hanghang Tong and Yada Zhu and Hendrik Hamann and Jingrui He},
    booktitle={The Fourteenth International Conference on Learning Representations},
    year={2026},
    url={https://openreview.net/forum?id=JEGDp1E4OH}
}
```
