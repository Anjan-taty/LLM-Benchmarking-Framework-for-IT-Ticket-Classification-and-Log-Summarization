# 🔬 Next-Token Prediction Research — GPT

A comparative study of **next-token prediction** using different tokenization strategies and GPT model sizes, implemented from scratch using PyTorch.

This repository contains the GPT component of our undergraduate research project: *A Comparative Analysis of Next Token Prediction Across Different Language Model Architectures.*

## 🎯 Project Overview

We investigate how tokenization strategies and model capacity affect language-model performance.

**Two experimental stages:**

- **Stage 1 — Tokenization Comparison:** Character, Word, and Byte-Level BPE models at approximately 1M parameters.
- **Stage 2 — Model Scaling:** BPE-based GPT models at 1M, 2M, 5M, and 10M parameters.

All experiments use the [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories).

## 🧪 Experiments

| Experiment | Tokenizer | Parameters |
|---|---|---:|
| Character GPT | Character | 1M |
| Word GPT | Word | 1M |
| BPE GPT | Byte-Level BPE | 1M |
| GPT Scaling | Byte-Level BPE | 2M |
| GPT Scaling | Byte-Level BPE | 5M |
| GPT Scaling | Byte-Level BPE | 10M |

**Common experimental settings:**
- Context length: 128 tokens
- Training budget: 20M non-padding target tokens per run
- Effective batch size: 64
- Random seed: 42
- Architecture: GPT-2-style decoder-only Transformer

## 📊 Results at a Glance

The following are the reported test-set results from the six experiments.

| Model | Parameters | Test BPC |
|---|---:|---:|
| Character GPT | 1M | 1.3775 |
| Word GPT | 1M | 0.9690 |
| BPE GPT | 1M | 0.9710 |
| BPE GPT | 2M | 0.8989 |
| BPE GPT | 5M | 0.8246 |
| BPE GPT | 10M | **0.7909** |

BPC (Bits Per Character) enables comparison across different tokenization strategies. Lower values indicate better character-level compression.

📈 **For complete metrics, training curves, visualizations, and analysis, see [`Evaluation & Results`](docs/EVALUATION_AND_RESULTS.md).**

## ⚙️ Tech Stack

- Python
- PyTorch
- Hugging Face Datasets & Tokenizers
- NumPy and Pandas
- Matplotlib and Seaborn
- Google Colab (GPU training)

## 🚀 Getting Started

**1. Clone the repository**

```bash
git clone https://github.com/Kothapally-Anjan-Reddy/Next-token-prediction-research.git
cd next-token-prediction-research
```

**2. Create a virtual environment**

```bash
python -m venv .venv
```

Windows:
```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:
```bash
source .venv/bin/activate
```

**3. Install PyTorch**

Install the appropriate CPU or CUDA-enabled PyTorch build from the [official installation guide](https://pytorch.org/get-started/locally/).

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Run tests**

```bash
pytest -v tests/
```

**6. Run experiments**

For the complete GPU workflow, open:

[`notebooks/colab_training.ipynb`](notebooks/colab_training.ipynb)

The notebook provides the Google Colab training and evaluation pipeline.

## 📁 Repository Structure

```text
├── config/       # Experiment configurations
├── data/         # Tokenizer assets and dataset instructions
├── docs/         # Detailed methodology and results
├── notebooks/   # Google Colab training pipeline
├── outputs/      # Metrics, summaries, plots and generations
├── reports/      # Research reports
├── scripts/      # Experiment execution scripts
├── src/          # GPT, tokenizers, training and evaluation
├── tests/        # Automated tests
├── README.md
└── requirements.txt
```

## 📚 Documentation

- [Evaluation & Results](docs/EVALUATION_AND_RESULTS.md)
- [Repository Guide](docs/REPOSITORY_GUIDE.md)
- [Research Methodology](reports/methodology.md)
- [Experimental Findings](reports/experiment_results.md)
- [Final Research Report](reports/final_report.md)
- [Dataset & Preprocessing](data/README.md)

## ⚠️ Scope and Limitations

- Character, Word, and BPE tokenizers are compared at approximately 1M parameters.
- Parameter scaling is performed only on BPE models.
- Experiments use a single random seed (42).
- The study does not establish how Character and Word models scale beyond 1M parameters.

## 🔭 Future Work

- Extend the comparison to Mamba and other language-model architectures.
- Evaluate multiple random seeds.
- Investigate larger models and compute-optimal training budgets.

## 📖 References

1. Eldan, R. and Li, Y. (2023). [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759)
2. Radford, A. et al. (2019). *Language Models are Unsupervised Multitask Learners.*

---

**Built with PyTorch for experimental research into language models.** 🚀
