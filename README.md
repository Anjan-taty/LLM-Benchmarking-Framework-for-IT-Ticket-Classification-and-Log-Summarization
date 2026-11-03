# 🔬 Next-Token Prediction Research — GPT

A comparative study of next-token prediction using different tokenization strategies and GPT model sizes, implemented from scratch using PyTorch.

This repository contains the GPT component of our research project, **“A Comparative Analysis of Next Token Prediction Across Different Language Model Architectures.”**

## 🎯 Project Overview

The project investigates how tokenization strategies and model size affect GPT next-token prediction performance.

Experiments are conducted using the **TinyStories** dataset in two stages:

- **Stage 1 — Tokenization:** Compare Character, Word, and Byte-Level BPE tokenization using approximately 1M-parameter GPT models.
- **Stage 2 — Model Scaling:** Compare BPE-based GPT models at 1M, 2M, 5M, and 10M parameters.

## 🧪 Experiments

| Experiment | Tokenizer | Parameters |
|---|---|---:|
| Character GPT | Character | 1M |
| Word GPT | Word | 1M |
| BPE GPT | Byte-Level BPE | 1M |
| BPE GPT | Byte-Level BPE | 2M |
| BPE GPT | Byte-Level BPE | 5M |
| BPE GPT | Byte-Level BPE | 10M |

## 📊 Results at a Glance

Test **Bits Per Character (BPC)** is used for comparison across tokenizers because token-level perplexity is not directly comparable when tokenization differs.

| Experiment | Test BPC |
|---|---:|
| Character GPT (1M) | 1.3775 |
| Word GPT (1M) | 0.9690 |
| BPE GPT (1M) | 0.9710 |
| BPE GPT (2M) | 0.8989 |
| BPE GPT (5M) | 0.8246 |
| BPE GPT (10M) | **0.7909** |

Lower BPC indicates better character-level prediction performance. The results show improved performance as BPE model size increases in the tested configurations.

## ⚙️ Common Experimental Settings

- **Dataset:** TinyStories
- **Context length:** 128
- **Vocabulary sizes:** Character — 100, Word — 10,000, BPE — 8,000
- **Training target:** 20 million non-padding target tokens per experiment
- **Effective batch size:** 64
- **Random seed:** 42
- **Framework:** PyTorch

## 🛠️ Tech Stack

- Python
- PyTorch
- Hugging Face Datasets
- Hugging Face Tokenizers
- NumPy and Pandas
- Matplotlib and Seaborn
- Google Colab

## 🚀 Getting Started

Clone the repository:

```bash
git clone https://github.com/Kothapally-Anjan-Reddy/Next-token-prediction-research.git
cd Next-token-prediction-research
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the automated tests:

```bash
pytest -v tests/
```

For the complete training and evaluation workflow, use the Google Colab notebook:

<a href="notebooks/colab_training.ipynb" target="_blank" rel="noopener noreferrer">📓 Open Colab Training Notebook</a>

## 📁 Repository Structure

```text
Next-token-prediction-research/
├── configs/          # Experiment configurations
├── data/             # Dataset and cache documentation
├── docs/             # Project documentation
├── notebooks/        # Google Colab workflow
├── reports/          # Methodology and research reports
├── scripts/          # Training and evaluation scripts
├── src/              # GPT implementation
├── tests/            # Automated tests
├── tokenizers/       # Trained tokenizer assets
├── outputs/          # Experiment results and visualizations
├── requirements.txt
└── README.md
```

## 📚 Documentation

- <a href="docs/REPOSITORY_GUIDE.md" target="_blank" rel="noopener noreferrer">Repository Guide</a>
- <a href="docs/EVALUATION_AND_RESULTS.md" target="_blank" rel="noopener noreferrer">Evaluation and Results</a>
- <a href="reports/methodology.md" target="_blank" rel="noopener noreferrer">Research Methodology</a>
- <a href="reports/experiment_results.md" target="_blank" rel="noopener noreferrer">Experiment Results</a>
- <a href="reports/final_report.md" target="_blank" rel="noopener noreferrer">Final Research Report</a>

## ⚠️ Scope and Limitations

- The experiments focus on GPT-based next-token prediction.
- Only BPE models are evaluated across multiple parameter sizes.
- Results are specific to the dataset, configurations, and training budget used.
- Token-level perplexity should not be used alone to compare different tokenizers.

## 🔭 Future Work

- Extend the comparison to Mamba and other language model architectures.
- Explore larger model sizes and longer training budgets.
- Investigate additional tokenization strategies.

## 📖 Reference

Dataset: <a href="https://huggingface.co/datasets/roneneldan/TinyStories" target="_blank" rel="noopener noreferrer">TinyStories — Hugging Face</a>

**Repository:** <a href="https://github.com/Kothapally-Anjan-Reddy/Next-token-prediction-research" target="_blank" rel="noopener noreferrer">Next-token-prediction-research</a>
