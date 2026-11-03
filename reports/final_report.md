# 📘 Final Research Report Summary

## 1. 🎯 Project Overview and Problem Statement

This project investigates autoregressive next-token prediction using a custom GPT-2-style, pre-LayerNorm Transformer architecture.

We evaluated three tokenization strategies at an approximately 1M-parameter baseline:

- Character-level tokenization (V = 100)
- Word-level tokenization (V = 10,000)
- Byte-Level BPE tokenization (V = 8,000)

Additionally, we conducted a BPE-based model scaling study ranging from 1M to 10M parameters using the `roneneldan/TinyStories` dataset.

## 2. 📂 Dataset and Preprocessing

The experiments use the TinyStories dataset with deterministic train, validation, and test splits.

The evaluation splits contain:

| Split | Stories | Characters |
|---|---:|---:|
| Validation | 21,990 | 19,190,318 |
| Test | 89,441 | 80,193,987 |

Preprocessing includes:

- Story-boundary-preserving chunking with a context length of 128 tokens.
- Streaming data processing.
- Memory-mapped caches for efficient training.
- Consistent preprocessing and evaluation protocols across experiments.

## 3. 🔤 Stage 1: Tokenization Comparison

All three GPT models were trained with approximately 1M parameters under a fixed budget of 20 million training tokens.

| Tokenization | Test BPC |
|---|---:|
| Character | 1.3775 |
| Word | **0.9690** |
| Byte-Level BPE | 0.9710 |

**Key findings:**

- Word and BPE tokenization achieved substantially lower Bits Per Character (BPC) than character-level tokenization.
- Word tokenization improved test BPC by approximately **29.6%** compared with character tokenization.
- BPE achieved a comparable result, with only a small difference from Word tokenization.

At a matched training exposure of 20 million characters, Word and BPE also showed better validation BPC:

- Word: 1.1603
- BPE: 1.1689
- Character: 1.3671

This suggests that tokenization strategy has a significant effect on prediction performance.

## 4. 🏗️ Cross-Architecture Comparison

Using the same BPE tokenizer and 1M-parameter budget, GPT was compared against FFN and LSTM baselines under the same 20-million-token training protocol.

| Architecture | Test BPC | Test PPL |
|---|---:|---:|
| GPT-2 | **0.9710** | **15.66** |
| LSTM | 1.0284 | 18.28 |
| FFN | 1.0514 | 19.52 |

**Key finding:** The GPT model achieved the lowest test BPC and perplexity among the three evaluated architectures.

## 5. 📈 Stage 2: BPE Model Scaling

The BPE tokenizer was kept fixed while GPT model size increased from 1M to 10M parameters.

| Model Size | Test BPC | Test PPL | Top-1 Accuracy |
|---|---:|---:|---:|
| 1M | 0.9710 | 15.66 | 42.98% |
| 2M | 0.8989 | — | 45.81% |
| 5M | 0.8246 | — | 48.81% |
| 10M | **0.7909** | **9.40** | **50.20%** |

**Key findings:**

- Test BPC decreased consistently as model size increased.
- Test BPC improved by approximately **18.55%** between the 1M and 10M models.
- Test perplexity decreased by approximately **40%**.
- Top-1 accuracy increased from 42.98% to 50.20%.
- The improvements showed diminishing marginal returns as additional parameters were introduced under the fixed training-token budget.

## 6. 📊 Complete Evaluation and Analysis

For the detailed 14-section evaluation, including experiment configurations, metrics, comparisons, and visualizations, refer to:

[**📄 Evaluation and Results — `docs/EVALUATION_AND_RESULTS.md`**](../docs/EVALUATION_AND_RESULTS.md)

---

**Overall Conclusion:** The experiments demonstrate that tokenization strategy and model size both influence GPT next-token prediction performance. Word and BPE tokenization substantially outperform character-level tokenization in the tested baseline, while increasing BPE GPT model size improves prediction performance under the fixed training budget. The cross-architecture comparison also shows that GPT outperforms the evaluated FFN and LSTM baselines.
