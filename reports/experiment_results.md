# 📊 Experimental Results and Cross-Architecture Comparison

## 1. Official 1M-Parameter Cross-Architecture Comparison

This experiment compares FFN, LSTM, and GPT-2 architectures using a 1M-parameter budget. The FFN and LSTM baselines use BPE tokenization, while GPT-2 is evaluated using Character, Word, and BPE tokenization.

### Performance Comparison

| Architecture | Tokenizer | Parameters | Test CE | Test PPL | Test BPC |
|---|---|---:|---:|---:|---:|
| FFN (Adarsh) | BPE | 999,782 | 2.9712 | 19.5156 | 1.0514 |
| LSTM (Piyush) | BPE | 997,248 | 2.9061 | 18.2849 | 1.0284 |
| GPT-2 | Character | 1,000,240 | 0.9548 | 2.5982 | 1.3775 |
| GPT-2 | Word | 1,000,496 | 2.7718 | 15.9874 | **0.9690** |
| GPT-2 | BPE | 1,000,400 | 2.7509 | 15.6563 | 0.9710 |

### GPT-2 Detailed Evaluation

| Tokenizer | Validation BPC | Test BPC | Top-1 Accuracy | Top-5 Accuracy |
|---|---:|---:|---:|---:|
| Character | 1.3725 | 1.3775 | 70.10% | 92.34% |
| Word | 0.9654 | **0.9690** | 43.11% | 68.58% |
| BPE | 0.9672 | 0.9710 | 42.98% | 68.77% |

### Computational Performance

| Architecture / Run | Throughput (tokens/sec) | Peak VRAM (MB) |
|---|---:|---:|
| FFN | 247,024.5 | 1,287.9 |
| LSTM | 247,371.3 | 1,296.2 |
| GPT-2 Character | 143,157.0 | 210.1 |
| GPT-2 Word | 151,050.0 | 604.5 |
| GPT-2 BPE | 151,975.5 | 518.0 |

**Key observations:**

- Among the three architectures using BPE, GPT-2 achieved the lowest test BPC (0.9710), followed by LSTM (1.0284) and FFN (1.0514).
- Within GPT-2, Word tokenization achieved the lowest test BPC (0.9690), narrowly outperforming BPE (0.9710).
- Character GPT achieved higher Top-1 and Top-5 accuracy, but its BPC was considerably worse. This illustrates why accuracy alone is insufficient for comparing different tokenization strategies.

---

## 2. GPT-2 Parameter Scaling Experiment

This experiment investigates how increasing GPT-2 model size affects next-token prediction performance.

The Byte-Level BPE tokenizer is kept fixed throughout the experiment, with a vocabulary size of 8,000. Model parameters are increased from approximately 1M to 10M.

### Model Configurations

| Experiment | Target Size | Layers | Model Dimension | Attention Heads | FFN Dimension | Exact Parameters |
|---|---:|---:|---:|---:|---:|---:|
| `gpt_bpe_s42` | 1M | 4 | 80 | 4 | 380 | 1,000,400 |
| `gpt_2m_bpe_s42` | 2M | 5 | 128 | 4 | 487 | 1,999,875 |
| `gpt_5m_bpe_s42` | 5M | 5 | 240 | 6 | 784 | 4,999,520 |
| `gpt_10m_bpe_s42` | 10M | 6 | 320 | 8 | 1,280 | 9,999,360 |

### Evaluation Results

| Model Size | Validation CE | Validation BPC | Test CE | Test PPL | Test BPC |
|---|---:|---:|---:|---:|---:|
| 1M | 2.7538 | 0.9672 | 2.7509 | 15.6563 | 0.9710 |
| 2M | 2.5499 | 0.8956 | 2.5466 | 12.7640 | 0.8989 |
| 5M | 2.3395 | 0.8217 | 2.3361 | 10.3404 | 0.8246 |
| 10M | **2.2435** | **0.7879** | **2.2407** | **9.3999** | **0.7909** |

### Prediction Accuracy

| Model Size | Test Top-1 Accuracy | Test Top-5 Accuracy |
|---|---:|---:|
| 1M | 42.98% | 68.77% |
| 2M | 45.81% | 71.89% |
| 5M | 48.81% | 75.15% |
| 10M | **50.20%** | **76.57%** |

### Key Findings

- Increasing model size consistently improved test BPC.
- Test BPC decreased from 0.9710 at 1M parameters to 0.7909 at 10M parameters.
- Test perplexity decreased from 15.6563 to 9.3999.
- Top-1 accuracy increased from 42.98% to 50.20%.
- The 10M model achieved the best overall results among the four scaling configurations.
- Performance improvements became smaller relative to the additional parameters, indicating diminishing marginal returns under the fixed training-token budget.

---

## 3. Overall Experimental Conclusions

1. **Architecture comparison:** GPT-2 achieved better BPC than the evaluated FFN and LSTM baselines when using BPE tokenization.
2. **Tokenizer comparison:** Word and BPE tokenization achieved better BPC than Character tokenization in the 1M GPT-2 experiments.
3. **Model scaling:** Increasing BPE GPT-2 model size from 1M to 10M parameters consistently improved prediction performance.
4. **Evaluation metrics:** BPC provides a useful tokenizer-independent comparison, while perplexity and accuracy should be interpreted within the context of each tokenizer.

**Detailed analysis:** Refer to [`docs/EVALUATION_AND_RESULTS.md`](../docs/EVALUATION_AND_RESULTS.md) for the complete 14-section evaluation, including experiment methodology, metrics, comparisons, and visualizations.
