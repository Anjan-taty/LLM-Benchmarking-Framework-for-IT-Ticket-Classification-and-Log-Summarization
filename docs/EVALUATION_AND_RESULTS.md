# 🔬 Comprehensive Evaluation & Experimental Results Analysis

**Project:** A Comparative Analysis of Next-Token Prediction Across Different Language Model Architectures — GPT Component

**Dataset:** `roneneldan/TinyStories`

**Execution Environment:** Google Colab, NVIDIA Tesla T4 GPU, PyTorch 2.11.0+cu130, Python 3.13.16, AMP FP16 enabled.

---

# 1. Executive Summary

## 1.1 Project Overview

We implemented a custom GPT-2-style, Pre-LayerNorm, decoder-only Transformer from scratch using PyTorch.

The study consists of **six controlled autoregressive language-modeling experiments** on the TinyStories dataset.

All experiments used:

| Setting | Configuration |
|---|---|
| Training budget | 20 million non-padding tokens |
| Effective batch size | 64 |
| Context length | 128 tokens |
| Random seed | 42 |
| Optimizer | AdamW |
| Precision | Automatic Mixed Precision (FP16) |

The experiments were divided into two stages.

**Stage 1 — Tokenization Comparison**

Three approximately 1M-parameter GPT models were evaluated:

- Character tokenization — vocabulary size 100.
- Word tokenization — vocabulary size 10,000.
- Byte-Level BPE — vocabulary size 8,000.

**Stage 2 — Model Scaling**

The BPE tokenizer was kept fixed while GPT model size increased:

- 1M parameters
- 2M parameters
- 5M parameters
- 10M parameters

## 1.2 Major Research Findings

<box>
  **Finding 1 — Tokenization matters**

  Word and BPE models achieved approximately 29.6% lower test BPC than Character GPT at the 1M-parameter baseline.
</box>
<box>
  **Finding 2 — The advantage remains at matched character exposure**

  At 20M original training characters, Word and BPE still outperformed Character GPT by approximately 0.20 bits per character.
</box>
<box>
  **Finding 3 — Larger BPE models perform better**

  Increasing GPT size from 1M to 10M reduced test BPC by 18.55% and test perplexity by approximately 40%.
</box>
<box>
  **Finding 4 — Improvements have diminishing returns**

  Each additional million parameters provided a smaller BPC improvement under the fixed 20M-token training budget.
</box>

---

# 2. Research Questions

The experiments were designed to answer two main questions.

### RQ1 — Effect of Tokenization Strategy

When model parameters, context length, and training-token budget are approximately equal, how does changing tokenization from Character to Word and Byte-Level BPE affect:

- Cross-entropy loss
- Perplexity
- Bits Per Character (BPC)
- Next-token prediction accuracy
- Generated story quality

### RQ2 — Effect of Model Scaling

When BPE tokenization, context length, and training-token budget remain fixed, how does increasing GPT model size from 1M to 10M parameters affect:

- Prediction performance
- BPC and perplexity
- Top-1 and Top-5 accuracy
- Training throughput
- GPU memory consumption
- Marginal performance improvements

---

# 3. Experimental Design and Rationale

## 3.1 Why Keep the Stage 1 Models Near 1M Parameters?

The token embedding matrix contains:

`Vocabulary Size × Model Dimension`

Therefore, a larger vocabulary requires more parameters for token embeddings.

If we used identical model dimensions across Character, Word, and BPE tokenizers, the models would have substantially different parameter counts.

This would make it difficult to isolate the effect of tokenization.

To address this, we adjusted the model dimensions so that all three baseline models remained within approximately ±0.05% of one million trainable parameters.

| Tokenizer | Vocabulary | Exact Parameters |
|---|---:|---:|
| Character | 100 | 1,000,240 |
| Word | 10,000 | 1,000,496 |
| BPE | 8,000 | 1,000,400 |

This creates a controlled comparison of tokenization strategies under a similar parameter budget.

### An Important Architectural Trade-Off

Large-vocabulary tokenizers consume a considerable portion of the parameter budget through their embedding tables.

| Tokenizer | Embedding Parameters | Percentage of Total |
|---|---:|---:|
| Character | 12,800 | 1.3% |
| Word | 720,000 | 72.0% |
| BPE | 640,000 | 64.0% |

Character GPT can therefore allocate more parameters to its Transformer blocks, whereas Word and BPE models must allocate more capacity to token embeddings.

## 3.2 Why Keep BPE Fixed During Stage 2?

Changing tokenization and model size simultaneously would introduce two independent variables.

It would become difficult to determine whether performance improvements came from a better tokenizer or a larger neural network.

We therefore kept Byte-Level BPE fixed at a vocabulary size of 8,000.

Reasons for selecting BPE include:

1. It can represent arbitrary text without requiring an unknown-token fallback.
2. It provides a compact representation of text through subword segmentation.
3. It allows a consistent tokenizer to be used across all scaling experiments.

As the model grows, more parameters become available for attention and feed-forward processing.

| Model Size | Transformer Block Parameters |
|---|---:|
| 1M | 350,160 |
| 2M | 959,491 |
| 5M | 3,048,800 |
| 10M | 7,398,400 |

The Transformer block capacity increases approximately 21.1 times between the 1M and 10M configurations.

## 3.3 Scope of the Experiments

Character and Word models were not scaled beyond 1M parameters.

This reduced the experimental matrix from 12 potential runs to six.

**Limitation:** The experiments establish how BPE GPT scales from 1M to 10M parameters, but they do not establish whether BPE scales better than Character or Word tokenization at larger model sizes.

---

# 4. Dataset and Experimental Results

## 4.1 Dataset Overview

All experiments use the TinyStories dataset.

The held-out evaluation splits contain:

| Split | Stories | Original Characters |
|---|---:|---:|
| Validation | 21,990 | 19,190,318 |
| Test | 89,441 | 80,193,987 |

The preprocessing pipeline uses:

- Deterministic dataset splits.
- Story-boundary-preserving chunking.
- A context length of 128 tokens.
- Streaming data processing.
- Memory-mapped caches for efficient training.

## 4.2 Complete Model Configurations

| Run | Tokenizer | Parameters | Layers | Model Dimension | Heads | FFN Dimension |
|---|---|---:|---:|---:|---:|---:|
| Character 1M | Character | 1,000,240 | 5 | 128 | 4 | 496 |
| Word 1M | Word | 1,000,496 | 4 | 72 | 4 | 320 |
| BPE 1M | BPE | 1,000,400 | 4 | 80 | 4 | 380 |
| BPE 2M | BPE | 1,999,875 | 5 | 128 | 4 | 487 |
| BPE 5M | BPE | 4,999,520 | 5 | 240 | 6 | 784 |
| BPE 10M | BPE | 9,999,360 | 6 | 320 | 8 | 1,280 |

## 4.3 Main Test Results

| Experiment | Test CE (nats) | Test PPL | Test BPC | Top-1 Accuracy |
|---|---:|---:|---:|---:|
| Character 1M | 0.9548 | 2.5982 | 1.3775 | 70.10% |
| Word 1M | 2.7718 | 15.9874 | **0.9690** | 43.11% |
| BPE 1M | 2.7509 | 15.6563 | 0.9710 | 42.98% |
| BPE 2M | 2.5466 | 12.7640 | 0.8989 | 45.81% |
| BPE 5M | 2.3361 | 10.3404 | 0.8246 | 48.81% |
| BPE 10M | **2.2407** | **9.3999** | **0.7909** | **50.20%** |

BPC is the primary metric for comparisons across tokenization strategies.

The token-level cross-entropy and perplexity values should be interpreted within their respective tokenizers.

---

# 5. Stage 1 Analysis — Tokenization Comparison

## 5.1 How Tokenization Changes Text Representation

The same text can produce very different numbers of tokens depending on the tokenizer.

On the test dataset:

| Tokenizer | Test Characters | Target Tokens | Average Characters per Token |
|---|---:|---:|---:|
| Character | 80,193,987 | 80,193,987 | 1.000 |
| Word | 80,193,987 | 19,432,029 | 4.127 |
| BPE | 80,193,987 | 19,621,411 | 4.087 |

This difference also affects how much text the model can observe.

With a context window of 128 tokens:

- Character GPT sees approximately 128 characters.
- Word GPT sees approximately 528 characters.
- BPE GPT sees approximately 523 characters.

Therefore, Word and BPE models receive a substantially wider effective text context than Character GPT.

## 5.2 Why BPC Changes the Apparent Performance Ranking

If we compare only token-level cross-entropy or perplexity, Character GPT appears to perform much better.

For example:

| Tokenizer | Test Cross-Entropy | Test Perplexity |
|---|---:|---:|
| Character | 0.9548 | 2.5982 |
| Word | 2.7718 | 15.9874 |
| BPE | 2.7509 | 15.6563 |

However, these values are not directly comparable.

Predicting the next character from a vocabulary of 100 possibilities is a different classification problem from predicting the next word from 10,000 possibilities.

For a tokenizer-independent comparison, we use Bits Per Character.

### Test BPC Comparison

| Tokenizer | Test BPC | Improvement Over Character |
|---|---:|---:|
| Character | 1.3775 | Baseline |
| Word | **0.9690** | **29.66% lower** |
| BPE | 0.9710 | **29.51% lower** |

**Interpretation:**

- Word and BPE achieve nearly identical results.
- Word performs slightly better in test BPC.
- BPE performs slightly better in Top-5 accuracy and uses less GPU memory than Word.
- Both outperform Character GPT in BPC under the tested conditions.

The difference between Word and BPE test BPC is only 0.002056 bits per character.

## 5.3 Matched-Character-Exposure Analysis

A potential concern is that Word and BPE models process approximately four times more original characters than Character GPT under the same 20M-token budget.

To investigate this, we also compared the models at matched original-character exposure.

The validation results were recorded at 5M, 10M, 15M, and 20M training characters.

| Training Characters Seen | Character BPC | Word BPC | BPE BPC |
|---|---:|---:|---:|
| 5M | 1.9859 | 1.5745 | 1.5712 |
| 10M | 1.5776 | 1.3243 | 1.3379 |
| 15M | 1.4300 | 1.2221 | 1.2374 |
| 20M | 1.3671 | **1.1603** | 1.1689 |

### Key Finding

At the same 20M-character exposure:

- Character: 1.3671 BPC
- Word: 1.1603 BPC
- BPE: 1.1689 BPC

Word and BPE already outperform Character GPT by approximately 0.20 bits per character.

They reach this milestone after approximately 4.85M–4.90M tokens, compared with 20M tokens for Character GPT.

This indicates that the advantage is not explained solely by the greater number of characters processed under the fixed token budget.

It also reflects differences in token representation and effective context length.

## 5.4 Comparison with Teammates' FFN and LSTM Models

Our 1M BPE GPT model was compared against the team's FFN and LSTM baselines.

All three models used BPE tokenization and approximately the same parameter budget.

| Architecture | Parameters | Test CE | Test PPL | Test BPC |
|---|---:|---:|---:|---:|
| FFN — Adarsh | 999,782 | 2.9712 | 19.5156 | 1.0514 |
| LSTM — Piyush | 997,248 | 2.9061 | 18.2849 | 1.0284 |
| GPT-2 — Ours | 1,000,400 | **2.7509** | **15.6563** | **0.9710** |

### Accuracy Comparison

| Architecture | Top-1 Accuracy | Top-5 Accuracy |
|---|---:|---:|
| FFN | 40.18% | 65.02% |
| LSTM | 40.51% | 65.92% |
| GPT-2 | **42.98%** | **68.77%** |

**Finding:** GPT-2 achieved the best results among the three evaluated architectures under the shared BPE benchmark and training protocol.

---

# 6. Stage 2 Analysis — BPE Model Scaling

## 6.1 Performance as Model Size Increases

All four BPE models processed the same training sequence:

- 3,222 optimization steps.
- Approximately 20M non-padding tokens.
- 81.76M original characters.
- 162,949 unique stories.

### Scaling Results

| Model Size | Test BPC | Test PPL | Top-1 Accuracy | Top-5 Accuracy |
|---|---:|---:|---:|---:|
| 1M | 0.9710 | 15.6563 | 42.98% | 68.77% |
| 2M | 0.8989 | 12.7640 | 45.81% | 71.89% |
| 5M | 0.8246 | 10.3404 | 48.81% | 75.15% |
| 10M | **0.7909** | **9.3999** | **50.20%** | **76.57%** |

<box>
  **Overall improvement: 1M → 10M**

  - Test BPC: 18.55% reduction.
  - Test perplexity: 39.96% reduction.
  - Top-1 accuracy: +7.22 percentage points.
</box>

The results show consistent improvements as model capacity increases.

## 6.2 Step-by-Step Scaling Improvements

| Transition | Test BPC Reduction | Test PPL Reduction | Top-1 Gain | Additional Training Time |
|---|---:|---:|---:|---:|
| 1M → 2M | 7.42% | 18.47% | +2.83 pp | 26.54 s |
| 2M → 5M | 8.27% | 18.99% | +3.00 pp | 43.59 s |
| 5M → 10M | 4.08% | 9.10% | +1.39 pp | 115.01 s |
| 1M → 10M | **18.55%** | **39.96%** | **+7.22 pp** | **185.14 s** |

## 6.3 Diminishing Marginal Returns

To understand the efficiency of scaling, we calculate the reduction in test BPC per additional million parameters.

| Scaling Transition | BPC Reduction per Added 1M Parameters |
|---|---:|
| 1M → 2M | 0.0721 |
| 2M → 5M | 0.0248 |
| 5M → 10M | 0.0067 |

The first increase from 1M to 2M provides the largest improvement per added million parameters.

The improvement becomes smaller as the model grows.

### Why Does This Happen?

The training-token budget remains fixed at 20M for every model.

Consequently, larger models receive fewer training tokens per parameter.

| Model Size | Training Tokens per Parameter |
|---|---:|
| 1M | 20 |
| 2M | 10 |
| 5M | 4 |
| 10M | 2 |

The 10M model has the best overall performance, but it may be under-trained relative to its capacity.

This suggests that additional training data and a larger token budget could improve the results further.

---

# 7. Computational Efficiency and Hardware Requirements

## 7.1 Training Performance

| Model | Training Time | Throughput | Peak GPU VRAM |
|---|---:|---:|---:|
| Character 1M | 139.72 s | 143,157 tok/s | 210.1 MB |
| Word 1M | 132.42 s | 151,050 tok/s | 604.5 MB |
| BPE 1M | 131.62 s | 151,975 tok/s | 518.0 MB |
| BPE 2M | 158.16 s | 126,470 tok/s | 592.0 MB |
| BPE 5M | 201.75 s | 99,147 tok/s | 758.1 MB |
| BPE 10M | 316.76 s | 63,148 tok/s | 1,034.3 MB |

### Observations

- Training throughput decreases as model size increases.
- Larger models require more computation per optimization step.
- GPU memory increases with model size.
- Character GPT uses less GPU memory partly because its vocabulary is much smaller.
- The 10M BPE model completes training in approximately 5.28 minutes on the Tesla T4.

## 7.2 Why Did We Stop at 10M Parameters?

The 10M model was the planned upper boundary of this experiment, not a hardware failure.

It used approximately 1.03 GB of GPU memory and completed the 20M-token training budget in 316.76 seconds.

However, larger models require proportionally larger training-token budgets to make meaningful use of their capacity.

### Estimated Requirements for Future Models

The following are engineering estimates, not measured experimental results.

| Model Size | Approx. Tokens at 20 Tokens per Parameter | Estimated Peak VRAM | Approx. Checkpoint Size |
|---|---:|---:|---:|
| 20M | 400M | To be measured | 240 MB |
| 50M | 1B | ~3.3 GB | 600 MB |
| 100M | 2B | ~6.2 GB | 1.2 GB |

For larger experiments, we would need:

1. A larger training-token budget.
2. More GPU memory or smaller physical batches.
3. Gradient accumulation where necessary.
4. More storage for checkpoints.
5. A larger or repeated training dataset.

A 50M or 100M model trained on only 20M tokens would have very few training tokens per parameter.

Therefore, simply increasing model size without increasing the training budget would not provide a fair scaling study.

---

# 8. Understanding the Repository Outputs

The experiment outputs are organized by run ID.

| File / Directory | Purpose |
|---|---|
| `outputs/summaries/<run_id>.json` | Complete experiment summary and evaluation metrics |
| `outputs/logs/<run_id>/train_steps.csv` | Training progress, losses, learning rate, and throughput |
| `outputs/logs/<run_id>/val_intervals.csv` | Validation-subset metrics recorded every 2M tokens |
| `outputs/logs/<run_id>/matched_char_evals.csv` | Evaluation at matched character-exposure milestones |
| `outputs/metrics/` | Consolidated CSV files for analysis |
| `outputs/plots/` | Diagnostic plots and comparisons |
| `outputs/generations/` | Generated text samples |
| `outputs/checkpoints/<run_id>/best.pt` | Checkpoint selected using the lowest validation-subset loss |
| `outputs/checkpoints/<run_id>/last.pt` | Latest training checkpoint |

### Important Output Files

**1. Experiment summaries**

The JSON summaries are the primary source for final experiment metrics. They include parameter breakdowns, configurations, training counters, validation results, test results, and generation benchmarks.

**2. Training logs**

`train_steps.csv` records training progress every 50 optimization steps.

It helps identify convergence patterns, learning-rate changes, and throughput.

**3. Validation logs**

`val_intervals.csv` records validation-subset performance every 2M training tokens.

These results are used to select the best checkpoint.

**4. Matched-character evaluation**

`matched_char_evals.csv` enables a comparison of tokenizers at equal original-character exposure.

**5. Best and last checkpoints**

The `best.pt` checkpoint represents the lowest validation-subset loss, while `last.pt` represents the latest training state.

For these experiments, validation loss improved through the final training interval, so both checkpoints correspond to the final step.

---

# 9. Diagnostic Plot Analysis

The project contains 11 diagnostic plots under `outputs/plots/`.

| Plot | What It Shows | Main Interpretation |
|---|---|---|
| `01_train_loss_vs_steps.png` | Training loss across optimization steps | Shows training convergence |
| `02_val_loss_vs_tokens.png` | Validation loss and BPC against tokens seen | Compares learning progress |
| `03_val_loss_vs_time.png` | Validation performance against training time | Compares compute efficiency |
| `04_loss_by_position.png` | Loss across context positions | Shows how models use context |
| `05_training_throughput.png` | Training tokens per second | Shows computational cost |
| `06_peak_gpu_memory.png` | Peak GPU memory usage | Shows memory requirements |
| `07_generation_speed_vs_length.png` | Generation speed at different sequence lengths | Evaluates decoding efficiency |
| `08_perplexity_within_tokenizer.png` | Perplexity within each tokenizer | Compares model sizes fairly within tokenizer groups |
| `09_bpc_comparison.png` | Test BPC across all six experiments | Provides the main unified comparison |
| `10_top1_accuracy.png` | Top-1 accuracy | Compares next-token accuracy |
| `11_top5_accuracy.png` | Top-5 accuracy | Compares top-five prediction accuracy |

## 9.1 Important Observations from the Plots

**Training convergence:** All six models show decreasing training loss, with rapid early improvement followed by smoother convergence.

**Validation performance:** BPE scaling models maintain an ordered performance pattern, with larger models achieving lower BPC at the recorded validation milestones.

**Context utilization:** Character GPT has access to only 128 characters of context. Word and BPE models can observe approximately 520 characters.

**Throughput:** BPE training throughput decreases from approximately 152K tokens/sec at 1M parameters to 63K tokens/sec at 10M.

**GPU memory:** The vocabulary size influences memory consumption. The 10,000-token Word model uses more memory than the 8,000-token BPE model at the baseline.

**Unified comparison:** Test BPC provides the most useful single ranking across all six experiments.

### Overall Test BPC Ranking

1. BPE 10M — 0.7909
2. BPE 5M — 0.8246
3. BPE 2M — 0.8989
4. Word 1M — 0.9690
5. BPE 1M — 0.9710
6. Character 1M — 1.3775

**Important:** Top-1 accuracy and Top-5 accuracy should not be compared directly across different vocabulary sizes. Character GPT predicts among 100 classes, whereas Word and BPE predict among 10,000 and 8,000 classes respectively.

---

# 10. Qualitative Text-Generation Analysis

We evaluated 36 generated completions:

- Six trained models.
- Three prompts.
- Two decoding strategies.

The decoding strategies were:

| Strategy | Configuration |
|---|---|
| Greedy decoding | Temperature = 0.0 |
| Nucleus sampling | Temperature = 0.8, Top-k = 40, Top-p = 0.9 |

Each generation used a maximum of 128 new tokens.

## 10.1 Repetition Under Greedy Decoding

Smaller models frequently produced repetitive phrases when using greedy decoding.

**Example — Word GPT, 1M**

Prompt: "One day, Lily went to the park and saw"

> One day, Lily went to the park and saw a big tree. She saw a big tree with a big, red ball. It was a big, red ball. It was a ball. Lily wanted to play with it. She wanted to play with it. She wanted to play with it.

**Example — BPE GPT, 1M**

Prompt: "Tom wanted to build a big"

> Tom wanted to build a big tower. He wanted to make a tower with a tower. He wanted to make a tower. He wanted to see the tower. He wanted to see the tower...

These examples show how greedy decoding can repeatedly select high-probability phrases, producing loops.

## 10.2 Improved Generation with Larger Models

The 10M BPE model showed better narrative structure under greedy decoding.

**Example — BPE GPT, 10M**

Prompt: "Once upon a time, there was a little"

> Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw a big tree with a lot of leaves. She wanted to climb the tree, but she was too small. She asked her mom, "Can I climb the tree?" Her mom said, "No, Lily. It's too high for you to climb." Lily was sad, but she knew she had to be careful...

The output demonstrates more coherent dialogue and cause-and-effect progression.

## 10.3 Character vs. Word vs. BPE Generation

**Character GPT — 1M**

Character GPT sometimes produces incomplete words and non-word sequences.

Example:

> One day, Lily went to the park and saw a surprise. She loved to play outside and soon. One day, she saw a cake with chool...

Because each character is one token, 128 generated tokens represent only 128 characters.

**Word and BPE GPT — 1M**

These models produce complete words and longer passages within the same generation budget. However, occasional narrative inconsistencies remain.

**BPE GPT — 5M and 10M**

Larger models generally produce more coherent multi-paragraph stories with clearer character interactions and narrative progression.

### Qualitative Conclusion

Increasing model capacity improved the observed quality of generated stories, although repetition and occasional logical inconsistencies remained.

These are qualitative observations from the generated samples, not a formal human evaluation.

---

# 11. Main Findings

The experiments provide three major findings.

## 11.1 Tokenization Findings

At approximately 1M parameters:

- Word achieved 0.9690 test BPC.
- BPE achieved 0.9710 test BPC.
- Character achieved 1.3775 test BPC.

Word and BPE reduced test BPC by approximately 29.6% relative to Character GPT.

This advantage remained when comparing models at equal original-character exposure.

## 11.2 Architecture Findings

Under the shared 1M-parameter BPE benchmark:

- GPT-2 achieved 0.9710 test BPC.
- LSTM achieved 1.0284 test BPC.
- FFN achieved 1.0514 test BPC.

GPT-2 achieved the best BPC, perplexity, Top-1 accuracy, and Top-5 accuracy among the evaluated architectures.

## 11.3 Scaling Findings

Increasing BPE GPT from 1M to 10M parameters resulted in:

- 18.55% lower test BPC.
- 39.96% lower test perplexity.
- 7.22 percentage-point improvement in Top-1 accuracy.
- 7.80 percentage-point improvement in Top-5 accuracy.

However, the improvement per added million parameters decreased as model size increased.

## 11.4 Architectural Interpretation

Weight tying is particularly important for Word and BPE models because their large embedding tables consume a substantial part of the parameter budget.

For example, the 1M BPE model allocates 640,000 parameters to token embeddings, leaving approximately 350,160 parameters for the remaining model components.

Increasing model size therefore provides additional capacity for attention and feed-forward processing.

---

# 12. Limitations

The findings should be interpreted within the scope of the experiments.

1. **Limited tokenizer scaling:** Character, Word, and BPE were compared at the 1M baseline only.
2. **BPE-only scaling:** Character and Word models were not evaluated at 2M, 5M, or 10M parameters.
3. **Fixed training-token budget:** Every model received 20M tokens, meaning larger models received fewer tokens per parameter.
4. **Fixed context length:** All models used 128 tokens, which represents different amounts of original text across tokenizers.
5. **Single random seed:** All experiments used seed 42. Multiple seeds and confidence intervals were not evaluated.
6. **Qualitative generation assessment:** Generated stories were inspected manually rather than through a formal human-evaluation protocol.

These limitations define what can and cannot be concluded from the current results.

---

# 13. Future Work

The following experiments could extend the research.

### 13.1 Character and Word Scaling

Train Character and Word GPT models at 2M, 5M, and 10M parameters.

This would help determine whether the observed BPE scaling trend also applies to other tokenizers.

### 13.2 Token-Proportional Scaling

Increase the training-token budget with model size.

Suggested configurations:

| Model Size | Proposed Training Budget |
|---|---:|
| 1M | 20M tokens |
| 2M | 40M tokens |
| 5M | 100M tokens |
| 10M | 200M tokens |

This would help distinguish capacity limitations from insufficient training data.

### 13.3 Mamba Architecture Comparison

Extend the architecture comparison to Mamba or other state-space models using the same dataset and evaluation methodology.

### 13.4 Multi-Seed Verification

Repeat the 1M baseline experiments using seeds 42, 43, and 44.

Report mean and standard deviation to evaluate the stability of the results.

---

# 14. Faculty Viva and Presentation Questions

The following answers are written in a concise, presentation-ready style.

### Q1. Why did you compare three tokenizers at 1M parameters?

We fixed the model parameter budget at approximately 1 million so that the comparison would focus on tokenization strategy rather than differences in model size. This allowed us to investigate how Character, Word, and BPE tokenization affect next-token prediction performance.

### Q2. Why did you scale only BPE?

At 1M parameters, approximately 64% of our BPE model's parameters are allocated to token embeddings. We wanted to investigate how increasing model capacity improves performance while keeping tokenization fixed. This isolates the effect of model size.

### Q3. Why did you select 2M, 5M, and 10M?

These configurations provide a progression from the 1M baseline to 2M, 5M, and 10M parameters. They allow us to observe how increasing Transformer capacity affects performance and computational requirements.

### Q4. What changed as the model grew?

We increased the number of Transformer layers from 4 to 6, the model dimension from 80 to 320, and the number of attention heads from 4 to 8. We also adjusted the peak learning rate from 0.001 to 0.0005 for the larger configurations.

### Q5. Did larger models improve performance?

Yes. Test BPC decreased from 0.9710 at 1M parameters to 0.7909 at 10M parameters. Test perplexity also decreased from 15.66 to 9.40, while Top-1 accuracy increased from 42.98% to 50.20%.

### Q6. Why did you stop at 10M parameters?

Ten million parameters was our planned experimental limit, not a hardware limitation. The 10M model used approximately 1.03 GB of GPU memory and completed training in around 5.3 minutes. We stopped there because larger models would require a substantially greater training-token budget for a meaningful scaling comparison.

### Q7. What is your main conclusion?

Our experiments show that tokenization strategy and model capacity both influence next-token prediction performance. Word and BPE achieved substantially lower BPC than Character tokenization at the 1M baseline. GPT also outperformed the evaluated FFN and LSTM baselines under the shared BPE protocol. Finally, increasing BPE GPT size from 1M to 10M consistently improved predictive performance.

### Q8. What cannot you conclude from this research?

We cannot conclude that BPE scales better than Character or Word tokenization at larger parameter sizes because only BPE was scaled beyond 1M parameters. We also cannot directly compare token-level perplexity across different tokenizers because their vocabulary sizes and tokenization granularities differ.

---

# 15. Final Conclusion

This research investigated GPT-based autoregressive next-token prediction through controlled experiments involving tokenization strategies, model scaling, architecture comparisons, computational efficiency, and text generation.

The results demonstrate that:

- Word and Byte-Level BPE tokenization provide substantially better BPC than Character tokenization in the tested 1M-parameter configurations.
- GPT-2 outperforms the evaluated FFN and LSTM baselines under the shared BPE experimental protocol.
- Increasing BPE GPT model size from 1M to 10M parameters consistently improves prediction performance.
- Larger models require more computation and training resources, while their marginal gains decrease under a fixed training-token budget.

Overall, the study highlights the importance of tokenization, model capacity, and evaluation methodology when comparing language-model architectures.

**The central takeaway is that model performance depends not only on the number of parameters, but also on how text is represented, how much context the model can process, and how much training data it receives.**
