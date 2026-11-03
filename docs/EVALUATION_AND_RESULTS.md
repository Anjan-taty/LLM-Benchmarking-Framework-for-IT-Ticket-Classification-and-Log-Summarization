# Comprehensive Evaluation & Experimental Results Analysis

**Project Title:** A Comparative Analysis of Next Token Prediction Across Different Language Model Architectures (GPT Component)  
**Dataset:** `roneneldan/TinyStories` (`21,990` validation stories / `19,190,318` chars; `89,441` test stories / `80,193,987` chars)  
**Execution Hardware:** NVIDIA Tesla T4 GPU (Google Colab, PyTorch `2.11.0+cu130`, Python `3.13.16`, AMP FP16 enabled)

## 1. Executive Summary

We implemented a custom GPT-2-style pre-LayerNorm decoder-only Transformer from scratch in PyTorch and executed **six controlled autoregressive language-modeling experiments** on the TinyStories corpus. Every experiment trained for **`20,000,000` non-padding target tokens** using an effective batch size of **`64`**, a context window of **`128` tokens**, and random seed **`42`**.

The experimental program was structured in two stages:
1. **Stage 1 — Tokenizer Comparison at ~1M Parameters (`gpt_char_s42`, `gpt_word_s42`, `gpt_bpe_s42`)**: Evaluated Character ($V=100$), Word ($V=10,000$), and Byte-Level BPE ($V=8,000$) tokenization while holding total trainable parameters within **$\pm 0.05\%$ of `1,000,000`**.
2. **Stage 2 — BPE Parameter Scaling (`gpt_bpe_s42`, `gpt_2m_bpe_s42`, `gpt_5m_bpe_s42`, `gpt_10m_bpe_s42`)**: Held the Byte-Level BPE tokenizer ($V=8,000$) constant and scaled model capacity across **`1M` (`1,000,400`), `2M` (`1,999,875`), `5M` (`4,999,520`), and `10M` (`9,999,360`)** trainable parameters.

### Key Empirical Findings
- **At the 1M parameter budget (20M tokens), Word and BPE tokenization achieve ~30% lower Bits-Per-Character (BPC) than Character tokenization**: Test BPC drops from **`1.377532` bits/char** (`gpt_char_s42`) to **`0.971031` bits/char** (`gpt_bpe_s42`) and **`0.968975` bits/char** (`gpt_word_s42`)—even though Character GPT dedicates `97.08%` of its 1M parameters to Transformer layers whereas Word and BPE dedicate `71.96%` and `63.97%` of their 1M parameters to token embeddings.
- **Why Word and BPE beat Character at 1M parameters**: Under a fixed 128-token context window and 20M-token budget, each Word or BPE token spans **`~4.1` characters**. Word and BPE models therefore process **`~82M` characters (`~163,000` stories)** during 20M tokens of training and attend over **`~525` characters** of context per prediction, whereas Character GPT sees only **`20M` characters (`127,887` stories)** and **`128` characters** of context. Furthermore, even when evaluated at a **matched 20M-character exposure** (`matched_char_evals.csv`, where Word/BPE have seen only `~4.85M–4.90M` tokens), Word (`1.1603` val BPC) and BPE (`1.1689` val BPC) still outperform Character (`1.3671` val BPC) by **`~0.20` bits/char**.
- **Scaling BPE from 1M to 10M parameters yields a monotonic, substantial improvement across every validation and test metric, with clear diminishing marginal returns per added million parameters**:
  - Test BPC improves monotonically from **`0.971031`** (`1M`) $\rightarrow$ **`0.898937`** (`2M`, `-7.42%`) $\rightarrow$ **`0.824606`** (`5M`, `-15.08%` vs. 1M) $\rightarrow$ **`0.790947`** (`10M`, **`-18.55%` vs. 1M**).
  - Test Perplexity drops by **`40.0%`**, from **`15.6563`** (`1M`) to **`9.3999`** (`10M`).
  - Test Top-1 next-token accuracy rises by **`+7.22` percentage points**, from **`42.98%`** (`1M`) to **`50.20%`** (`10M`).

## 2. Research Questions

1. **Research Question 1 (Tokenizer Granularity at Fixed 1M Capacity)**: *When total trainable parameters ($\approx 1\text{M}$), context window length ($128$ tokens), and training token budget ($20\text{M}$ tokens) are held constant, how does changing tokenization granularity (Character vs. Word vs. Byte-Level BPE) affect cross-entropy, perplexity, vocabulary-invariant Bits-Per-Character (BPC), next-token accuracy, and story generation coherence?*
2. **Research Question 2 (Parameter Scaling at Fixed BPE Tokenization)**: *When the tokenizer ($V=8,000$ BPE), context window ($128$ tokens), and training token budget ($20\text{M}$ tokens) are held constant, how does scaling GPT trainable parameters from $1\text{M}$ to $2\text{M}$, $5\text{M}$, and $10\text{M}$ impact predictive accuracy, BPC compression, training throughput, and memory cost, and at what rate do marginal gains diminish?*

## 3. Experimental Design & Rationale

### 3.1 Why Stage 1 Controls Total Trainable Parameters (~1M)
In a weight-tied language model, the token embedding matrix consumes $V \times d_{\text{model}}$ parameters. If we held $n_{\text{layers}} = 5$ and $d_{\text{model}} = 128$ fixed across all three tokenizers, the Character model ($V=100$) would have `1.00M` parameters, the BPE model ($V=8,000$) would have `2.01M` parameters, and the Word model ($V=10,000$) would have `2.27M` parameters—confounding tokenization granularity with model size. To isolate tokenization under a strict `1,000,000`-parameter budget ($\pm 0.05\%$), we adjusted $(n_{\text{layers}}, d_{\text{model}}, d_{\text{ff}})$ per tokenizer. This exposes a fundamental architectural trade-off at small scale: large-vocabulary tokenizers (Word and BPE) must invest `64%–72%` of a 1M parameter budget into the embedding table, leaving only `271K–350K` parameters for attention and MLP blocks.

### 3.2 Why Stage 2 Holds BPE Constant Across 1M, 2M, 5M, and 10M
Changing both the tokenizer and the parameter budget simultaneously would make it impossible to tell whether an improvement came from subword segmentation or increased network capacity. We selected **Byte-Level BPE ($V=8,000$)** as the fixed tokenizer for scaling because:
1. Unlike Word tokenization, Byte-Level BPE has zero out-of-vocabulary (`<unk>`) loss on arbitrary text.
2. At 1M parameters, `63.97%` of BPE's parameters are locked in the $8,000 \times 80$ embedding matrix (`640,000` params), leaving only `350,160` parameters in the Transformer blocks. Scaling total parameters to `2M`, `5M`, and `10M` increases non-embedding Transformer block capacity from **`350,160`** (`1M`) to **`959,491`** (`2M`), **`3,048,800`** (`5M`), and **`7,398,400`** (`10M`)—a **`21.1x` expansion in Transformer block parameters** for a **`10.0x` expansion in total parameters**.

### 3.3 Scope Trade-Off
We did not run `2M`, `5M`, and `10M` scaling experiments for Character or Word tokenizers. This keeps the experimental matrix focused (6 total runs instead of 12) and isolates capacity scaling cleanly, with the explicit limitation that we cannot claim BPE scales faster or slower than Character or Word models above 1M parameters.

## 4. Complete Verified Results Table (All Six Runs)

All metrics below are extracted directly from `outputs/summaries/*.json` and `outputs/logs/*/train_steps.csv`:

| Metric | Split / Scope | Character 1M (`gpt_char_s42`) | Word 1M (`gpt_word_s42`) | BPE 1M (`gpt_bpe_s42`) | BPE 2M (`gpt_2m_bpe_s42`) | BPE 5M (`gpt_5m_bpe_s42`) | BPE 10M (`gpt_10m_bpe_s42`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tokenizer Type** | Config | `character` | `word` | `bpe` | `bpe` | `bpe` | `bpe` |
| **Vocabulary Size ($V$)** | Tokenizer | `100` | `10,000` | `8,000` | `8,000` | `8,000` | `8,000` |
| **Layers ($L$) / $d_{\text{model}}$ / Heads ($h$) / $d_{\text{ff}}$** | Model | `5 / 128 / 4 / 496` | `4 / 72 / 4 / 320` | `4 / 80 / 4 / 380` | `5 / 128 / 4 / 487` | `5 / 240 / 6 / 784` | `6 / 320 / 8 / 1280` |
| **Target Parameter Budget** | Model | `1,000,000` | `1,000,000` | `1,000,000` | `2,000,000` | `5,000,000` | `10,000,000` |
| **Actual Trainable Parameters** | Model | **`1,000,240`** | **`1,000,496`** | **`1,000,400`** | **`1,999,875`** | **`4,999,520`** | **`9,999,360`** |
| **Untied Equivalent Parameters** | Model | `1,013,040` | `1,720,496` | `1,640,400` | `3,023,875` | `6,919,520` | `12,559,360` |
| **Token Embedding Parameters** | Model | `12,800` (1.3%) | `720,000` (72.0%) | `640,000` (64.0%) | `1,024,000` (51.2%) | `1,920,000` (38.4%) | `2,560,000` (25.6%) |
| **Position Embedding Parameters** | Model | `16,384` | `9,216` | `10,240` | `16,384` | `30,720` | `40,960` |
| **Causal Attention Parameters** | Model | `330,240` | `84,096` | `103,680` | `330,240` | `1,156,800` | `2,465,280` |
| **Feed-Forward (MLP) Parameters** | Model | `638,000` | `185,888` | `245,040` | `626,435` | `1,886,720` | `4,924,800` |
| **LayerNorm Parameters** | Model | `2,816` | `1,296` | `1,440` | `2,816` | `5,280` | `8,320` |
| **Peak Learning Rate (`lr`)** | Train | `0.001` | `0.001` | `0.001` | `0.0008` | `0.0006` | `0.0005` |
| **Optimization Steps (`steps`)** | Train | `2,615` | `3,240` | `3,222` | `3,222` | `3,222` | `3,222` |
| **Non-Pad Tokens Processed (`tokens_seen`)** | Train | `20,001,373` | `20,002,755` | `20,002,736` | `20,002,736` | `20,002,736` | `20,002,736` |
| **Original Characters Processed (`chars_seen`)** | Train | `20,001,373` | `82,535,552` | `81,756,864` | `81,756,864` | `81,756,864` | `81,756,864` |
| **Unique Stories Seen (`stories_seen`)** | Train | `127,887` | `163,727` | `162,949` | `162,949` | `162,949` | `162,949` |
| **Final Step Training Loss (nats)** | Train | `0.953192` | `2.790195` | `2.728272` | `2.528644` | `2.330415` | `2.234752` |
| **Best 2k-Story Subset Val Loss (nats)** | Val (Subset) | `0.947605` | `2.830029` | `2.800821` | `2.598203` | `2.387851` | `2.292021` |
| **Validation Cross-Entropy Loss (nats)** | Val (Full) | `0.951316` | `2.777304` | `2.753844` | `2.549880` | `2.339510` | `2.243457` |
| **Validation Perplexity *(within-tok)*** | Val (Full) | `2.5891` | `16.0756` | `15.7029` | `12.8056` | `10.3762` | `9.4259` |
| **Validation BPC (bits/char)** | Val (Full) | `1.372459` | `0.965383` | `0.967187` | `0.895552` | `0.821667` | **`0.787932`** |
| **Validation Top-1 Accuracy (%)** | Val (Full) | `70.2274%` | `43.0351%` | `42.9618%` | `45.7611%` | `48.7593%` | `50.1754%` |
| **Validation Top-5 Accuracy (%)** | Val (Full) | `92.3743%` | `68.5009%` | `68.7445%` | `71.8559%` | `75.1130%` | `76.5426%` |
| **Validation Evaluated Targets** | Val (Full) | `19,190,318` | `4,623,638` | `4,671,739` | `4,671,739` | `4,671,739` | `4,671,739` |
| **Test Cross-Entropy Loss (nats)** | Test (Full) | `0.954832` | `2.771799` | `2.750870` | `2.546632` | `2.336059` | `2.240704` |
| **Test Perplexity *(within-tok)*** | Test (Full) | `2.5982` | `15.9874` | `15.6563` | `12.7640` | `10.3404` | `9.3999` |
| **Test BPC (bits/char)** | Test (Full) | `1.377532` | `0.968975` | `0.971031` | `0.898937` | `0.824606` | **`0.790947`** |
| **Test Top-1 Accuracy (%)** | Test (Full) | `70.1019%` | `43.1077%` | `42.9785%` | `45.8071%` | `48.8079%` | `50.2017%` |
| **Test Top-5 Accuracy (%)** | Test (Full) | `92.3448%` | `68.5801%` | `68.7663%` | `71.8948%` | `75.1463%` | `76.5703%` |
| **Test Evaluated Targets** | Test (Full) | `80,193,987` | `19,432,029` | `19,621,411` | `19,621,411` | `19,621,411` | `19,621,411` |
| **Training Duration (`train_seconds`)** | Efficiency | `139.72 s` | `132.42 s` | `131.62 s` | `158.16 s` | `201.75 s` | `316.76 s` |
| **Evaluation Duration (`eval_seconds`)** | Efficiency | `46.95 s` | `22.15 s` | `19.70 s` | `22.41 s` | `27.41 s` | `36.35 s` |
| **Training Throughput (`tokens/sec`)** | Efficiency | `143,157.0` | `151,050.0` | `151,975.5` | `126,470.2` | `99,147.0` | `63,148.4` |
| **Peak Allocated GPU VRAM (`MB`)** | Efficiency | `210.1 MB` | `604.5 MB` | `518.0 MB` | `592.0 MB` | `758.1 MB` | `1,034.3 MB` |
| **Peak Host RAM (`MB`)** | Efficiency | `7,727.6 MB` | `3,078.8 MB` | `2,193.3 MB` | `2,189.7 MB` | `2,195.1 MB` | `2,207.1 MB` |
| **Gen Speed @ 32 / 128 / 512 (`tok/s`)** | Efficiency | `265.6 / 272.9 / 230.9` | `330.6 / 333.7 / 273.4` | `244.8 / 261.5 / 333.7` | `249.3 / 267.4 / 223.7` | `253.2 / 267.2 / 263.9` | `149.8 / 184.9 / 215.3` |

## 5. Stage 1 Analysis — Tokenizer Comparison at ~1M Parameters

### 5.1 Vocabulary Granularity, Sequence Compression, and Context Horizon
On the identical `80,193,987`-character test set:
- **Character (`gpt_char_s42`, $V=100$)**: Generates `80,193,987` target tokens (`1.000` char/token). A 128-token context window covers only `128` characters (~1.5 sentences).
- **Word (`gpt_word_s42`, $V=10,000$)**: Generates `19,432,029` target tokens (`4.127` chars/token). A 128-token window covers `~528` characters (~1–2 full paragraphs).
- **BPE (`gpt_bpe_s42`, $V=8,000$)**: Generates `19,621,411` target tokens (`4.087` chars/token). A 128-token window covers `~523` characters while avoiding `<unk>` tokens by splitting rare words into subwords.

Because shorter stories require fewer padded positions at the end of their final 128-token chunk under Character tokenization (an average story is ~900 characters = ~8 chunks of 128 characters vs. ~2 chunks of 128 BPE/Word tokens), Character GPT reaches `20,001,373` non-pad tokens in **`2,615` steps** (`7,648.7` valid tokens/step), whereas BPE and Word reach `20,002,736` and `20,002,755` non-pad tokens in **`3,222`** and **`3,240` steps** (`6,208.2` and `6,173.7` valid tokens/step).

### 5.2 Why BPC Reverses the Apparent Ranking of Cross-Entropy and Perplexity
If one naively compared token-level cross-entropy or perplexity across tokenizers, Character GPT (`Test CE = 0.9548 nats`, `Test PPL = 2.5982`, `Top-1 Acc = 70.10%`) would appear far better than Word (`Test CE = 2.7718 nats`, `Test PPL = 15.9874`, `Top-1 Acc = 43.11%`) or BPE (`Test CE = 2.7509 nats`, `Test PPL = 15.6563`, `Top-1 Acc = 42.98%`).

That naive comparison is mathematically invalid because predicting the next letter inside a partially spelled word (e.g., predicting `l` after `litt`) is a much easier local classification task over 100 classes than predicting an entire word (`little`) over 10,000 classes. When converted into **Bits-Per-Character (BPC)** over the exact same `80,193,987` test characters:
- **Word 1M (`gpt_word_s42`)**: **`0.968975` bits/char** (`-29.66%` lower BPC than Character)
- **BPE 1M (`gpt_bpe_s42`)**: **`0.971031` bits/char** (`-29.51%` lower BPC than Character)
- **Character 1M (`gpt_char_s42`)**: **`1.377532` bits/char**

Word 1M and BPE 1M perform almost identically at the 1M parameter budget (differing by only `0.002056` bits/char on test, or `0.21%`), with Word slightly ahead in BPC (`0.9690` vs. `0.9710`) because TinyStories uses a restricted children's vocabulary where a 10,000-word lexicon covers almost all words without subword splitting, while BPE is slightly ahead in Top-5 accuracy (`68.77%` vs. `68.58%`) and uses `14.3%` less GPU memory (`518.0 MB` vs. `604.5 MB`).

### 5.3 Matched-Character-Exposure Analysis (`matched_char_evals.csv`)
To test whether Word and BPE beat Character at 20M tokens *only* because 20M Word/BPE tokens expose the model to $\sim 82\text{M}$ characters of text (vs. `20M` characters for Character GPT), our trainer recorded subset validation checkpoints at exact character milestones (`5M`, `10M`, `15M`, and `20M` original training characters):

| Raw Characters Seen Milestone | Character 1M (`gpt_char_s42`) Val BPC *(Tokens Seen)* | Word 1M (`gpt_word_s42`) Val BPC *(Tokens Seen)* | BPE 1M (`gpt_bpe_s42`) Val BPC *(Tokens Seen)* | BPE 2M Val BPC | BPE 5M Val BPC | BPE 10M Val BPC |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`5,000,000` chars** | `1.9859` *(5.00M tok)* | `1.5745` *(1.22M tok)* | `1.5712` *(1.22M tok)* | `1.4756` | `1.3770` | **`1.3461`** |
| **`10,000,000` chars** | `1.5776` *(10.00M tok)* | `1.3243` *(2.43M tok)* | `1.3379` *(2.45M tok)* | `1.2607` | `1.1875` | **`1.1612`** |
| **`15,000,000` chars** | `1.4300` *(15.01M tok)* | `1.2221` *(3.64M tok)* | `1.2374` *(3.68M tok)* | `1.1640` | `1.0960` | **`1.0702`** |
| **`20,000,000` chars** | `1.3671` *(20.00M tok)* | `1.1603` *(4.85M tok)* | `1.1689` *(4.90M tok)* | `1.1052` | `1.0366` | **`1.0091`** |

**Critical Insight**: At `20,000,000` original characters of training text—where Character GPT has completed all `2,615` steps (`20.00M` tokens) while Word and BPE have completed only `784` and `788` steps (`4.85M` and `4.90M` tokens)—Word (`1.1603` BPC) and BPE (`1.1689` BPC) **already outperform Character GPT (`1.3671` BPC) by `~0.20` bits/char (`~15%`) in one-fourth the training time** (`31.6 s` and `36.4 s` vs. `139.7 s`). Word and subword tokenization therefore provide both a *structural advantage* (4.1x wider effective context horizon and word-level semantics) and a *sample-efficiency advantage*.

### 5.4 Comparison with Teammates' 1M BPE Architectures
Comparing our `gpt_bpe_s42` (`1,000,400` params) against Adarsh's `ffn_bpe_s42` (`999,782` params) and Piyush's `lstm_bpe_s42` (`997,248` params) on the same TinyStories BPE benchmark:
- **Test Cross-Entropy (nats)**: FFN `2.9712` $\rightarrow$ LSTM `2.9061` $\rightarrow$ **GPT-2 `2.7509`** (`-0.1552` nats better than LSTM; `-0.2203` nats better than FFN).
- **Test Perplexity**: FFN `19.5156` $\rightarrow$ LSTM `18.2849` $\rightarrow$ **GPT-2 `15.6563`** (`-14.4%` lower perplexity than LSTM).
- **Test BPC**: FFN `1.0514` $\rightarrow$ LSTM `1.0284` $\rightarrow$ **GPT-2 `0.9710`** (`-0.0573` bits/char better than LSTM).
- **Test Top-1 / Top-5 Accuracy**: FFN `40.18% / 65.02%` $\rightarrow$ LSTM `40.51% / 65.92%` $\rightarrow$ **GPT-2 `42.98% / 68.77%`**.

## 6. Stage 2 Analysis — BPE Model Scaling (1M vs. 2M vs. 5M vs. 10M)

### 6.1 Step-by-Step Quantitative Scaling Table
All four BPE models processed the exact same sequence of batches (`3,222` steps, `20,002,736` tokens, `81,756,864` characters, `162,949` stories):

| Scaling Transition | $\Delta$ Trainable Params (Abs / Rel) | $\Delta$ Non-Emb Block Params (Abs / Rel) | $\Delta$ Val CE Loss (nats) | $\Delta$ Val BPC (Abs / Rel %) | $\Delta$ Test CE Loss (nats) | $\Delta$ Test BPC (Abs / Rel %) | $\Delta$ Test PPL (Abs / Rel %) | $\Delta$ Test Top-1 Acc (pp) | $\Delta$ Train Time (Abs / Rel) | $\Delta$ Peak VRAM (Abs / Rel) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1M → 2M`** (`1.00M` to `2.00M`) | `+999,475` (`+99.91%`, `2.00x`) | `+609,331` (`+174.0%`, `2.74x`) | `-0.203964` | `-0.071635` (**`-7.41%`**) | `-0.204238` | `-0.072094` (**`-7.42%`**) | `-2.8923` (**`-18.47%`**) | **`+2.83 pp`** | `+26.54 s` (`+20.2%`) | `+74.0 MB` (`+14.3%`) |
| **`2M → 5M`** (`2.00M` to `5.00M`) | `+2,999,645` (`+150.0%`, `2.50x`) | `+2,089,309` (`+217.8%`, `3.18x`) | `-0.210370` | `-0.073885` (**`-8.25%`**) | `-0.210573` | `-0.074331` (**`-8.27%`**) | `-2.4236` (**`-18.99%`**) | **`+3.00 pp`** | `+43.59 s` (`+27.6%`) | `+166.1 MB` (`+28.1%`) |
| **`5M → 10M`** (`5.00M` to `10.00M`) | `+4,999,840` (`+100.0%`, `2.00x`) | `+4,349,600` (`+142.7%`, `2.43x`) | `-0.096053` | `-0.033735` (**`-4.11%`**) | `-0.095355` | `-0.033659` (**`-4.08%`**) | `-0.9405` (**`-9.10%`**) | **`+1.39 pp`** | `+115.01 s` (`+57.0%`) | `+276.2 MB` (`+36.4%`) |
| **Cumulative `1M → 10M`** | **`+8,998,960` (`+899.5%`, `10.0x`)** | **`+7,048,240` (`+2012.9%`, `21.1x`)** | **`-0.510387`** | **`-0.179255` (`-18.53%`)** | **`-0.510166`** | **`-0.180084` (`-18.55%`)** | **`-6.2564` (`-39.96%`)** | **`+7.22 pp`** | **`+185.14 s` (`+140.7%`)** | **`+516.3 MB` (`+99.7%`)** |

### 6.2 Diminishing Marginal Returns & Compute Efficiency Analysis
To evaluate whether additional parameters yield proportional gains, we compute the **BPC reduction per million added parameters** ($\frac{-\Delta \text{Test BPC}}{\Delta P_{\text{millions}}}$):
1. **`1M → 2M` (`+1.00M` params)**: Reduces Test BPC by **`0.0721` bits/char per 1M added parameters** while increasing training time by only `20.2%` (`26.5 s`). This is the highest-efficiency jump because doubling total parameters from 1M to 2M nearly triples non-embedding Transformer block parameters (`350K` $\rightarrow$ `959K`).
2. **`2M → 5M` (`+3.00M` params)**: Reduces Test BPC by **`0.0248` bits/char per 1M added parameters** (`0.0743` total BPC reduction across 3M added parameters) for a `27.6%` increase in training time (`43.6 s`).
3. **`5M → 10M` (`+5.00M` params)**: Reduces Test BPC by **`0.0067` bits/char per 1M added parameters** (`0.0337` total BPC reduction across 5M added parameters) while increasing training time by `57.0%` (`115.0 s`) and reducing throughput from `99,147.0 tok/s` to `63,148.4 tok/s`.

**Why Marginal Returns Diminish Between 5M and 10M**:
Under our fixed `20,000,000`-token budget, the `1M` model sees **`20.0` training tokens per parameter** (well-trained according to Chinchilla scaling guidelines), whereas the `5M` model sees **`4.0` tokens per parameter** and the `10M` model sees only **`2.0` tokens per parameter**. Thus, while `gpt_10m_bpe_s42` still achieves the best overall validation and test performance (`0.7909` test BPC, `9.40` test PPL, `50.20%` Top-1 accuracy) with zero overfitting (`2.2435` val loss vs. `2.2348` final train loss), it is **data/token-budget constrained** rather than capacity-saturated.

## 7. Why We Stopped at 10M Parameters & Feasibility of 20M–100M+ Models

Stopping at `10M` parameters (`gpt_10m_bpe_s42`) was a **deliberate experimental design boundary**, not a hardware crash or architectural ceiling:
- On our Colab Tesla T4 GPU (`15,360 MB` VRAM), `gpt_10m_bpe_s42` (`physical_batch_size=32, amp=True`) peaked at only **`1,034.3 MB` (`1.01 GB`) of VRAM** and finished 20M tokens in **`316.76` seconds (`5.28` minutes)**.
- Even on a local 4GB RTX 3050 laptop GPU, `1,034.3 MB` at `physical_batch_size=32` (or `~650 MB` at `physical_batch_size=16, grad_accum_steps=4` with gradient checkpointing) fits comfortably.

### What Would Be Required for 20M, 50M, and 100M+ Parameter Models *(Engineering Estimates)*
If future studies scale to `20M`, `50M`, or `100M` parameters, the following adjustments would be required:
1. **Token Budget Must Scale Proportionally**: Training a `50M` or `100M` model on only `20M` tokens (`0.4` to `0.2` tokens/parameter) would severely under-train the weights. A compute-optimal protocol (~20 tokens/parameter) would require **`400M` tokens** for a `20M` model, **`1B` tokens** for a `50M` model (requiring multiple epochs over the entire ~450M-token TinyStories dataset), and a larger corpus for `100M+`.
2. **VRAM & Batch Accumulation**: Based on our measured `518.0 MB` (1M) $\rightarrow$ `1,034.3 MB` (10M) trajectory (`~57 MB` per added million parameters at `physical_batch_size=32`, `T=128`, `AMP=True`), a `50M` model is estimated to require `~3.3 GB` VRAM (requiring `physical_batch_size=8, grad_accum_steps=8` on a 4GB laptop GPU, or running natively at `physical_batch_size=32` on a 16GB Colab T4), and a `100M` model is estimated to require `~6.2 GB` VRAM.
3. **Training Duration & Checkpoint Storage**: At `20M` tokens, a `50M` model on a T4 GPU would take an estimated `~22–28 minutes`; at a Chinchilla-scaled `1B`-token budget (`50x` more tokens), it would require `~18–23 GPU hours`. Checkpoint sizes (`.pt` with AdamW states = `12 bytes/param`) scale linearly from **`120.1 MB`** at `10M` to an estimated **`~600 MB`** at `50M` and **`~1.2 GB`** at `100M`.

## 8. How to Inspect & Interpret the Repository Outputs

- **`outputs/summaries/<run_id>.json`**: Single source of truth for each experiment. Contains `"parameter_breakdown"`, `"config"`, `"tokens_seen"`, `"chars_seen"`, `"stories_seen"`, `"validation"` (full 21,990-story metrics + 128-element `"loss_by_position"`), `"test"` (full 89,441-story metrics + `"loss_by_position"`), and `"generation_benchmark"`.
- **`outputs/logs/<run_id>/train_steps.csv`**: Logged every 50 optimization steps (`step, tokens_seen, chars_seen, stories_seen, train_loss_nats, lr, train_seconds, tokens_per_sec`). Reveals warmup and per-batch optimization noise, but **cannot** detect overfitting on its own without comparing against `val_intervals.csv`.
- **`outputs/logs/<run_id>/val_intervals.csv`**: Logged every `2,000,000` tokens (`10` intervals per run) on the deterministic 2,000-story validation subset. Used to select `best.pt`.
- **`outputs/logs/<run_id>/matched_char_evals.csv`**: Logged when cumulative `chars_seen` crosses `5M, 10M, 15M, 20M` characters. Essential for comparing tokenizers at equal raw text exposure.
- **`outputs/metrics/*.csv`**: Ready-to-import pandas/Excel tables (`all_experiments_summary.csv`, `official_1m_comparison.csv`, `gpt_scaling_comparison.csv`).
- **`outputs/checkpoints/<run_id>/best.pt` vs. `last.pt`**: `best.pt` holds the weights from the lowest subset validation loss interval (for all six of our runs, validation loss improved monotonically all the way to step 10 at 20M tokens, so `best.pt` and `last.pt` correspond to the final step).

## 9. Plot-by-Plot Diagnostic Analysis (`outputs/plots/`)

1. **`01_train_loss_vs_steps.png`** (*X: Optimization Steps, Y: Training CE Loss in nats*): Shows rapid loss drop during the first ~160 steps (5% linear warmup) followed by smooth cosine-decay convergence. *Caution*: Do not compare the vertical position of `gpt_char_s42` (`~0.95` nats) against BPE/Word (`~2.2–2.8` nats) because nats/char and nats/subword have different denominators.
2. **`02_val_loss_vs_tokens.png`** (*X: Tokens Seen in Millions [2M..20M], Y-left: Val CE Loss in nats, Y-right: Val BPC*): Demonstrates monotonic improvement across all 10 validation checkpoints for every model. The right panel (Val BPC) allows valid cross-tokenizer and cross-scale comparison: at every token milestone from 2M to 20M, the BPE scaling curves (`1M > 2M > 5M > 10M`) are strictly ordered without crossing.
3. **`03_val_loss_vs_time.png`** (*X: Cumulative Training Time in seconds, Y-left: Val CE Loss, Y-right: Val BPC*): Evaluates Pareto compute efficiency on the Tesla T4 GPU. Notably, at any fixed wall-clock time $t > 35\text{ s}$, `gpt_5m_bpe_s42` and `gpt_10m_bpe_s42` achieve a lower BPC than `gpt_bpe_s42` (1M) despite taking longer per step.
4. **`04_loss_by_position.png`** (*X: Context Position $1 \dots 128$, Y: Mean Val CE Loss in nats*):
   - In `gpt_char_s42`, loss drops steeply from position 1 (`2.0569` nats) to position 15 (`0.8944` nats) as the model identifies the first few words, then plateaus around `~0.93–0.95` nats because 128 characters cannot capture cross-paragraph narrative structure.
   - In the BPE and Word models, position 1 starts around `2.54–2.64` nats, dips sharply across positions 2–6 (`1.95–2.29` nats) due to predictable TinyStories openings (*"Once upon a time, there was..."*), rises at position 8 (`2.62–2.91` nats) where the story's unique protagonist/setting is introduced, and then benefits from long-range context through position 128, with `gpt_10m_bpe_s42` shifting the entire 128-position curve downward by `~0.51` nats relative to `gpt_bpe_s42`.
5. **`05_training_throughput.png`** (*X: Run ID, Y: Training Tokens/sec*): Shows that at 1M parameters, `gpt_bpe_s42` (`151,975.5 tok/s`) and `gpt_word_s42` (`151,050.0 tok/s`) slightly outpace `gpt_char_s42` (`143,157.0 tok/s`) because Character GPT has 5 layers of width 128 (`971K` block params) whereas Word/BPE 1M have 4 layers of width 72–80 (`271K–350K` block params). Across BPE scales, throughput decreases predictably from `151,975.5` (1M) $\rightarrow$ `126,470.2` (2M) $\rightarrow$ `99,147.0` (5M) $\rightarrow$ `63,148.4 tok/s` (10M).
6. **`06_peak_gpu_memory.png`** (*X: Run ID, Y: Peak Allocated VRAM in MB*): Illustrates that output vocabulary logits dominate memory at 1M parameters (`gpt_char_s42` uses only `210.1 MB` with $V=100$, whereas `gpt_bpe_s42` uses `518.0 MB` with $V=8,000$ and `gpt_word_s42` uses `604.5 MB` with $V=10,000$). Scaling BPE from 1M to 10M doubles VRAM from `518.0 MB` to `1,034.3 MB`.
7. **`07_generation_speed_vs_length.png`** (*X: Sequence Length [32, 64, 128, 256, 512], Y: Decoding Tokens/sec*): Demonstrates the effect of sliding-window cropping (`idx[:, -128:]`) beyond 128 tokens. Because our generator recomputes causal attention over at most 128 tokens per step (without KV-caching), per-token cost flattens once length exceeds 128 tokens (`149.8` to `221.4 tok/s` for 10M BPE; `230.9` to `341.7 tok/s` for 1M models).
8. **`08_perplexity_within_tokenizer.png`** (*3 Faceted Panels: CHAR, WORD, BPE; Y: Test Perplexity*): Correctly separates tokenizers into independent subplots. Within the BPE panel, Test Perplexity drops monotonically from `15.66` (`1M`) $\rightarrow$ `12.76` (`2M`) $\rightarrow$ `10.34` (`5M`) $\rightarrow$ `9.40` (`10M`).
9. **`09_bpc_comparison.png`** (*X: Run ID, Y: Test BPC in bits/char*): The primary unified ranking across all six runs: `gpt_10m_bpe_s42` (`0.7909`) < `gpt_5m_bpe_s42` (`0.8246`) < `gpt_2m_bpe_s42` (`0.8989`) < `gpt_word_s42` (`0.9690`) $\approx$ `gpt_bpe_s42` (`0.9710`) $\ll$ `gpt_char_s42` (`1.3775`).
10. **`10_top1_accuracy.png`** & **`11_top5_accuracy.png`** (*X: Run ID, Y: Test Top-1 / Top-5 Accuracy %*): Within BPE, Top-1 accuracy climbs monotonically (`42.98% → 45.81% → 48.81% → 50.20%`) and Top-5 climbs monotonically (`68.77% → 71.89% → 75.15% → 76.57%`). *Caution*: Do not compare Character Top-1/Top-5 (`70.10% / 92.34%` over 100 characters) directly against Word/BPE Top-1/Top-5 (`43%–50% / 68%–77%` over 8,000–10,000 tokens).

## 10. Qualitative Text-Generation Analysis (`outputs/generations/`)

We inspected all 36 generated completions (`6` models $\times$ `3` prompts $\times$ `2` decoding modes: greedy `temperature=0.0` and nucleus-sampled `temperature=0.8, top_k=40, top_p=0.9`, `max_new_tokens=128`):

### 10.1 Degenerate Repetition Under Greedy Decoding (`temperature = 0.0`)
At `1M` and `2M` parameters, greedy decoding (`argmax`) frequently falls into repetitive phrase loops:
> **`gpt_word_s42` (Greedy, Prompt: *"One day, Lily went to the park and saw"*):**  
> *"One day, Lily went to the park and saw a big tree. She saw a big tree with a big, red ball. It was a big, red ball. It was a ball. Lily wanted to play with it. She wanted to play with it. She wanted to play with it. She wanted to play with it."*

> **`gpt_bpe_s42` (Greedy, Prompt: *"Tom wanted to build a big"*):**  
> *"Tom wanted to build a big tower. He wanted to make a tower with a tower. He wanted to make a tower. He wanted to see the tower. He wanted to see the tower..."*

As BPE capacity scales to **`10M` parameters (`gpt_10m_bpe_s42`)**, greedy decoding maintains dialogue structure and multi-sentence cause-and-effect progression with far less looping:
> **`gpt_10m_bpe_s42` (Greedy, Prompt: *"Once upon a time, there was a little"*):**  
> *"Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw a big tree with a lot of leaves. She wanted to climb the tree, but she was too small. She asked her mom, \"Can I climb the tree?\" Her mom said, \"No, Lily. It's too high for you to climb.\" Lily was sad, but she knew she had to be careful..."*

### 10.2 Character vs. Word vs. BPE Under Sampled Decoding (`temperature = 0.8, top_k = 40, top_p = 0.9`)
- **Character 1M (`gpt_char_s42`)**: Because `128` new tokens equal only `128` characters, generation stops mid-word at the 128-token mark and occasionally invents non-word character sequences (`"a cake with chool"`):
  > *"One day, Lily went to the park and saw a surprise. She loved to play outside and soon. One day, she saw a cake with chool and she gave it to the hill. She looked arou"*
- **Word 1M (`gpt_word_s42`) & BPE 1M (`gpt_bpe_s42`)**: Produce `128` full words/subwords (~3 paragraphs) with valid English spelling, paragraph breaks (`\n\n`), and quotation marks, though 1M-parameter stories occasionally drift in pronoun reference or narrative logic (*"Can we have some juice?" ... "Yes, I can't."*).
- **BPE 5M (`gpt_5m_bpe_s42`) & BPE 10M (`gpt_10m_bpe_s42`)**: Produce coherent multi-paragraph stories with clear character interaction, conflict, and resolution:
  > **`gpt_5m_bpe_s42` (Sampled, Prompt: *"Once upon a time, there was a little"*):**  
  > *"Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she found a shiny thing that she loved. It was a special toy and it made her feel happy. Lily thought about it for a while and then decided to take the toy. She was very happy and played with it for a while. But then, she accidentally dropped the toy and it broke. She was very sad and didn't know what to do. Later that day, Lily's mom brought home a special present for Lily..."*

  > **`gpt_10m_bpe_s42` (Sampled, Prompt: *"Tom wanted to build a big"*):**  
  > *"Tom wanted to build a big tower. He liked to build towers and houses and houses. He wanted to make his tower look fun. He saw a big block on the fence. It was big and round and had a long trunk. He wanted to make it better. He asked his mom to help him. \"Mom, can I have the blocks?\" he asked. \"No, I don't,\" his mom said. \"The blocks are not good for you. They are for playing. We have to take turns. Then we can make a tower too.\" Tom nodded. He was happy..."*

## 11. Main Findings Summary

1. **Metric-Supported Findings**:
   - At `~1M` parameters and `20M` training tokens, **Word (`0.9690` test BPC)** and **Byte-Level BPE (`0.9710` test BPC)** achieve a **`~29.6%` reduction in Test BPC** compared to **Character tokenization (`1.3775` test BPC)**.
   - At a **matched `20M`-character training exposure**, Word (`1.1603` val BPC) and BPE (`1.1689` val BPC) still outperform Character (`1.3671` val BPC) by **`~0.20` bits/char** while requiring **`75%` fewer optimization steps** (`784–788` steps vs. `2,615` steps).
   - Holding BPE ($V=8,000$) constant and scaling parameters from `1M → 2M → 5M → 10M` yields strictly monotonic improvements in Test BPC (`0.9710 → 0.8989 → 0.8246 → 0.7909`, **`-18.55%` overall**), Test Perplexity (`15.66 → 12.76 → 10.34 → 9.40`, **`-39.96%` overall**), and Test Top-1 Accuracy (`42.98% → 45.81% → 48.81% → 50.20%`, **`+7.22 pp` overall**).
   - Marginal BPC improvement per added million parameters diminishes from **`0.0721` BPC/M** (`1M → 2M`) to **`0.0248` BPC/M** (`2M → 5M`) and **`0.0067` BPC/M** (`5M → 10M`) under a fixed 20M-token budget.
2. **Qualitative Observations**:
   - Greedy decoding (`temperature=0.0`) exhibits severe sentence-level repetition loops at 1M–2M parameters that are substantially reduced by nucleus sampling (`temperature=0.8, top_k=40, top_p=0.9`) and by scaling model capacity to 5M–10M parameters.
   - Character GPT occasionally produces misspelled non-words (`"chool"`) and truncates mid-word after 128 tokens (`128` characters), whereas Word and BPE models generate ~3 paragraphs (`~525` characters) per 128 tokens.
3. **Architectural Interpretation**:
   - Weight tying is indispensable for 1M-parameter subword/word models (`V=8,000–10,000`), saving `640,000–720,000` parameters that would otherwise exceed the entire 1M budget. Even with weight tying, 1M BPE has only `350,160` non-embedding parameters; scaling to 2M and 5M relieves this embedding bottleneck by expanding Transformer block capacity `2.74x` and `8.71x`.

## 12. Limitations

1. **Single-Point Tokenizer Comparison**: Character, Word, and BPE were compared only at `1M` parameters.
2. **BPE-Only Scaling**: Because Character and Word models were not trained at `2M`, `5M`, or `10M` parameters, our results do not establish how Character or Word models scale with capacity.
3. **Fixed 20M-Token Horizon Across Scales**: Keeping `token_budget = 20,000,000` fixed isolates parameter count as the sole independent variable in Stage 2, but leaves the 5M and 10M models under-trained relative to compute-optimal token-to-parameter ratios.
4. **Fixed 128-Token Context Window**: `block_size = 128` restricts Character GPT to `128` characters of context while giving Word/BPE `~525` characters.
5. **Single Random Seed (`seed = 42`)**: Multi-seed confidence intervals were not computed.

## 13. Future Experiments

1. **Character & Word Scaling Suite**: Train `2M`, `5M`, and `10M` Character and Word GPT models (and evaluate Character GPT with a matched 512-character context window) to test whether deeper Character models close the BPC gap.
2. **Token-Proportional (Chinchilla) Scaling**: Scale the training token budget proportionally with model size (`20M` tokens at `1M`, `40M` at `2M`, `100M` at `5M`, `200M` at `10M`) to separate capacity saturation from token-budget starvation.
3. **Mamba Architecture Comparison**: Register `architecture: mamba` in `src/model/gpt.py:build_model()` and evaluate selective state-space models across the identical 1M Character, Word, and BPE caches.
4. **Multi-Seed Statistical Verification**: Repeat the 1M baselines across 3 seeds (`42, 43, 44`) to report mean $\pm$ standard deviation.

## 14. Faculty-Ready Viva / Presentation Q&A

1. **Why did we compare three tokenizers at 1M parameters?**  
   "Our team's shared project specification fixed the baseline budget at 1 million parameters and a 128-token context window across all architectures. Holding the GPT parameter count at 1 million across Character, Word, and BPE lets us test how tokenization granularity alone changes model performance without giving one tokenizer a larger neural network."

2. **Why did we scale only BPE?**  
   "At 1 million parameters, 64% of our BPE model's parameters (`640,000` out of `1,000,400`) are tied up in the 8,000-token embedding table, leaving only `350,160` parameters for the Transformer layers. We wanted to see how much GPT improves once the Transformer blocks have enough capacity, and keeping BPE fixed ensures that any improvement comes strictly from model size rather than a changing vocabulary."

3. **Why did we choose 2M, 5M, and 10M?**  
   "Those steps give us a clean $2\times$, $5\times$, and $10\times$ progression above the 1M baseline. In terms of actual Transformer block parameters—excluding the embedding table—that progression expands the attention and feed-forward layers from `350K` parameters at 1M to `959K` at 2M, `3.05M` at 5M, and `7.40M` at 10M."

4. **What changed as the model grew?**  
   "As we scaled from 1M to 2M, 5M, and 10M parameters, we increased the number of layers from 4 to 6, the embedding dimension from 80 to 320, and attention heads from 4 to 8, while lowering the peak learning rate slightly from `0.001` to `0.0005` for stability. Training throughput decreased from `152k` tokens/sec at 1M to `63k` tokens/sec at 10M, and peak GPU memory grew from `518 MB` to `1,034 MB`."

5. **Did larger models improve results?**  
   "Yes, consistently across every metric. Test BPC dropped from `0.9710` at 1M to `0.8989` at 2M, `0.8246` at 5M, and `0.7909` at 10M—an overall `18.55%` reduction in bits per character and a `40%` reduction in test perplexity (`15.66` down to `9.40`). However, we also observed clear diminishing returns: going from 1M to 2M improved BPC by `0.0721` bits per character per million added parameters, whereas going from 5M to 10M improved BPC by `0.0067` bits per character per million added parameters because all models were capped at 20 million training tokens."

6. **Why did we stop at 10M?**  
   "10M was our planned experimental upper bound, not a hardware failure—our 10M model used just `1.03 GB` of VRAM and trained in about 5.3 minutes on a Colab T4 GPU. We stopped at 10M because under a fixed 20-million-token budget, a 10M model only sees 2 training tokens per parameter; scaling to 50M or 100M parameters meaningfully would require scaling the training token budget into hundreds of millions of tokens."

7. **What can we conclude?**  
   "First, under a 128-token context window and 1M parameter budget, Word and BPE tokenization achieve roughly 30% better BPC than Character tokenization, and they still beat Character by ~0.20 BPC even when compared at an equal 20 million characters of text exposure. Second, our 1M BPE GPT-2 model (`0.9710` test BPC, `15.66` PPL) outperforms our teammates' 1M BPE FFN (`1.0514` BPC, `19.52` PPL) and 1M BPE LSTM (`1.0284` BPC, `18.28` PPL) baselines under the exact same protocol. Third, scaling BPE GPT from 1M to 10M parameters yields monotonic gains in accuracy, perplexity, BPC, and story coherence."

8. **What cannot we conclude?**  
   "We cannot claim that Character GPT has lower perplexity than BPE in an absolute sense, because token-level perplexity depends on vocabulary size. And because we only scaled BPE above 1M parameters, we cannot claim that BPE scales better than Word or Character models at 2M, 5M, or 10M parameters."
