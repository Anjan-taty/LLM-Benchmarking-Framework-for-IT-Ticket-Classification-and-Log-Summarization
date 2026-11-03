# A Comparative Analysis of Next Token Prediction Across Different Language Model Architectures — GPT Component

This repository contains the complete, from-scratch PyTorch implementation and experimental artifacts for the **GPT (Generative Pre-trained Transformer)** component of our undergraduate research project, **A Comparative Analysis of Next Token Prediction Across Different Language Model Architectures**, conducted on the [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) dataset.

All six official GPT experiments—spanning **Character**, **Word**, and **Byte-Level BPE** tokenization at a controlled **1,000,000-parameter** baseline, plus a **BPE parameter scaling study** across **1M, 2M, 5M, and 10M parameters**—have been executed, validated, and logged. Readers can inspect every experimental summary, metric table, training curve, position-wise loss profile, and generated story directly in [`outputs/`](outputs/) and [`docs/EVALUATION_AND_RESULTS.md`](docs/EVALUATION_AND_RESULTS.md) without re-running training.

## 1. Project Overview & Problem Statement

Autoregressive language models estimate the conditional probability distribution of the next token $x_t$ given its preceding context $(x_1, \dots, x_{t-1})$. However, what constitutes a "token" is determined by the tokenization scheme rather than the neural architecture itself:
- A **character-level** model predicts individual characters over a tiny vocabulary ($V = 100$) but must resolve long dependencies across many time steps to form a single phrase.
- A **word-level** model predicts whole words and punctuation marks over a large vocabulary ($V = 10,000$), packing roughly $4\times$ more text into a fixed 128-token context window at the cost of dedicating most of a small parameter budget to the embedding table and encountering out-of-vocabulary (`<unk>`) words.
- A **Byte-Level Byte Pair Encoding (BPE)** model ($V = 8,000$) segments text into frequent words and subword morphemes, eliminating unknown tokens while maintaining high context compression.

This repository implements a modular **GPT-2-style pre-LayerNorm decoder-only Transformer** from scratch in PyTorch and evaluates how tokenization granularity and parameter capacity shape next-token prediction accuracy, compression in Bits-Per-Character (BPC), training throughput, memory footprint, and story generation quality.

## 2. Research Objectives

1. **Controlled Cross-Tokenizer Comparison (Stage 1 — 1M Parameter Budget)**: Evaluate how a 1M-parameter GPT model performs under Character ($V=100$), Word ($V=10,000$), and Byte-Level BPE ($V=8,000$) tokenization when holding the architecture family, context window ($128$ tokens), effective batch size ($64$), random seed ($42$), and training budget ($20,000,000$ non-padding target tokens) constant.
2. **Matched-Token vs. Matched-Character Exposure Analysis**: Quantify how token-budget training (`20M` tokens) differs from raw text exposure (`20M` original characters) across tokenizers with different compression ratios.
3. **Controlled Parameter Scaling Analysis (Stage 2 — BPE 1M, 2M, 5M, 10M)**: Hold the tokenizer fixed to Byte-Level BPE ($V=8,000$) and scale trainable parameters across `1M`, `2M`, `5M`, and `10M` to measure how loss, BPC, top-$k$ accuracy, training throughput, and GPU memory evolve as non-embedding Transformer capacity grows.

## 3. Experimental Design

The study comprises **six official training runs** organized into two experimental stages. The 1M-parameter BPE run (`gpt_bpe_s42`) serves as both the subword entry in Stage 1 and the 1M anchor in Stage 2.

| Stage | Run ID | Config Path | Tokenizer | Vocab Size ($V$) | Layers ($L$) | $d_{\text{model}}$ | Heads ($h$) | $d_{\text{ff}}$ | Target Budget | Exact Trainable Params | Deviation |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1** | `gpt_char_s42` | `config/character.yaml` | Character | `100` | `5` | `128` | `4` | `496` | `1,000,000` | **`1,000,240`** | `+0.024%` |
| **Stage 1** | `gpt_word_s42` | `config/word.yaml` | Word | `10,000` | `4` | `72` | `4` | `320` | `1,000,000` | **`1,000,496`** | `+0.050%` |
| **Stage 1 & 2** | `gpt_bpe_s42` | `config/bpe.yaml` | BPE | `8,000` | `4` | `80` | `4` | `380` | `1,000,000` | **`1,000,400`** | `+0.040%` |
| **Stage 2** | `gpt_2m_bpe_s42` | `config/scaling/gpt_2m_bpe.yaml` | BPE | `8,000` | `5` | `128` | `4` | `487` | `2,000,000` | **`1,999,875`** | `-0.006%` |
| **Stage 2** | `gpt_5m_bpe_s42` | `config/scaling/gpt_5m_bpe.yaml` | BPE | `8,000` | `5` | `240` | `6` | `784` | `5,000,000` | **`4,999,520`** | `-0.010%` |
| **Stage 2** | `gpt_10m_bpe_s42` | `config/scaling/gpt_10m_bpe.yaml` | BPE | `8,000` | `6` | `320` | `8` | `1280` | `10,000,000` | **`9,999,360`** | `-0.006%` |

**Methodological Scope Note**: We scaled only the BPE configuration to `2M`, `5M`, and `10M` parameters. Doing so isolates model capacity without confounding vocabulary and sequence-length changes, while keeping total compute tractable. Consequently, this design supports (a) a cross-tokenizer comparison at `~1M` parameters and (b) a model-size scaling analysis for BPE, but does **not** establish how Character or Word models scale above `1M` parameters.

## 4. Dataset & Preprocessing Pipeline

- **Source**: [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) via HuggingFace `datasets` (`src/data/download_dataset.py`).
- **Deterministic Split Reproduction (`src/data/split_dataset.py`)**:
  - **Validation Split**: Uses the official HuggingFace validation split containing **`21,990` stories** and **`19,190,318` original characters**.
  - **Test Split**: Uses a deterministic `seed=42` permutation (`np.random.default_rng(42)`) of the HuggingFace training pool to hold out **`89,441` stories** containing **`80,193,987` original characters**.
  - **Training Split**: The remaining **`~2,008,288` stories** in that `seed=42` permutation form `data/splits/train.jsonl`, with a `300,000`-story prefix (`max_train_cache_stories: 300000`) tokenized into disk-backed memory-mapped training chunks (providing $>60\text{M}$ BPE/Word tokens and $>250\text{M}$ Character tokens—over $3\times$ the 20M-token training budget with zero epoch repetition).
- **Story-Boundary-Preserving 128-Token Chunking (`src/data/preprocess.py`)**:
  - Every story is encoded with an explicit end-of-story token (`<eos>`, ID `3`).
  - A story of length $N$ tokens ($N - 1$ next-token transitions) is sliced into non-overlapping shifted pairs `(input_ids = tokens[start:end], labels = tokens[start+1:end+1])` of up to `block_size = 128` tokens.
  - Long stories ($>128$ tokens) produce multiple consecutive chunks so story continuations are never discarded.
  - Unrelated stories are **never** concatenated into the same 128-token window. Trailing positions in a story's final chunk are padded with `<pad>` (`0`) in `input_ids` and `-100` in `labels` (`ignore_index=-100` in `F.cross_entropy`), ensuring padded positions never affect loss, gradients, or `tokens_seen`.
- **Data Leakage Prevention**:
  - All three tokenizers are trained **exclusively** on `data/splits/train.jsonl`.
  - Checkpoint selection (`best.pt`) and learning-rate pilot runs use only the validation split (`eval_stories_subset: 2000`).
  - The held-out test split (`89,441` stories) is evaluated once at the end of training using `best.pt`.

## 5. Tokenization Strategies

All three tokenizers inherit from `BaseTokenizer` (`src/tokenizers/base_tokenizer.py`), share the exact same four special token indices (`<pad>=0`, `<unk>=1`, `<bos>=2`, `<eos>=3`), and are instantiated via `get_tokenizer()` (`src/tokenizers/tokenizer_factory.py`):

1. **Character Tokenizer (`src/tokenizers/character_tokenizer.py`, $V = 100$)**:
   - Maps individual characters to integer IDs (`4` special tokens + top `96` training characters sorted deterministically; any unseen character maps to `<unk>=1`).
   - Produces **`1.000` characters per target token** (`19,190,318` validation targets and `80,193,987` test targets). A 128-token context window spans exactly `128` characters (~20–25 English words).
2. **Word Tokenizer (`src/tokenizers/word_tokenizer.py`, $V = 10,000$)**:
   - Splits text via regex (`r"\n|[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+|[^\w\s]"`), preserving contractions, numbers, newlines, and punctuation as discrete tokens. Retains the `9,996` most frequent training tokens plus `4` special tokens; out-of-vocabulary words map to `<unk>=1`.
   - Compresses text to **`4.150` characters per target token** on validation (`4,623,638` targets) and **`4.127` characters per target token** on test (`19,432,029` targets). A 128-token window spans ~530 characters (~95–105 words).
3. **Byte-Level BPE Tokenizer (`src/tokenizers/bpe_tokenizer.py`, $V = 8,000$)**:
   - Trained from scratch on the TinyStories training split using HuggingFace `tokenizers` (`models.BPE`, `pre_tokenizers.ByteLevel(add_prefix_space=False)`, `min_frequency=2`).
   - Compresses text to **`4.108` characters per target token** on validation (`4,671,739` targets) and **`4.087` characters per target token** on test (`19,621,411` targets), decomposing rare words into subword units without `<unk>` loss.

**Why Perplexity Cannot Be Compared Across Tokenizers**: Token-level perplexity $\text{PPL} = \exp(\text{CE}_{\text{nats}})$ measures the effective branching factor *per token*. Selecting among `100` characters naturally yields a much smaller branching factor (`PPL = 2.5982`) than selecting among `8,000` BPE subwords (`PPL = 15.6563`) or `10,000` words (`PPL = 15.9874`), even when the BPE and Word models assign higher probability to the complete English text. Cross-tokenizer comparisons must therefore use **Bits-Per-Character (BPC)**.

## 6. GPT-2 Architecture Implementation

Implemented from scratch in `src/model/` (`attention.py`, `transformer_block.py`, `gpt.py`, `parameter_count.py`), our `GPTModel` follows the GPT-2 pre-LayerNorm decoder-only design:

```text
Input Token IDs: idx [Batch B, Context Length T <= 128]
   │
   ├──► Token Embedding: wte (V × d_model) ◄───────┐
   ├──► Position Embedding: wpe (128 × d_model)    │ (Weight Tying:
   ▼                                               │  lm_head.weight = wte.weight)
Dropout (wte(idx) + wpe(0..T-1))                   │
   │                                               │
   ▼                                               │
┌──────────────────────────────────────────────┐   │
│ TransformerBlock × n_layers                  │   │
│  1. x = x + CausalSelfAttention(LayerNorm(x))│   │
│     • Q, K, V Projections (d_model → d_model)│   │
│     • Split into n_heads (head_dim = d/h)    │   │
│     • Scaled Dot-Product: (Q K^T) / sqrt(d_k)│   │
│     • Lower-Triangular Causal Mask (t' <= t) │   │
│     • Softmax → Value Aggregation → OutProj  │   │
│  2. x = x + MLP(LayerNorm(x))                │   │
│     • Linear(d_model → d_ff)                 │   │
│     • GELU(approximate='tanh')               │   │
│     • Linear(d_ff → d_model)                 │   │
└──────────────────────────────────────────────┘   │
   │                                               │
   ▼                                               │
Final LayerNorm: ln_f (d_model)                    │
   │                                               │
   ▼                                               │
Language Model Head: Linear(d_model → V, bias=False)┘
   │
   ▼
Output Logits [Batch B, Context Length T, Vocab Size V]
```

- **Weight Initialization**: Linear and embedding weights are initialized from $\mathcal{N}(0, 0.02)$, biases to zero, and residual output projections (`out_proj.weight`, `fc_out.weight`) are scaled by $\frac{1}{\sqrt{2 \cdot n_{\text{layers}}}}$.
- **Programmatic Parameter Accounting (`src/model/parameter_count.py`)**: Verifies that the sum of unique parameters across token embeddings, position embeddings, attention projections, MLP layers, and LayerNorms equals `trainable_parameters` without double-counting tied embedding weights.

## 7. Training Methodology & Actual Counters

All six experiments were trained under a controlled optimization protocol (`config/base.yaml` and `src/training/`):
- **Random Seed**: `42` (`PYTHONHASHSEED`, `random`, `numpy`, `torch`, `torch.cuda`, and deterministic DataLoader generator).
- **Context Length (`block_size`)**: `128` tokens.
- **Effective Batch Size**: `64` sequences per optimization step, executed via `physical_batch_size = 32` and `grad_accum_steps = 2`.
- **Optimizer**: `AdamW` ($\beta_1 = 0.9, \beta_2 = 0.95$), with decoupled `weight_decay = 0.01` applied strictly to 2D weight matrices (excluding 1D biases and LayerNorm gains/biases).
- **Learning-Rate Schedule (`TokenCosineScheduler`)**: Driven directly by `tokens_seen`—linear warmup over the first `5%` of the token budget (`1,000,000` tokens), followed by cosine decay down to `10%` of the peak learning rate (`min_lr_frac = 0.1`). Peak learning rates: `0.001` (1M models), `0.0008` (2M BPE), `0.0006` (5M BPE), and `0.0005` (10M BPE).
- **Gradient Clipping & Precision**: Global gradient norm clipped at `1.0`; CUDA Automatic Mixed Precision (`amp: true`) enabled with `torch.amp.GradScaler`.
- **Target Budget vs. Actual Processed Tokens**: Training halts on the first optimization step where cumulative non-padding target tokens reach $\ge 20,000,000$:
  - `gpt_char_s42`: `2,615` steps $\rightarrow$ **`20,001,373` tokens** (`+1,373` token batch overshoot), `20,001,373` characters, `127,887` stories.
  - `gpt_word_s42`: `3,240` steps $\rightarrow$ **`20,002,755` tokens** (`+2,755` token batch overshoot), `82,535,552` characters, `163,727` stories.
  - `gpt_bpe_s42`, `gpt_2m_bpe_s42`, `gpt_5m_bpe_s42`, `gpt_10m_bpe_s42`: `3,222` steps $\rightarrow$ **`20,002,736` tokens** (`+2,736` token batch overshoot), `81,756,864` characters, `162,949` stories.
- **Validation & Checkpointing**: Evaluated every `2,000,000` tokens on a deterministic `2,000`-story validation subset (`best.pt` updated whenever subset validation loss improves; `last.pt` saved at every interval) plus additional evaluations at `5M`, `10M`, `15M`, and `20M` raw characters (`matched_char_evals.csv`).

## 8. Evaluation Metrics

Implemented in `src/evaluation/` (`validate.py`, `test.py`, `metrics.py`, `bpc.py`, `position_loss.py`, `efficiency.py`):
- **Cross-Entropy Loss (`cross_entropy_nats`)**: Mean negative log-likelihood in natural log units ($\text{nats}$) over all non-padding target tokens:
  $$\mathcal{L}_{\text{CE}} = -\frac{1}{M}\sum_{i=1}^{M} \ln P_\theta(y_i \mid y_{<i})$$
- **Perplexity (`perplexity`)**: $\text{PPL} = \exp(\mathcal{L}_{\text{CE}})$. Valid only for comparing models that share the **same** tokenizer and vocabulary.
- **Bits-Per-Character (`bpc`)**: Total negative log-likelihood converted from nats to bits ($\div \ln 2$) and normalized by the exact number of original characters $C_{\text{orig}}$ in the evaluated split (`19,190,318` validation chars; `80,193,987` test chars):
  $$\text{BPC} = \frac{M \cdot \mathcal{L}_{\text{CE}}}{\ln(2) \cdot C_{\text{orig}}}$$
  Because $C_{\text{orig}}$ is identical across Character, Word, and BPE on the held-out splits, BPC measures true text compression in bits per original character regardless of tokenization granularity.
- **Top-1 & Top-5 Accuracy (`top1_accuracy`, `top5_accuracy`)**: Fraction of non-padding target positions where the ground-truth next token ranks #1 or within the top 5 predicted logits.
- **Position-Wise Loss (`loss_by_position`)**: Average cross-entropy loss at each context offset $t \in \{1, \dots, 128\}$.
- **Efficiency Metrics**: Training throughput (`train_tokens_per_sec`), cumulative training duration (`train_seconds`), peak allocated GPU VRAM (`peak_gpu_mem_mb`), and autoregressive generation speed (`tokens_per_sec` and `latency_ms`) across sequence lengths `32, 64, 128, 256, 512`.

## 9. Results Preview

All six experiments were executed on a Google Colab **NVIDIA Tesla T4 GPU** (`PyTorch 2.11.0+cu130`, `Python 3.13.16`, `AMP=True`):

| Run ID | Tokenizer ($V$) | Trainable Params | Val CE (nats) | Test CE (nats) | Test PPL *(within-tok)* | **Val BPC** | **Test BPC** | Test Top-1 Acc | Test Top-5 Acc | Train Time (s) | Throughput (tok/s) | Peak VRAM (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gpt_char_s42` | Character (`100`) | `1,000,240` | `0.9513` | `0.9548` | `2.5982` | `1.3725` | `1.3775` | `70.10%` | `92.34%` | `139.72` | `143,157.0` | `210.1` |
| `gpt_word_s42` | Word (`10,000`) | `1,000,496` | `2.7773` | `2.7718` | `15.9874` | `0.9654` | `0.9690` | `43.11%` | `68.58%` | `132.42` | `151,050.0` | `604.5` |
| `gpt_bpe_s42` | BPE (`8,000`) | `1,000,400` | `2.7538` | `2.7509` | `15.6563` | `0.9672` | `0.9710` | `42.98%` | `68.77%` | `131.62` | `151,975.5` | `518.0` |
| `gpt_2m_bpe_s42` | BPE (`8,000`) | `1,999,875` | `2.5499` | `2.5466` | `12.7640` | `0.8956` | `0.8989` | `45.81%` | `71.89%` | `158.16` | `126,470.2` | `592.0` |
| `gpt_5m_bpe_s42` | BPE (`8,000`) | `4,999,520` | `2.3395` | `2.3361` | `10.3404` | `0.8217` | `0.8246` | `48.81%` | `75.15%` | `201.75` | `99,147.0` | `758.1` |
| `gpt_10m_bpe_s42` | BPE (`8,000`) | `9,999,360` | `2.2435` | `2.2407` | `9.3999` | **`0.7879`** | **`0.7909`** | **`50.20%`** | **`76.57%`** | `316.76` | `63,148.4` | `1,034.3` |

For a complete statistical breakdown, matched-character-exposure analysis, scaling law calculations, plot-by-plot interpretation, and qualitative generation analysis, see **[`docs/EVALUATION_AND_RESULTS.md`](docs/EVALUATION_AND_RESULTS.md)**.

## 10. Repository Structure

```text
GPT-Next-Token-Research/
├── README.md
├── .gitignore
├── requirements.txt
├── config/
│   ├── base.yaml
│   ├── character.yaml
│   ├── word.yaml
│   ├── bpe.yaml
│   └── scaling/
│       ├── gpt_2m_bpe.yaml
│       ├── gpt_5m_bpe.yaml
│       └── gpt_10m_bpe.yaml
├── data/
│   ├── README.md
│   └── tokenizers/
│       ├── character/char_vocab.json
│       ├── word/word_vocab.json
│       └── bpe/bpe_tokenizer.json
├── docs/
│   ├── EVALUATION_AND_RESULTS.md
│   └── REPOSITORY_GUIDE.md
├── src/
│   ├── __init__.py
│   ├── utils/        (seed.py, device.py, config.py, logging.py)
│   ├── tokenizers/   (base_tokenizer.py, character_tokenizer.py, word_tokenizer.py, bpe_tokenizer.py, tokenizer_factory.py)
│   ├── data/         (download_dataset.py, split_dataset.py, preprocess.py, dataset.py)
│   ├── model/        (attention.py, transformer_block.py, gpt.py, parameter_count.py)
│   ├── training/     (optimizer.py, scheduler.py, checkpoint.py, trainer.py, train.py)
│   ├── evaluation/   (bpc.py, position_loss.py, efficiency.py, metrics.py, validate.py, test.py)
│   └── generation/   (sampling.py, generate.py)
├── scripts/          (prepare_data.py, run_pilot.py, run_character.py, run_word.py, run_bpe.py, run_scaling.py, run_all.py, generate_text.py, plot_results.py)
├── tests/            (test_tokenizers.py, test_dataset.py, test_gpt.py, test_causal_mask.py, test_training.py)
├── notebooks/
│   └── colab_training.ipynb
├── outputs/
│   ├── summaries/    (6 JSON summary files)
│   ├── metrics/      (3 CSV comparison tables)
│   ├── generations/  (6 JSON story generation files)
│   ├── plots/        (11 PNG figures)
│   └── logs/         (6 run directories with train_steps.csv, val_intervals.csv, matched_char_evals.csv, events.jsonl, resolved_config.yaml)
└── reports/
    ├── methodology.md
    ├── experiment_results.md
    └── final_report.md
```

## 11. System Requirements

- **Software**: Python `3.10+` (tested on `3.13.5` locally and `3.13.16` on Google Colab), PyTorch `2.1+` with CUDA support recommended.
- **Execution Modes**:
  - **Local CPU**: Suitable for running unit tests (`pytest`), inspecting metrics/plots, and generating short text samples. Not recommended for full 20M-token training.
  - **Local NVIDIA GPU (e.g., RTX 3050 4GB Laptop GPU)**: Validated for smoke tests, pilot runs, and full training using `amp: true` and automatic gradient accumulation (`physical_batch_size: 32` or `16`).
  - **Google Colab GPU (Tesla T4 16GB / L4)**: Recommended for fastest execution of all six 20M-token runs (~19 minutes total training + evaluation time across all six models on a Tesla T4).

## 12. Installation & Environment Setup

### Option A — Clone from GitHub
```bash
git clone <REPOSITORY_URL>
cd <REPOSITORY_FOLDER>
```

### Option B — Download Repository ZIP
1. Click **Code → Download ZIP** on GitHub.
2. Extract the ZIP archive to a local folder.
3. Open a terminal (PowerShell on Windows or Bash on Linux/macOS) inside the extracted project root folder.

### Create and Activate a Python Virtual Environment

**Windows (PowerShell)**:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script execution with an `ExecutionPolicy` error, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process` in the current terminal window, then re-run `.\.venv\Scripts\Activate.ps1`.)*

**Linux / macOS (Bash/Zsh)**:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 13. PyTorch Installation (Install Before `requirements.txt`)

Install the appropriate **PyTorch** build for your hardware **before** installing `requirements.txt` by consulting the official selector at **[https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)**:

- **Local NVIDIA GPU (CUDA)**: Copy the command from the PyTorch selector matching your OS and CUDA version (for example, `pip install torch --index-url https://download.pytorch.org/whl/cu126`).
- **Local CPU-Only**: Copy the CPU wheel command from the PyTorch selector (for example, `pip install torch --index-url https://download.pytorch.org/whl/cpu`).
- **Google Colab**: **Do not reinstall PyTorch.** Google Colab comes with a preconfigured CUDA-enabled PyTorch build (`2.11.0+cu130` in our experiments); preserve the preinstalled build.

## 14. Install Remaining Dependencies

Because `requirements.txt` specifies `torch>=2.1.0` without pinning a CPU wheel, running `pip install -r requirements.txt` after installing your CUDA PyTorch build will detect your installed `torch` package and install only the remaining libraries:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 15. Verify Installation & Run Unit Tests

Run these commands to verify Python, PyTorch, CUDA availability, and GPU detection:

```bash
python -c "import sys, torch; print('Python:', sys.version.split()[0], '| PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Run the mandatory `pytest` verification suite (5 test modules covering tokenizers, dataset chunking, 1M parameter budgets, causal masking, and checkpoint resumption):

```bash
pytest -v tests/
```

## 16. Running Locally

### 16.1 Verify Exact Parameter Counts Across All Six Models
```bash
python -c "from src.utils.config import load_config; from src.model.gpt import build_model; from src.model.parameter_count import count_model_parameters, format_parameter_report; [print(format_parameter_report(count_model_parameters(build_model(load_config(c)['model'], vocab_size=load_config(c)['tokenizer']['vocab_size'])), load_config(c)['model']['target_parameters'])) for c in ['config/character.yaml','config/word.yaml','config/bpe.yaml','config/scaling/gpt_2m_bpe.yaml','config/scaling/gpt_5m_bpe.yaml','config/scaling/gpt_10m_bpe.yaml']]"
```

### 16.2 Quick Smoke Test (For Fast Local Debugging Only)
To verify the pipeline on a tiny 500-story slice and 20,000-token budget (do **not** use smoke-test outputs as official results):
```bash
python scripts/prepare_data.py --max-train-stories 500 --max-val-stories 100 --max-test-stories 100 --force-rebuild
python scripts/run_bpe.py --token-budget 20000 --out-root outputs/smoke_test --no-resume
```
*(Important: Before running official experiments after a smoke test, delete `data/tokenizers/*` and `data/cache/*` or pass `--force-rebuild` to `prepare_data.py` so the full training vocabularies of `100`, `10,000`, and `8,000` are built.)*

### 16.3 Prepare Full Dataset, Tokenizers & 128-Token Caches
```bash
python scripts/prepare_data.py --tokenizers character word bpe --force-rebuild
```

### 16.4 Run a Pilot Experiment
```bash
python scripts/run_pilot.py --tokenizer bpe --lrs 0.0006 0.001 0.002 --pilot-tokens 2000000 --out-root outputs/runs_pilot
```

### 16.5 Run Official 20M-Token Experiments Sequentially
```bash
# Stage 1: Official 1M Tokenizer Comparison
python scripts/run_character.py --amp
python scripts/run_word.py --amp
python scripts/run_bpe.py --amp

# Stage 2: Official BPE Scaling Experiments (shares gpt_bpe_s42 as the 1M baseline)
python scripts/run_scaling.py --scales 2m --amp
python scripts/run_scaling.py --scales 5m --amp
python scripts/run_scaling.py --scales 10m --amp
```

### 16.6 Resume an Interrupted Experiment
Checkpoints (`last.pt` and `best.pt`) are saved atomically every `2,000,000` tokens. Re-running the same command without `--no-resume` automatically resumes from `last.pt`:
```bash
python scripts/run_scaling.py --scales 10m --amp
```

### 16.7 Generate Stories & Rebuild All Plots/Tables
```bash
python scripts/generate_text.py --ckpt outputs/checkpoints/gpt_10m_bpe_s42/best.pt --out-dir outputs/generations
python scripts/plot_results.py --summary-dirs outputs/summaries --logs-root outputs/logs --plots-dir outputs/plots --metrics-dir outputs/metrics
```

## 17. Running on Google Colab

The notebook [`notebooks/colab_training.ipynb`](notebooks/colab_training.ipynb) executes the complete workflow on a Colab GPU while persisting all checkpoints and results directly to Google Drive:
1. Upload the project folder (or `GPT-Next-Token-Research.zip`) to your Google Drive.
2. Open `notebooks/colab_training.ipynb` in Google Colab and select **Runtime → Change runtime type → T4 GPU**.
3. **Cell 1**: Mount Google Drive at `/content/drive` and create `/content/drive/MyDrive/GPT_Next_Token_Research_Outputs`.
4. **Cell 2**: Inspect GPU hardware (`!nvidia-smi`, `print_device_banner()`) and install missing packages via `!pip install -q -r requirements.txt` (preserving Colab's preinstalled CUDA PyTorch).
5. **Cell 3**: Run `!pytest -v tests/` to verify all 5 test suites pass.
6. **Cell 4**: Run `!python scripts/prepare_data.py --tokenizers character word bpe` to build the deterministic splits, train the three tokenizers (`V=100`, `V=10000`, `V=8000`), and write the memory-mapped 128-token chunk caches on Colab's fast local SSD.
7. **Cell 5**: Run `!python scripts/run_pilot.py ... --out-root "$DRIVE_OUT/runs_pilot"` to measure empirical GPU throughput.
8. **Cell 6**: Run `run_character.py`, `run_word.py`, and `run_bpe.py` with `--out-root "$DRIVE_OUT"`.
9. **Cell 7**: Run `run_scaling.py --scales 2m 5m 10m --out-root "$DRIVE_OUT"`.
10. **Cell 8**: Run `generate_text.py` across all trained `best.pt` checkpoints into `"$DRIVE_OUT/generations"`.
11. **Cell 9**: Run `plot_results.py` to export the CSV comparison tables into `"$DRIVE_OUT/metrics"` and all 11 plots into `"$DRIVE_OUT/plots"`.

## 18. Outputs & Artifact Organization

| Path | Description | Committed to Git? |
| :--- | :--- | :---: |
| `outputs/summaries/<run_id>.json` | Complete run metadata, parameter breakdown, validation/test metrics, 128-position losses, and generation latency benchmark | **Yes** (~7 KB each) |
| `outputs/metrics/*.csv` | Cross-experiment summary tables (`all_experiments_summary.csv`, `official_1m_comparison.csv`, `gpt_scaling_comparison.csv`) | **Yes** (~1 KB each) |
| `outputs/logs/<run_id>/` | Step-level training logs (`train_steps.csv`), 2M-token validation curves (`val_intervals.csv`), matched-character evaluations (`matched_char_evals.csv`), `events.jsonl`, and `resolved_config.yaml` | **Yes** (~25 KB/run) |
| `outputs/generations/<run_id>_generations.json` | Greedy and nucleus-sampled story continuations across 3 standard prompts | **Yes** (~5 KB each) |
| `outputs/plots/01_*.png` .. `11_*.png` | 11 publication-quality 300-DPI diagnostic figures | **Yes** (~2.1 MB total) |
| `outputs/checkpoints/<run_id>/{best,last}.pt` | Full PyTorch model, optimizer, scheduler, and RNG checkpoints (`12 MB` to `120.1 MB` per file) | **No** (Excluded via `.gitignore`; see [`docs/REPOSITORY_GUIDE.md`](docs/REPOSITORY_GUIDE.md)) |

## 19. Reproducibility

Every run is controlled by YAML configuration files (`config/`) and seeded with `seed = 42`. Checkpoints (`best.pt`, `last.pt`) serialize `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `step`, `tokens_seen`, `chars_seen`, `stories_seen`, and full Python/NumPy/PyTorch/CUDA RNG states (`src/utils/seed.py`) so interrupted sessions resume deterministically.

## 20. Limitations & Future Work

- **Single-Budget Cross-Tokenizer Scope**: Character, Word, and BPE were compared only at the `1M` parameter budget.
- **BPE-Only Parameter Scaling**: Only the BPE model was scaled to `2M`, `5M`, and `10M` parameters; we cannot extrapolate whether Character or Word models would scale at the same rate.
- **Fixed 20M-Token Training Horizon**: Scaling up to `10M` parameters under a fixed `20M`-token budget (~2 tokens per parameter at 10M vs. ~20 tokens per parameter at 1M) means larger models are increasingly token-constrained rather than compute-saturated.
- **Single Random Seed**: All main runs used `seed = 42` without multi-seed variance bars.
- **Future Work**: Extend `build_model()` in `src/model/gpt.py` to integrate selective state-space models (**Mamba**) under the identical dataset split, tokenizers, and BPC evaluation harness; conduct multi-seed runs and Chinchilla-proportional token scaling for larger models.

## 21. Citations & Acknowledgements

- **Dataset**: Ronen Eldan and Yuanzhi Li, *"TinyStories: How Small Can Language Models Be and Still Speak Coherent English?"*, arXiv:2305.07759 (2023). Dataset hosted at [https://huggingface.co/datasets/roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories).
- **Architecture Reference**: Alec Radford et al., *"Language Models are Unsupervised Multitask Learners"* (GPT-2, OpenAI, 2019).
- **Core Libraries**: [PyTorch](https://pytorch.org/), HuggingFace [`datasets`](https://github.com/huggingface/datasets) & [`tokenizers`](https://github.com/huggingface/tokenizers), NumPy, Pandas, Matplotlib, and Seaborn.
