# Dataset Acquisition, Deterministic Splitting & Preprocessing Guide

This directory stores dataset artifacts for the **GPT Next-Token Prediction** experiments on [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories).

## Directory Layout

```text
data/
├── README.md          # This guide (committed to Git)
├── tokenizers/        # Trained Character (V=100), Word (V=10,000), and BPE (V=8,000) vocabularies
├── raw/               # HuggingFace Arrow cache (excluded from Git via .gitignore)
├── splits/            # Deterministic train/validation/test JSONL splits (excluded from Git)
└── cache/             # Memory-mapped 128-token NumPy arrays (.npy) per tokenizer (excluded from Git)
```

## Verified Split Statistics (`seed = 42`)

When `python scripts/prepare_data.py` runs, `src/data/split_dataset.py` downloads `roneneldan/TinyStories` once and constructs a single deterministic split shared across all three tokenizers:

| Split Name | File | Story Count | Original Character Count | Character Targets | Word Targets ($V=10,000$) | BPE Targets ($V=8,000$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Training** | `data/splits/train.jsonl` | `~2,008,288` (`300,000` cached) | — | $>250,000,000$ | $>60,000,000$ | $>60,000,000$ |
| **Validation** | `data/splits/validation.jsonl` | **`21,990`** | **`19,190,318`** | **`19,190,318`** | **`4,623,638`** | **`4,671,739`** |
| **Test** | `data/splits/test.jsonl` | **`89,441`** | **`80,193,987`** | **`80,193,987`** | **`19,432,029`** | **`19,621,411`** |

## How to Rebuild All Data & Caches

From the repository root, run:

```bash
python scripts/prepare_data.py --tokenizers character word bpe
```

- **Zero Data Leakage**: Tokenizer vocabularies (`data/tokenizers/`) are fit exclusively on `data/splits/train.jsonl`.
- **Streaming Memory-Mapped Caching**: `src/data/preprocess.py` uses two-pass `numpy.lib.format.open_memmap` streaming so peak host RAM stays small even when chunking hundreds of thousands of stories.
