# GitHub Repository Preparation & Publishing Guide

This document lists which files should be committed to GitHub, which files must be excluded due to size or reproducibility best practices, and how to publish the binary `.pt` model checkpoints.

## 1. File Size Audit of Completed Experiment Outputs

From our inspection of `GPT_Next_Token_Research_Outputs`:

| Category | Path Pattern | Count | Approximate Size | GitHub Action |
| :--- | :--- | :---: | :---: | :--- |
| **Source Code & Configs** | `src/**`, `scripts/**`, `tests/**`, `config/**` | 38 files | `~140 KB` total | **Commit to Git** |
| **Colab Notebook** | `notebooks/colab_training.ipynb` | 1 file | `148.8 KB` | **Commit to Git** |
| **Trained Tokenizers** | `data/tokenizers/{character,word,bpe}/*` | 3 files | `~450 KB` total | **Commit to Git** |
| **Summary JSONs** | `outputs/summaries/*.json` | 6 files | `6.8 KB` each (`~41 KB` total) | **Commit to Git** |
| **Metrics CSVs** | `outputs/metrics/*.csv` | 3 files | `0.8–1.3 KB` each (`~3.1 KB` total) | **Commit to Git** |
| **Training & Val Logs** | `outputs/logs/<run_id>/*.{csv,jsonl,yaml}` | 30 files | `~27 KB` per run (`~162 KB` total) | **Commit to Git** |
| **Generated Stories** | `outputs/generations/*_generations.json` | 6 files | `2.8–4.9 KB` each (`~27 KB` total) | **Commit to Git** |
| **Diagnostic Plots** | `outputs/plots/01_*.png` .. `11_*.png` | 11 files | `144–271 KB` each (`~2.12 MB` total) | **Commit to Git** |
| **1M–5M Checkpoints** | `outputs/checkpoints/gpt_{char,word,bpe,2m,5m}_s42/*.pt` | 10 files | `12.1 MB` to `60.1 MB` each | **Exclude from Git** (Publish via Releases / Drive) |
| **10M Checkpoints** | `outputs/checkpoints/gpt_10m_bpe_s42/{best,last}.pt` | 2 files | **`120.13 MB` (`120,128,347` B) each** | **MUST Exclude from normal Git** (>100 MB GitHub limit) |
| **Dataset & `.npy` Caches** | `data/raw/`, `data/splits/`, `data/cache/` | — | `~3.5 GB` total | **Exclude from Git** (Rebuilt via `prepare_data.py`) |

## 2. Why `outputs/checkpoints/` Must Not Be Committed Directly with `git add`

GitHub enforces a strict **100 MB per-file hard limit** on standard Git pushes. Because `outputs/checkpoints/gpt_10m_bpe_s42/best.pt` and `last.pt` store the 10M-parameter model weights plus two FP32 AdamW momentum/variance buffers (`12 bytes × 10,000,000 parameters`), each file is **`120.13 MB`**. Attempting to commit them directly will cause `git push` to be rejected by GitHub (`remote: error: File ... is 114.56 MB; this exceeds GitHub's file size limit of 100.00 MB`).

Our root `.gitignore` therefore excludes `outputs/checkpoints/` and `*.pt` while tracking all JSON summaries, CSV tables, training logs, text generations, and PNG plots (~2.5 MB total).

## 3. Recommended Ways to Publish the `.pt` Checkpoints

1. **Option 1 — GitHub Releases (Recommended & Free)**:
   - After pushing the repository code and `outputs/` results to GitHub, go to **Releases → Draft a new release** (e.g., tag `v1.0.0`).
   - Rename each `best.pt` to `<run_id>_best.pt` (e.g., `gpt_char_s42_best.pt`, `gpt_word_s42_best.pt`, `gpt_bpe_s42_best.pt`, `gpt_2m_bpe_s42_best.pt`, `gpt_5m_bpe_s42_best.pt`, `gpt_10m_bpe_s42_best.pt`) and attach them as Release binaries (GitHub Releases allow up to **2 GB per file**).
2. **Option 2 — Google Drive Shared Folder**:
   - Keep the checkpoints in your Google Drive folder (`GPT_Next_Token_Research_Outputs/checkpoints/`) with view access enabled and link it in the release notes.
3. **Option 3 — Git LFS (Optional)**:
   - Only if you want `.pt` files inside the Git tree itself, run `git lfs install && git lfs track "*.pt"` prior to staging (note that free GitHub accounts have a 1 GB Git LFS storage/bandwidth quota).

## 4. Exact Commands to Stage, Verify, and Push the Clean Repository

```bash
# 1. Initialize Git (if not already initialized)
git init

# 2. Verify that no .pt files, data caches, or .venv files are staged
git status

# 3. Stage all source code, documentation, and lightweight research results
git add .

# 4. Double-check that no staged file exceeds 10 MB
python -c "import subprocess, pathlib; files = subprocess.check_output(['git', 'diff', '--cached', '--name-only'], text=True).splitlines(); large = [(f, pathlib.Path(f).stat().st_size/1e6) for f in files if pathlib.Path(f).exists() and pathlib.Path(f).stat().st_size > 10e6]; print('Large staged files (>10MB):', large)"

# 5. Commit and push to GitHub
git commit -m "Complete GPT-2 next-token prediction research implementation and 6-experiment evaluation suite"
git branch -M main
git remote add origin <REPOSITORY_URL>
git push -u origin main
```
