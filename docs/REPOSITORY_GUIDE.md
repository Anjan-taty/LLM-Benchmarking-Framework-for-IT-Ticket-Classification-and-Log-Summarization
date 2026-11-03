# 🚀 GitHub Repository Preparation & Publishing Guide

This guide explains how to prepare the research repository for GitHub publication, manage large experiment outputs, and publish trained model checkpoints without exceeding GitHub's file-size limits.

## 📦 1. Experiment Output Audit

The following audit summarizes the contents of `GPT_Next_Token_Research_Outputs` and the recommended action for each category.

| Category | Files / Path | Count | Approx. Size | GitHub Action |
|---|---|---:|---:|---|
| Source Code & Configs | `src/`, `scripts/`, `tests/`, `config/` | 38 | 140 KB | <badge color="success">Commit</badge> |
| Colab Notebook | `notebooks/colab_training.ipynb` | 1 | 148.8 KB | <badge color="success">Commit</badge> |
| Trained Tokenizers | `data/tokenizers/{character,word,bpe}/` | 3 | 450 KB | <badge color="success">Commit</badge> |
| Summary JSONs | `outputs/summaries/*.json` | 6 | 41 KB | <badge color="success">Commit</badge> |
| Metrics CSVs | `outputs/metrics/*.csv` | 3 | 3.1 KB | <badge color="success">Commit</badge> |
| Training & Validation Logs | `outputs/logs/` | 30 | 162 KB | <badge color="success">Commit</badge> |
| Generated Stories | `outputs/generations/*.json` | 6 | 27 KB | <badge color="success">Commit</badge> |
| Diagnostic Plots | `outputs/plots/01_*.png` – `11_*.png` | 11 | 2.12 MB | <badge color="success">Commit</badge> |
| Model Checkpoints | `outputs/checkpoints/**/*.pt` | 12 | Large | <badge color="warning">Exclude from Git</badge> |
| Dataset & Caches | `data/raw/`, `data/splits/`, `data/cache/` | — | 3.5 GB | <badge color="warning">Exclude from Git</badge> |

**Recommended approach:** Commit the source code, configurations, trained tokenizer assets, experiment summaries, metrics, logs, generated samples, and plots. Keep large datasets, caches, and model checkpoints outside the normal Git repository.

## ⚠️ 2. Why Model Checkpoints Must Be Excluded

GitHub enforces a **100 MB per-file limit** for regular Git pushes.

The 10M-parameter GPT checkpoint files are approximately 120.13 MB each:

- `gpt_10m_bpe_s42/best.pt`
- `gpt_10m_bpe_s42/last.pt`

Each checkpoint contains model weights and optimizer state, including two FP32 AdamW momentum and variance buffers.

The approximate optimizer-state storage alone is:

`10,000,000 parameters × 12 bytes = 120 MB`

Therefore, committing these files directly can cause GitHub to reject the push.

### Recommended `.gitignore` rules

Ensure the root `.gitignore` includes:

```gitignore
# Model checkpoints
outputs/checkpoints/
*.pt

# Dataset files and generated caches
data/raw/
data/splits/
data/cache/

# Python environments and cache
.venv/
venv/
__pycache__/
*.py[cod]

# Temporary files and logs
*.tmp
.DS_Store
```

These rules exclude large files while allowing lightweight research results to remain tracked.

## ☁️ 3. How to Publish Model Checkpoints

There are three practical options for distributing the trained `.pt` files.

### Option 1 — GitHub Releases (Recommended)

<badge color="success">Recommended</badge>

Use GitHub Releases to publish checkpoints separately from the source-code repository.

**Steps:**

1. Push the repository source code and lightweight experiment results.
2. Open the repository on GitHub.
3. Navigate to **Releases → Draft a new release**.
4. Create a release with a tag such as `v1.0.0`.
5. Rename checkpoint files using their experiment IDs.
6. Upload the checkpoint binaries as release assets.
7. Publish the release.

Suggested filenames:

```text
gpt_char_s42_best.pt
gpt_word_s42_best.pt
gpt_bpe_s42_best.pt
gpt_2m_bpe_s42_best.pt
gpt_5m_bpe_s42_best.pt
gpt_10m_bpe_s42_best.pt
```

GitHub Releases support individual assets up to 2 GB, making this suitable for the listed checkpoints.

### Option 2 — Google Drive

Keep the checkpoint files in the existing Google Drive folder:

```text
GPT_Next_Token_Research_Outputs/
└── checkpoints/
    ├── gpt_char_s42/
    ├── gpt_word_s42/
    ├── gpt_bpe_s42/
    ├── gpt_2m_bpe_s42/
    ├── gpt_5m_bpe_s42/
    └── gpt_10m_bpe_s42/
```

Enable appropriate viewer access and add the shared folder link to the repository documentation.

### Option 3 — Git LFS

Git Large File Storage (LFS) can track large checkpoint files within the repository workflow.

Install and configure it using:

```bash
git lfs install
git lfs track "*.pt"
```

Then commit the generated `.gitattributes` file along with the tracked files.

**Note:** Git LFS has separate storage and bandwidth quotas. Check the current limits of your GitHub plan before choosing this approach.

---

## 💻 4. Commands to Stage, Verify, and Push

Run the following commands from the project root directory.

### Step 1 — Initialize Git

If the repository has not already been initialized:

```bash
git init
```

### Step 2 — Check Repository Status

```bash
git status
```

Review the files and confirm that checkpoints, dataset caches, virtual environments, and other unwanted files are excluded.

### Step 3 — Stage Project Files

```bash
git add .
```

### Step 4 — Check for Large Staged Files

The following command identifies staged files larger than 10 MB:

```bash
python -c "import subprocess,pathlib; files=subprocess.check_output(['git','diff','--cached','--name-only'],text=True).splitlines(); large=[(f,round(pathlib.Path(f).stat().st_size/1e6,2)) for f in files if pathlib.Path(f).exists() and pathlib.Path(f).stat().st_size>10e6]; print('Large staged files (>10 MB):',large)"
```

If the output is:

```text
Large staged files (>10 MB): []
```

No staged files exceed the 10 MB review threshold.

Also verify that no checkpoint or unwanted dataset files are staged:

```bash
git diff --cached --name-only
```

### Step 5 — Commit Changes

```bash
git commit -m "Complete GPT-2 next-token prediction research implementation and evaluation"
```

### Step 6 — Set the Main Branch

```bash
git branch -M main
```

### Step 7 — Connect the GitHub Repository

Your repository:

```text
https://github.com/Kothapally-Anjan-Reddy/Next-token-prediction-research
```

Add the remote if it does not already exist:

```bash
git remote add origin https://github.com/Kothapally-Anjan-Reddy/Next-token-prediction-research.git
```

If `origin` already exists, check it first:

```bash
git remote -v
```

### Step 8 — Push to GitHub

```bash
git push -u origin main
```

---

## ✅ 5. Final Publishing Checklist

Use the checkboxes below to track your repository publishing progress.

- [ ] Source code and configuration files are included.
- [ ] Google Colab notebook is included.
- [ ] Trained tokenizer assets are included.
- [ ] All six official experiment summaries are included.
- [ ] Metrics CSV files and training logs are included.
- [ ] Generated text samples and diagnostic plots are included.
- [ ] Model checkpoints (`.pt`) are excluded from normal Git.
- [ ] Dataset files and generated caches are excluded.
- [ ] No API keys, credentials, or environment files are committed.
- [ ] No unwanted large files are staged.
- [ ] Repository documentation and result references are correct.
- [ ] GitHub push completes successfully.

## 🎯 6. Expected Repository Contents

The final GitHub repository should contain the complete research implementation and lightweight experimental evidence.

```text
Next-token-prediction-research/
│
├── configs/
├── data/
│   └── README.md
├── docs/
├── notebooks/
│   └── colab_training.ipynb
├── outputs/
│   ├── summaries/
│   ├── metrics/
│   ├── logs/
│   ├── generations/
│   └── plots/
├── reports/
├── scripts/
├── src/
├── tests/
├── tokenizers/
├── .gitignore
├── README.md
└── requirements.txt
```

Model checkpoints and large dataset caches remain separately available through the selected external storage method.

**Final recommendation:** Use GitHub for source code, documentation, and reproducible experiment results. Use GitHub Releases or Google Drive for large trained model checkpoints. This keeps the repository lightweight, organized, and easier for others to clone, inspect, and reproduce.
