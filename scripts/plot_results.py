import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
    }
)
sns.set_theme(style="whitegrid")


def load_all_summaries(summary_dirs: List[str]) -> List[Dict[str, Any]]:
    summaries: List[Dict[str, Any]] = []
    seen_ids = set()
    for d in summary_dirs:
        p = Path(d)
        if not p.exists():
            continue
        for jf in sorted(p.glob("*.json")):
            try:
                with open(jf, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if "run_id" in data and "validation" in data and data["run_id"] not in seen_ids:
                    seen_ids.add(data["run_id"])
                    summaries.append(data)
            except Exception:
                continue
    return summaries


def export_summary_tables(summaries: List[Dict[str, Any]], metrics_dir: Path) -> pd.DataFrame:
    rows = []
    for s in summaries:
        cfg = s.get("config", {})
        val = s.get("validation", {})
        tst = s.get("test", {})
        rows.append(
            {
                "run_id": s.get("run_id"),
                "architecture": s.get("architecture", cfg.get("architecture", "unknown")).upper(),
                "tokenizer": s.get("tokenizer", cfg.get("tokenizer", "unknown")).lower(),
                "vocab_size": cfg.get("vocab_size"),
                "trainable_params": s.get("trainable_params", s.get("trainable_parameters")),
                "tokens_seen": s.get("tokens_seen"),
                "chars_seen": s.get("chars_seen", None),
                "stories_seen": s.get("stories_seen", None),
                "steps": s.get("steps"),
                "train_sec": s.get("train_seconds"),
                "tokens_per_sec": s.get("train_tokens_per_sec"),
                "peak_gpu_mb": s.get("peak_gpu_mem_mb"),
                "val_ce_nats": val.get("cross_entropy_nats"),
                "val_ppl": val.get("perplexity"),
                "val_bpc": val.get("bpc"),
                "val_top1_acc": val.get("top1_accuracy"),
                "val_top5_acc": val.get("top5_accuracy"),
                "test_ce_nats": tst.get("cross_entropy_nats"),
                "test_ppl": tst.get("perplexity"),
                "test_bpc": tst.get("bpc"),
                "test_top1_acc": tst.get("top1_accuracy"),
                "test_top5_acc": tst.get("top5_accuracy"),
                "is_scaling": any(tag in str(s.get("run_id", "")) for tag in ("2m", "5m", "10m")),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        metrics_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(metrics_dir / "all_experiments_summary.csv", index=False)
        df[~df["is_scaling"]].to_csv(metrics_dir / "official_1m_comparison.csv", index=False)
        if df["is_scaling"].any():
            df[df["is_scaling"] | (df["run_id"] == "gpt_bpe_s42")].to_csv(
                metrics_dir / "gpt_scaling_comparison.csv", index=False
            )
    return df


def generate_all_11_plots(
    summaries: List[Dict[str, Any]],
    logs_root: Path,
    plots_dir: Path,
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    baseline_summaries = [
        s for s in summaries if not any(tag in str(s.get("run_id", "")) for tag in ("2m", "5m", "10m"))
    ]

    # Plot 1: Training loss vs training steps
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False
    for s in baseline_summaries:
        rid = s["run_id"]
        step_csv = logs_root / rid / "train_steps.csv"
        if step_csv.exists():
            sdf = pd.read_csv(step_csv)
            if not sdf.empty:
                ax.plot(sdf["step"], sdf["train_loss_nats"], label=f"{rid} ({s['tokenizer']})", linewidth=1.8)
                plotted = True
    if plotted:
        ax.set_title("Plot 1: Training Cross-Entropy Loss vs. Optimization Steps")
        ax.set_xlabel("Optimization Steps")
        ax.set_ylabel("Training Cross-Entropy Loss (nats)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(plots_dir / "01_train_loss_vs_steps.png")
    plt.close(fig)

    # Plot 2: Validation loss vs tokens seen
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False
    for s in baseline_summaries:
        rid = s["run_id"]
        val_csv = logs_root / rid / "val_intervals.csv"
        if val_csv.exists():
            vdf = pd.read_csv(val_csv)
            if not vdf.empty:
                ax.plot(
                    vdf["tokens_seen"] / 1e6,
                    vdf["val_loss_nats"],
                    marker="o",
                    label=f"{rid} (Loss nats)",
                )
                plotted = True
    if plotted:
        ax.set_title("Plot 2: Validation Cross-Entropy Loss vs. Tokens Seen")
        ax.set_xlabel("Training Tokens Seen (Millions)")
        ax.set_ylabel("Validation Cross-Entropy Loss (nats)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(plots_dir / "02_val_loss_vs_tokens.png")
    plt.close(fig)

    # Plot 3: Validation loss vs wall-clock time
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False
    for s in baseline_summaries:
        rid = s["run_id"]
        val_csv = logs_root / rid / "val_intervals.csv"
        if val_csv.exists():
            vdf = pd.read_csv(val_csv)
            if not vdf.empty:
                ax.plot(
                    vdf["wall_clock_train_sec"],
                    vdf["val_loss_nats"],
                    marker="s",
                    label=f"{rid}",
                )
                plotted = True
    if plotted:
        ax.set_title("Plot 3: Validation Cross-Entropy Loss vs. Wall-Clock Training Time")
        ax.set_xlabel("Cumulative Training Time (seconds)")
        ax.set_ylabel("Validation Cross-Entropy Loss (nats)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(plots_dir / "03_val_loss_vs_time.png")
    plt.close(fig)

    # Plot 4: Position-wise validation loss across 128 positions
    fig, ax = plt.subplots(figsize=(9, 5))
    plotted = False
    for s in baseline_summaries:
        pos_losses = s.get("validation", {}).get("loss_by_position", [])
        if pos_losses:
            positions = np.arange(1, len(pos_losses) + 1)
            ax.plot(positions, pos_losses, label=f"{s['run_id']} ({s['tokenizer']})", linewidth=1.6)
            plotted = True
    if plotted:
        ax.set_title("Plot 4: Position-Wise Validation Loss Across 128-Token Context Window")
        ax.set_xlabel("Context Window Position (1 to 128)")
        ax.set_ylabel("Average Cross-Entropy Loss (nats)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(plots_dir / "04_loss_by_position.png")
    plt.close(fig)

    if not baseline_summaries:
        return

    df_base = pd.DataFrame(
        [
            {
                "run_id": s["run_id"],
                "arch": s.get("architecture", s.get("config", {}).get("architecture", "gpt")).upper(),
                "tokenizer": s.get("tokenizer", s.get("config", {}).get("tokenizer", "")).upper(),
                "label": f"{s.get('architecture', 'gpt').upper()}-{s.get('tokenizer', '').upper()}",
                "tokens_per_sec": s.get("train_tokens_per_sec", 0.0),
                "peak_gpu_mem_mb": s.get("peak_gpu_mem_mb", 0.0),
                "test_ppl": s.get("test", {}).get("perplexity", s.get("validation", {}).get("perplexity", np.nan)),
                "test_bpc": s.get("test", {}).get("bpc", s.get("validation", {}).get("bpc", np.nan)),
                "top1_acc": s.get("test", {}).get("top1_accuracy", s.get("validation", {}).get("top1_accuracy", 0.0))
                * 100.0,
                "top5_acc": s.get("test", {}).get("top5_accuracy", s.get("validation", {}).get("top5_accuracy", 0.0))
                * 100.0,
            }
            for s in baseline_summaries
        ]
    )

    # Plot 5: Training throughput comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=df_base, x="label", y="tokens_per_sec", hue="tokenizer", dodge=False, ax=ax)
    ax.set_title("Plot 5: Training Throughput Comparison (1M Parameter Models)")
    ax.set_xlabel("Architecture - Tokenizer")
    ax.set_ylabel("Training Throughput (tokens / second)")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(plots_dir / "05_training_throughput.png")
    plt.close(fig)

    # Plot 6: Peak GPU memory comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=df_base, x="label", y="peak_gpu_mem_mb", hue="tokenizer", dodge=False, ax=ax)
    ax.set_title("Plot 6: Peak GPU VRAM Allocation During Training")
    ax.set_xlabel("Architecture - Tokenizer")
    ax.set_ylabel("Peak Allocated GPU Memory (MB)")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(plots_dir / "06_peak_gpu_memory.png")
    plt.close(fig)

    # Plot 7: Generation speed vs sequence length
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False
    for s in baseline_summaries:
        gbench = s.get("generation_benchmark", {})
        if gbench:
            lengths = sorted(int(k) for k in gbench.keys())
            speeds = [gbench[str(k)]["tokens_per_sec"] for k in lengths]
            ax.plot(lengths, speeds, marker="o", linewidth=1.8, label=s["run_id"])
            plotted = True
    if plotted:
        ax.set_title("Plot 7: Autoregressive Generation Speed vs. Sequence Length")
        ax.set_xlabel("Generated Sequence Length (tokens)")
        ax.set_ylabel("Generation Throughput (tokens / second)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(plots_dir / "07_generation_speed_vs_length.png")
    plt.close(fig)

    # Plot 8: Perplexity comparison within each tokenizer
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=False)
    for idx, tok_name in enumerate(["CHAR", "WORD", "BPE"]):
        sub = df_base[df_base["tokenizer"].str.startswith(tok_name[:4])]
        ax = axes[idx]
        if not sub.empty:
            sns.barplot(data=sub, x="arch", y="test_ppl", ax=ax, palette="Blues_d")
        ax.set_title(f"{tok_name} Tokenizer Perplexity")
        ax.set_xlabel("Architecture")
        ax.set_ylabel("Test Perplexity (lower is better)")
    fig.suptitle("Plot 8: Perplexity Comparison Within Each Tokenizer (Not Comparable Across Tokenizers)", y=1.03)
    fig.tight_layout()
    fig.savefig(plots_dir / "08_perplexity_within_tokenizer.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 9: BPC comparison across tokenizers
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=df_base, x="label", y="test_bpc", hue="tokenizer", dodge=False, ax=ax)
    ax.set_title("Plot 9: Bits-Per-Character (BPC) Comparison Across Tokenizers & Architectures")
    ax.set_xlabel("Architecture - Tokenizer")
    ax.set_ylabel("Test BPC (bits / original character, lower is better)")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(plots_dir / "09_bpc_comparison.png")
    plt.close(fig)

    # Plot 10: Top-1 accuracy comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=df_base, x="label", y="top1_acc", hue="tokenizer", dodge=False, ax=ax)
    ax.set_title("Plot 10: Top-1 Next-Token Prediction Accuracy")
    ax.set_xlabel("Architecture - Tokenizer")
    ax.set_ylabel("Test Top-1 Accuracy (%)")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(plots_dir / "10_top1_accuracy.png")
    plt.close(fig)

    # Plot 11: Top-5 accuracy comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=df_base, x="label", y="top5_acc", hue="tokenizer", dodge=False, ax=ax)
    ax.set_title("Plot 11: Top-5 Next-Token Prediction Accuracy")
    ax.set_xlabel("Architecture - Tokenizer")
    ax.set_ylabel("Test Top-5 Accuracy (%)")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(plots_dir / "11_top5_accuracy.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all 11 publication-quality plots and summary CSV tables.")
    parser.add_argument(
        "--summary-dirs",
        nargs="+",
        default=["outputs/summaries"],
        help="One or more directories containing experiment summary JSON files (can include teammates' summaries).",
    )
    parser.add_argument("--logs-root", type=str, default="outputs/logs")
    parser.add_argument("--plots-dir", type=str, default="outputs/plots")
    parser.add_argument("--metrics-dir", type=str, default="outputs/metrics")
    args = parser.parse_args()

    summaries = load_all_summaries(args.summary_dirs)
    if not summaries:
        print("No summary JSON files found yet. Run training experiments first.")
        return

    df = export_summary_tables(summaries, Path(args.metrics_dir))
    print("\nExported Summary Table:")
    print(df.to_string(index=False))

    generate_all_11_plots(
        summaries=summaries,
        logs_root=Path(args.logs_root),
        plots_dir=Path(args.plots_dir),
    )
    print(f"\nGenerated plots in {args.plots_dir} and CSV tables in {args.metrics_dir}")


if __name__ == "__main__":
    main()

