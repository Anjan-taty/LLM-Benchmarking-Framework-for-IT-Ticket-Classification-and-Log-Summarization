import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.train import run_training_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pilot LR search and measure empirical GPU throughput.")
    parser.add_argument("--tokenizer", type=str, choices=["character", "word", "bpe"], default="bpe")
    parser.add_argument("--lrs", nargs="+", type=float, default=[3e-4, 6e-4, 1e-3, 3e-3])
    parser.add_argument("--pilot-tokens", type=int, default=2000000)
    parser.add_argument("--out-root", type=str, default="outputs/runs_pilot")
    args = parser.parse_args()

    config_map = {
        "character": "config/character.yaml",
        "word": "config/word.yaml",
        "bpe": "config/bpe.yaml",
    }
    cfg_path = config_map[args.tokenizer]
    pilot_results = []

    for lr in args.lrs:
        lr_tag = f"{lr:.0e}".replace("-0", "-")
        run_id = f"pilot_gpt_{args.tokenizer}_lr{lr_tag}_s42"
        overrides = {
            "run_id": run_id,
            "paths": {"out_root": args.out_root},
            "training": {
                "lr": lr,
                "token_budget": args.pilot_tokens,
                "eval_every_tokens": max(500000, args.pilot_tokens // 2),
                "final_eval": False,
            },
        }
        summary = run_training_from_config(cfg_path, overrides=overrides, resume=False)
        tok_s = float(summary["train_tokens_per_sec"])
        est_20m_min = (20_000_000.0 / max(1.0, tok_s)) / 60.0
        pilot_results.append(
            {
                "run_id": run_id,
                "lr": lr,
                "val_loss_nats": summary["validation"]["cross_entropy_nats"],
                "val_bpc": summary["validation"]["bpc"],
                "train_tokens_per_sec": tok_s,
                "projected_20m_minutes": round(est_20m_min, 2),
            }
        )

    pilot_results.sort(key=lambda r: r["val_loss_nats"])
    out_file = Path(args.out_root) / f"pilot_summary_{args.tokenizer}.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(pilot_results, f, indent=2)

    print("\nPilot Search Ranking (sorted by Validation Cross-Entropy Loss):")
    for rank, item in enumerate(pilot_results, 1):
        print(
            f"  #{rank}: lr={item['lr']} | val_loss={item['val_loss_nats']:.4f} | "
            f"val_bpc={item['val_bpc']:.4f} | throughput={item['train_tokens_per_sec']:,.1f} tok/s | "
            f"est. 20M run={item['projected_20m_minutes']:.2f} min"
        )


if __name__ == "__main__":
    main()

