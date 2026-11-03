import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.train import run_training_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate 1M GPT with Word Tokenizer (V=10,000).")
    parser.add_argument("--config", type=str, default="config/word.yaml")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--token-budget", type=int, default=None)
    parser.add_argument("--out-root", type=str, default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    overrides = {"training": {}, "paths": {}}
    if args.lr is not None:
        overrides["training"]["lr"] = args.lr
    if args.token_budget is not None:
        overrides["training"]["token_budget"] = args.token_budget
    if args.amp:
        overrides["training"]["amp"] = True
    if args.out_root is not None:
        overrides["paths"]["out_root"] = args.out_root

    overrides = {k: v for k, v in overrides.items() if v}
    run_training_from_config(args.config, overrides=overrides, resume=not args.no_resume)


if __name__ == "__main__":
    main()

