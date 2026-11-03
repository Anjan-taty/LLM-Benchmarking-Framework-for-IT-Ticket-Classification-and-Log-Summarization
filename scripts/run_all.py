import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.train import run_training_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all three official 1M GPT tokenizer baselines sequentially.")
    parser.add_argument("--out-root", type=str, default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--include-scaling", action="store_true")
    args = parser.parse_args()

    configs = [
        "config/character.yaml",
        "config/word.yaml",
        "config/bpe.yaml",
    ]
    if args.include_scaling:
        configs.extend(
            [
                "config/scaling/gpt_2m_bpe.yaml",
                "config/scaling/gpt_5m_bpe.yaml",
            ]
        )

    for cfg_path in configs:
        overrides = {"training": {}, "paths": {}}
        if args.amp:
            overrides["training"]["amp"] = True
        if args.out_root is not None:
            overrides["paths"]["out_root"] = args.out_root
        overrides = {k: v for k, v in overrides.items() if v}
        run_training_from_config(cfg_path, overrides=overrides, resume=True)


if __name__ == "__main__":
    main()

