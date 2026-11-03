import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.train import run_training_from_config


SCALING_CONFIGS = {
    "2m": "config/scaling/gpt_2m_bpe.yaml",
    "5m": "config/scaling/gpt_5m_bpe.yaml",
    "10m": "config/scaling/gpt_10m_bpe.yaml",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GPT parameter scaling experiments (2M, 5M, optional 10M).")
    parser.add_argument("--scales", nargs="+", choices=["2m", "5m", "10m"], default=["2m", "5m"])
    parser.add_argument("--out-root", type=str, default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    for scale in args.scales:
        cfg_path = SCALING_CONFIGS[scale]
        overrides = {"training": {}, "paths": {}}
        if args.amp:
            overrides["training"]["amp"] = True
        if args.out_root is not None:
            overrides["paths"]["out_root"] = args.out_root
        overrides = {k: v for k, v in overrides.items() if v}
        run_training_from_config(cfg_path, overrides=overrides, resume=not args.no_resume)


if __name__ == "__main__":
    main()

