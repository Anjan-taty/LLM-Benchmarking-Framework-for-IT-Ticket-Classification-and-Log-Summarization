import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.generation.generate import generate_story
from src.model.gpt import GPTConfig, GPTModel
from src.tokenizers.tokenizer_factory import get_tokenizer
from src.utils.device import select_device
from src.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate stories from a trained GPT checkpoint.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to best.pt or last.pt")
    parser.add_argument("--tokenizer-dir", type=str, default="data/tokenizers")
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="outputs/generations")
    args = parser.parse_args()

    set_seed(args.seed)
    device = select_device("auto")

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    run_cfg = ckpt["config"]
    tok_type = str(run_cfg["tokenizer"]["type"]).lower()
    run_id = str(run_cfg["run_id"])

    tokenizer = get_tokenizer(tok_type)
    tokenizer.load(str(Path(args.tokenizer_dir) / tok_type))

    gpt_cfg = GPTConfig(**ckpt["model_config"])
    model = GPTModel(gpt_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    prompts = (
        [args.prompt]
        if args.prompt
        else run_cfg.get("generation", {}).get(
            "default_prompts",
            [
                "Once upon a time, there was a little",
                "One day, Lily went to the park and saw",
                "Tom wanted to build a big",
            ],
        )
    )

    modes = [
        {"name": "greedy", "temperature": 0.0, "top_k": None, "top_p": None},
        {"name": "sampled", "temperature": args.temperature, "top_k": args.top_k, "top_p": args.top_p},
    ]

    records = []
    for prompt in prompts:
        for mode in modes:
            res = generate_story(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                device=device,
                max_new_tokens=args.max_new_tokens,
                temperature=mode["temperature"],
                top_k=mode["top_k"],
                top_p=mode["top_p"],
            )
            res["mode"] = mode["name"]
            res["run_id"] = run_id
            res["tokenizer"] = tok_type
            records.append(res)
            print("=" * 68)
            print(f"[{run_id} | {mode['name']}] Prompt: {prompt}")
            print("-" * 68)
            print(res["generated_text"])

    out_path = Path(args.out_dir) / f"{run_id}_generations.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"\nSaved generated stories to {out_path}")


if __name__ == "__main__":
    main()

