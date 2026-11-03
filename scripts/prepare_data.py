import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.preprocess import preprocess_and_cache
from src.data.split_dataset import create_or_load_splits, iter_split_stories
from src.tokenizers.tokenizer_factory import get_tokenizer
from src.utils.config import load_config
from src.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare TinyStories splits, tokenizers, and 128-token caches.")
    parser.add_argument("--base-config", type=str, default="config/base.yaml")
    parser.add_argument("--tokenizers", nargs="+", default=["character", "word", "bpe"])
    parser.add_argument("--max-train-stories", type=int, default=None)
    parser.add_argument("--max-val-stories", type=int, default=None)
    parser.add_argument("--max-test-stories", type=int, default=None)
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.base_config, base_config_path=None)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    paths = cfg["paths"]
    manifest = create_or_load_splits(
        raw_dir=paths["raw_dir"],
        splits_dir=paths["splits_dir"],
        seed=seed,
        val_story_count_ref=int(cfg["dataset"]["val_story_count_ref"]),
        test_story_count_ref=int(cfg["dataset"]["test_story_count_ref"]),
        hf_dataset_name=str(cfg["dataset"]["hf_dataset_name"]),
    )
    print("Split Manifest:", manifest)

    limits = {}
    if args.max_train_stories is not None:
        limits["train"] = args.max_train_stories
    elif cfg["dataset"].get("max_train_cache_stories"):
        limits["train"] = int(cfg["dataset"]["max_train_cache_stories"])

    if args.max_val_stories is not None:
        limits["validation"] = args.max_val_stories
    if args.max_test_stories is not None:
        limits["test"] = args.max_test_stories

    vocab_targets = {"character": 100, "word": 10000, "bpe": 8000}
    tok_train_stories = (
        args.max_train_stories
        if args.max_train_stories is not None
        else cfg["dataset"].get("tokenizer_train_stories", None)
    )
    block_size = int(cfg["dataset"]["block_size"])

    for tok_name in args.tokenizers:
        target_v = vocab_targets[tok_name]
        tok_dir = Path(paths["tokenizers_dir"]) / tok_name
        tokenizer = get_tokenizer(tok_name, vocab_size=target_v)

        rebuild_tok = args.force_rebuild
        if not rebuild_tok:
            try:
                tokenizer.load(str(tok_dir))
                if tokenizer.vocab_size != target_v and args.max_train_stories is None:
                    print(
                        f"[{tok_name}] Existing vocab_size={tokenizer.vocab_size} != target {target_v}. Rebuilding..."
                    )
                    rebuild_tok = True
                else:
                    print(f"[{tok_name}] Loaded existing tokenizer (vocab_size={tokenizer.vocab_size})")
            except FileNotFoundError:
                rebuild_tok = True

        if rebuild_tok:
            tokenizer = get_tokenizer(tok_name, vocab_size=target_v)
            scope_str = "all" if tok_train_stories is None else f"{tok_train_stories:,}"
            print(f"[{tok_name}] Training tokenizer on {scope_str} training stories...")
            texts = (t for _, t in iter_split_stories(paths["splits_dir"], "train", max_stories=tok_train_stories))
            tokenizer.train(texts)
            tokenizer.save(str(tok_dir))
            print(f"[{tok_name}] Trained & saved tokenizer (vocab_size={tokenizer.vocab_size})")

        meta = preprocess_and_cache(
            tokenizer=tokenizer,
            splits_dir=paths["splits_dir"],
            cache_dir=paths["cache_dir"],
            block_size=block_size,
            max_stories_per_split=limits if limits else None,
            force_rebuild=rebuild_tok,
        )
        print(f"[{tok_name}] Cache Metadata:", meta["splits"])


if __name__ == "__main__":
    main()
