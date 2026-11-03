import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.data.download_dataset import load_or_download_tinystories


def _clean_stories(texts: List[str]) -> List[str]:
    return [t for t in texts if isinstance(t, str) and len(t.strip()) > 0]


def create_or_load_splits(
    raw_dir: str = "data/raw",
    splits_dir: str = "data/splits",
    seed: int = 42,
    val_story_count_ref: int = 21990,
    test_story_count_ref: int = 89441,
    hf_dataset_name: str = "roneneldan/TinyStories",
) -> Dict[str, Any]:
    """
    Create or reload the single deterministic train/validation/test split shared
    across all three tokenizers.

    Reproduces the official reference split structure:
      - validation : official HuggingFace validation split (21,990 non-empty stories)
      - test       : deterministic seed-42 selection of 89,441 stories from the HF train pool
                     (or 80/10/10 fallback when running on a small synthetic/debug dataset)
      - train      : remaining stories from the HF train pool
    """
    out_dir = Path(splits_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "split_manifest.json"
    train_file = out_dir / "train.jsonl"
    val_file = out_dir / "validation.jsonl"
    test_file = out_dir / "test.jsonl"

    if manifest_path.exists() and train_file.exists() and val_file.exists() and test_file.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)

    ds = load_or_download_tinystories(raw_dir=raw_dir, hf_dataset_name=hf_dataset_name)
    hf_train = _clean_stories(list(ds["train"]["text"]))
    hf_val = _clean_stories(list(ds["validation"]["text"])) if "validation" in ds else []

    rng = np.random.default_rng(seed)

    if len(hf_val) == val_story_count_ref and len(hf_train) > test_story_count_ref:
        # Exact reproduction of teammates' 21,990 validation / 89,441 test split protocol
        indices = np.arange(len(hf_train))
        rng.shuffle(indices)
        test_idx = indices[:test_story_count_ref]
        train_idx = indices[test_story_count_ref:]

        train_stories = [hf_train[int(i)] for i in train_idx]
        val_stories = hf_val
        test_stories = [hf_train[int(i)] for i in test_idx]
        split_mode = "reference_hf_val_plus_seeded_test"
    else:
        # Deterministic 80/10/10 split fallback for custom/smaller datasets
        all_stories = hf_train + hf_val
        indices = np.arange(len(all_stories))
        rng.shuffle(indices)
        n_total = len(indices)
        n_train = int(0.8 * n_total)
        n_val = int(0.1 * n_total)
        train_stories = [all_stories[int(i)] for i in indices[:n_train]]
        val_stories = [all_stories[int(i)] for i in indices[n_train : n_train + n_val]]
        test_stories = [all_stories[int(i)] for i in indices[n_train + n_val :]]
        split_mode = "deterministic_80_10_10"

    splits_map = {
        "train": (train_file, train_stories),
        "validation": (val_file, val_stories),
        "test": (test_file, test_stories),
    }

    manifest: Dict[str, Any] = {
        "seed": seed,
        "split_mode": split_mode,
        "splits": {},
    }

    for split_name, (file_path, stories) in splits_map.items():
        total_chars = 0
        with open(file_path, "w", encoding="utf-8") as f:
            for sid, text in enumerate(stories):
                total_chars += len(text)
                f.write(json.dumps({"story_id": sid, "text": text}, ensure_ascii=False) + "\n")
        manifest["splits"][split_name] = {
            "path": str(file_path),
            "num_stories": len(stories),
            "total_chars": total_chars,
        }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def iter_split_stories(splits_dir: str, split_name: str, max_stories: int = None):
    """Yield `(story_id, text)` tuples from a saved JSONL split file."""
    file_path = Path(splits_dir) / f"{split_name}.jsonl"
    if not file_path.exists():
        raise FileNotFoundError(f"Split file not found: {file_path}")
    count = 0
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            yield int(obj["story_id"]), str(obj["text"])
            count += 1
            if max_stories is not None and count >= max_stories:
                break

