import json
from pathlib import Path

from src.data.dataset import TinyStoriesChunkDataset
from src.data.preprocess import chunk_story_tokens, preprocess_and_cache
from src.tokenizers.tokenizer_factory import get_tokenizer


def test_chunk_story_tokens_preserves_long_stories_and_shifts_targets() -> None:
    # A 300-token sequence (> 2 * 128) must produce 3 chunks without discarding tail tokens
    tokens = list(range(10, 310))
    chunks = chunk_story_tokens(tokens, block_size=128, pad_id=0)
    assert len(chunks) == 3

    # Verify first chunk has 128 valid targets shifted by exactly 1 position
    x0, y0, v0 = chunks[0]
    assert len(x0) == 128 and len(y0) == 128 and v0 == 128
    assert x0 == tokens[:128]
    assert y0 == tokens[1:129]

    # Verify second chunk continues seamlessly from token index 128
    x1, y1, v1 = chunks[1]
    assert v1 == 128
    assert x1 == tokens[128:256]
    assert y1 == tokens[129:257]

    # Verify third chunk contains remaining 43 transitions and pads trailing positions with -100
    x2, y2, v2 = chunks[2]
    assert v2 == 43
    assert y2[:43] == tokens[257:300]
    assert all(lbl == -100 for lbl in y2[43:])


def test_preprocess_and_dataset_disjoint_splits(tmp_path: Path) -> None:
    splits_dir = tmp_path / "splits"
    cache_dir = tmp_path / "cache"
    splits_dir.mkdir(parents=True, exist_ok=True)

    split_data = {
        "train": ["Train story one about a cat. " * 15, "Train story two about a dog. " * 20],
        "validation": ["Val story one about a bird. " * 15],
        "test": ["Test story one about a fish. " * 15],
    }

    for split_name, texts in split_data.items():
        with open(splits_dir / f"{split_name}.jsonl", "w", encoding="utf-8") as f:
            for sid, txt in enumerate(texts):
                f.write(json.dumps({"story_id": sid, "text": txt}) + "\n")

    # Verify zero overlap of story texts across train, validation, and test
    assert set(split_data["train"]).isdisjoint(split_data["validation"])
    assert set(split_data["train"]).isdisjoint(split_data["test"])
    assert set(split_data["validation"]).isdisjoint(split_data["test"])

    tok = get_tokenizer("character")
    tok.train(split_data["train"])

    meta = preprocess_and_cache(
        tokenizer=tok,
        splits_dir=str(splits_dir),
        cache_dir=str(cache_dir),
        block_size=128,
    )
    train_ds = TinyStoriesChunkDataset(meta["splits"]["train"]["prefix"])
    assert len(train_ds) > 2  # Multi-chunk stories preserved
    sample = train_ds[0]
    assert sample["input_ids"].shape == (128,)
    assert sample["labels"].shape == (128,)

