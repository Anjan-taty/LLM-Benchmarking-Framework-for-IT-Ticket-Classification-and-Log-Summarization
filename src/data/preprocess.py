import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.data.split_dataset import iter_split_stories
from src.tokenizers.base_tokenizer import BaseTokenizer


def chunk_story_tokens(
    token_ids: List[int],
    block_size: int,
    pad_id: int,
) -> List[Tuple[List[int], List[int], int]]:
    """
    Split a single story's token sequence `[T_0, T_1, ..., T_{N-1}]` into one or more
    shifted `(input_ids, target_ids, valid_target_count)` chunks of length `block_size` (128).

    - Never discards the remainder of long stories (> 128 tokens).
    - Never concatenates unrelated stories across story boundaries.
    - Pads the final chunk of a story with `pad_id` in `input_ids` and `-100` in `target_ids`
      so padded positions do not contribute to cross-entropy loss or `tokens_seen`.
    """
    if len(token_ids) < 2:
        return []

    chunks: List[Tuple[List[int], List[int], int]] = []
    # Number of next-token transitions is len(token_ids) - 1
    total_transitions = len(token_ids) - 1
    for start in range(0, total_transitions, block_size):
        end = min(start + block_size, total_transitions)
        x = token_ids[start:end]
        y = token_ids[start + 1 : end + 1]
        valid_len = len(y)

        if valid_len < block_size:
            pad_len = block_size - valid_len
            x = x + [pad_id] * pad_len
            y = y + [-100] * pad_len

        chunks.append((x, y, valid_len))
    return chunks


def preprocess_and_cache(
    tokenizer: BaseTokenizer,
    splits_dir: str = "data/splits",
    cache_dir: str = "data/cache",
    block_size: int = 128,
    max_stories_per_split: Optional[Dict[str, int]] = None,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    """
    Tokenize train/validation/test splits using `tokenizer`, chunk stories into
    128-token shifted sequences, and store memory-mapped NumPy arrays on disk.
    """
    tok_cache_dir = Path(cache_dir) / f"{tokenizer.name}_v{tokenizer.vocab_size}_b{block_size}"
    tok_cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = tok_cache_dir / "cache_meta.json"

    if meta_path.exists() and not force_rebuild:
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)

    cache_meta: Dict[str, Any] = {
        "tokenizer_name": tokenizer.name,
        "vocab_size": tokenizer.vocab_size,
        "pad_id": tokenizer.pad_id,
        "block_size": block_size,
        "splits": {},
    }

    for split_name in ("train", "validation", "test"):
        limit = (max_stories_per_split or {}).get(split_name)
        inputs_list: List[List[int]] = []
        targets_list: List[List[int]] = []
        valid_counts: List[int] = []
        story_ids: List[int] = []
        story_char_counts: List[int] = []

        num_stories = 0
        total_chars = 0
        total_targets = 0

        for sid, text in iter_split_stories(splits_dir, split_name, max_stories=limit):
            # Append EOS token at the end of every story to mark story boundary
            tok_ids = tokenizer.encode(text, add_bos=False, add_eos=True)
            if len(tok_ids) < 2:
                continue

            story_chunks = chunk_story_tokens(tok_ids, block_size=block_size, pad_id=tokenizer.pad_id)
            if not story_chunks:
                continue

            num_stories += 1
            char_len = len(text)
            total_chars += char_len
            story_total_valid = sum(c[2] for c in story_chunks)

            for idx_in_story, (x, y, valid_len) in enumerate(story_chunks):
                inputs_list.append(x)
                targets_list.append(y)
                valid_counts.append(valid_len)
                story_ids.append(sid)
                # Proportional character attribution per chunk so sum(chunk_chars) == len(story)
                if idx_in_story == len(story_chunks) - 1:
                    attributed_chars = char_len - sum(
                         int(round(char_len * (c[2] / story_total_valid)))
                         for c in story_chunks[:-1]
                    )
                else:
                    attributed_chars = int(round(char_len * (valid_len / story_total_valid)))
                story_char_counts.append(max(0, attributed_chars))
                total_targets += valid_len

        num_chunks = len(inputs_list)
        x_arr = np.asarray(inputs_list, dtype=np.int32)
        y_arr = np.asarray(targets_list, dtype=np.int32)
        v_arr = np.asarray(valid_counts, dtype=np.int16)
        s_arr = np.asarray(story_ids, dtype=np.int32)
        c_arr = np.asarray(story_char_counts, dtype=np.int32)

        split_prefix = tok_cache_dir / split_name
        np.save(f"{split_prefix}_inputs.npy", x_arr)
        np.save(f"{split_prefix}_targets.npy", y_arr)
        np.save(f"{split_prefix}_valid.npy", v_arr)
        np.save(f"{split_prefix}_story_ids.npy", s_arr)
        np.save(f"{split_prefix}_chars.npy", c_arr)

        cache_meta["splits"][split_name] = {
            "prefix": str(split_prefix),
            "num_stories": num_stories,
            "num_chunks": num_chunks,
            "num_targets": total_targets,
            "total_chars": total_chars,
        }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(cache_meta, f, indent=2)

    return cache_meta

