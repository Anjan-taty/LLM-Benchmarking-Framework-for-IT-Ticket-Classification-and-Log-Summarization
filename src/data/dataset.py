from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class TinyStoriesChunkDataset(Dataset):
    """Memory-mapped PyTorch Dataset serving 128-token shifted `(input_ids, labels)` chunks."""

    def __init__(self, split_prefix: str, max_stories: Optional[int] = None) -> None:
        self.inputs = np.load(f"{split_prefix}_inputs.npy", mmap_mode="r")
        self.targets = np.load(f"{split_prefix}_targets.npy", mmap_mode="r")
        self.valid_lengths = np.load(f"{split_prefix}_valid.npy", mmap_mode="r")
        self.story_ids = np.load(f"{split_prefix}_story_ids.npy", mmap_mode="r")
        self.char_counts = np.load(f"{split_prefix}_chars.npy", mmap_mode="r")

        if max_stories is not None and len(self.story_ids) > 0:
            unique_sids = np.unique(self.story_ids)
            if len(unique_sids) > max_stories:
                allowed_max_sid = unique_sids[max_stories - 1]
                mask = np.where(self.story_ids <= allowed_max_sid)[0]
                self.indices = mask
            else:
                self.indices = np.arange(len(self.inputs))
        else:
            self.indices = np.arange(len(self.inputs))

    @property
    def num_stories(self) -> int:
        if len(self.indices) == 0:
            return 0
        return int(len(np.unique(self.story_ids[self.indices])))

    @property
    def total_chars(self) -> int:
        if len(self.indices) == 0:
            return 0
        return int(np.sum(self.char_counts[self.indices]))

    @property
    def total_targets(self) -> int:
        if len(self.indices) == 0:
            return 0
        return int(np.sum(self.valid_lengths[self.indices]))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        real_idx = int(self.indices[idx])
        x = torch.from_numpy(np.array(self.inputs[real_idx], dtype=np.int64))
        y = torch.from_numpy(np.array(self.targets[real_idx], dtype=np.int64))
        valid = torch.tensor(int(self.valid_lengths[real_idx]), dtype=torch.long)
        chars = torch.tensor(int(self.char_counts[real_idx]), dtype=torch.long)
        sid = torch.tensor(int(self.story_ids[real_idx]), dtype=torch.long)
        return {
            "input_ids": x,
            "labels": y,
            "valid_tokens": valid,
            "char_count": chars,
            "story_id": sid,
        }


def create_dataloader(
    split_prefix: str,
    batch_size: int,
    shuffle: bool = False,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = True,
    max_stories: Optional[int] = None,
) -> DataLoader:
    """Construct deterministic DataLoader for training, subset validation, or full evaluation."""
    dataset = TinyStoriesChunkDataset(split_prefix=split_prefix, max_stories=max_stories)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        generator=generator if shuffle else None,
        drop_last=False,
    )

