from pathlib import Path
from typing import Any, Dict

from datasets import DatasetDict, load_dataset


def load_or_download_tinystories(
    raw_dir: str = "data/raw",
    hf_dataset_name: str = "roneneldan/TinyStories",
) -> DatasetDict:
    """
    Download and cache `roneneldan/TinyStories` inside `raw_dir` so repeated runs
    never re-download the dataset.
    """
    cache_path = Path(raw_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(hf_dataset_name, cache_dir=str(cache_path))
    return ds

