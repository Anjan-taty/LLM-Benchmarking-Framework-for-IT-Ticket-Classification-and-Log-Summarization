from typing import Any, Dict

import torch
import torch.nn as nn

from src.data.dataset import create_dataloader
from src.evaluation.validate import evaluate_split


@torch.no_grad()
def run_final_test_evaluation(
    model: nn.Module,
    test_prefix: str,
    batch_size: int,
    device: torch.device,
    seed: int = 42,
    num_workers: int = 0,
    use_amp: bool = False,
) -> Dict[str, Any]:
    """Run final held-out evaluation on the complete test split."""
    test_loader = create_dataloader(
        split_prefix=test_prefix,
        batch_size=batch_size,
        shuffle=False,
        seed=seed,
        num_workers=num_workers,
    )
    return evaluate_split(
        model=model,
        dataloader=test_loader,
        device=device,
        split_name="test",
        use_amp=use_amp,
    )

