import math
from typing import Tuple

import torch


def compute_perplexity(cross_entropy_nats: float) -> float:
    """Compute token-level perplexity = exp(cross_entropy_nats) with overflow protection."""
    if cross_entropy_nats > 50.0:
        return float("inf")
    return float(math.exp(cross_entropy_nats))


@torch.no_grad()
def compute_topk_correct(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ks: Tuple[int, int] = (1, 5),
) -> Tuple[int, int, int]:
    """
    Compute exact number of Top-1 and Top-5 correct next-token predictions
    over all non-padding target positions (`labels != -100`).
    """
    valid_mask = labels != -100
    num_valid = int(valid_mask.sum().item())
    if num_valid == 0:
        return 0, 0, 0

    flat_logits = logits.view(-1, logits.size(-1))[valid_mask.view(-1)]
    flat_labels = labels.view(-1)[valid_mask.view(-1)]

    max_k = min(max(ks), flat_logits.size(-1))
    _, topk_indices = flat_logits.topk(max_k, dim=-1, largest=True, sorted=True)
    correct = topk_indices.eq(flat_labels.unsqueeze(-1))

    top1_correct = int(correct[:, :1].any(dim=-1).sum().item())
    top5_k = min(ks[1], max_k)
    top5_correct = int(correct[:, :top5_k].any(dim=-1).sum().item())
    return top1_correct, top5_correct, num_valid

