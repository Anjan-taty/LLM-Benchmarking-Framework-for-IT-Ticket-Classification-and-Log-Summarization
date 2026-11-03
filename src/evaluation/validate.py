from typing import Any, Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluation.bpc import compute_bpc_from_nll
from src.evaluation.metrics import compute_perplexity, compute_topk_correct
from src.evaluation.position_loss import PositionLossTracker


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    split_name: str = "validation",
    use_amp: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate model on a validation or test DataLoader without updating parameters.
    Computes exact Cross-Entropy (nats), Perplexity, BPC, Top-1/Top-5 accuracy,
    and 128-position average loss.
    """
    model.eval()
    block_size = model.config.block_size if hasattr(model, "config") else 128
    pos_tracker = PositionLossTracker(block_size=block_size)

    total_nll_nats = 0.0
    total_valid_targets = 0
    total_top1_correct = 0
    total_top5_correct = 0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            logits, _ = model(input_ids=input_ids, labels=None)

        batch_nll = pos_tracker.update(logits.float(), labels)
        top1_c, top5_c, valid_n = compute_topk_correct(logits, labels, ks=(1, 5))

        total_nll_nats += batch_nll
        total_valid_targets += valid_n
        total_top1_correct += top1_c
        total_top5_correct += top5_c

    dataset = dataloader.dataset
    total_chars = int(getattr(dataset, "total_chars", total_valid_targets))
    num_stories = int(getattr(dataset, "num_stories", 0))

    mean_ce_nats = total_nll_nats / max(1, total_valid_targets)
    ppl = compute_perplexity(mean_ce_nats)
    bpc = compute_bpc_from_nll(total_nll_nats=total_nll_nats, total_original_chars=total_chars)
    top1_acc = total_top1_correct / max(1, total_valid_targets)
    top5_acc = total_top5_correct / max(1, total_valid_targets)

    return {
        "split": split_name,
        "cross_entropy_nats": round(mean_ce_nats, 6),
        "perplexity": round(ppl, 4),
        "top1_accuracy": round(top1_acc, 6),
        "top5_accuracy": round(top5_acc, 6),
        "num_targets": int(total_valid_targets),
        "num_stories": int(num_stories),
        "loss_by_position": pos_tracker.get_position_losses(),
        "total_chars": int(total_chars),
        "bpc": round(bpc, 6),
    }

