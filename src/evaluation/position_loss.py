from typing import List

import numpy as np
import torch
import torch.nn.functional as F


class PositionLossTracker:
    """Accumulates token-level cross-entropy loss at each context window position 1..block_size."""

    def __init__(self, block_size: int = 128) -> None:
        self.block_size = block_size
        self.loss_sums = np.zeros(block_size, dtype=np.float64)
        self.token_counts = np.zeros(block_size, dtype=np.int64)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, labels: torch.Tensor) -> float:
        """
        Update position-wise accumulators from a batch of `logits` (B, T, V) and `labels` (B, T).
        Returns the sum of negative log-likelihoods (in nats) over all valid targets in the batch.
        """
        bsz, seq_len, vocab_size = logits.shape
        token_losses = F.cross_entropy(
            logits.view(-1, vocab_size),
            labels.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view(bsz, seq_len)

        valid_mask = labels != -100
        pos_sums = (token_losses * valid_mask).sum(dim=0).double().cpu().numpy()
        pos_counts = valid_mask.sum(dim=0).long().cpu().numpy()

        self.loss_sums[:seq_len] += pos_sums
        self.token_counts[:seq_len] += pos_counts

        return float(pos_sums.sum())

    def get_position_losses(self) -> List[float]:
        safe_counts = np.maximum(self.token_counts, 1)
        means = self.loss_sums / safe_counts
        return [round(float(val), 5) for val in means]

