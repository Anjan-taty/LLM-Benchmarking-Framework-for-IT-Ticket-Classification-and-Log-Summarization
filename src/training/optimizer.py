from typing import Iterable, Tuple

import torch
import torch.nn as nn


def build_optimizer(
    model: nn.Module,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    betas: Tuple[float, float] = (0.9, 0.95),
) -> torch.optim.AdamW:
    """
    Construct AdamW optimizer following GPT-2 best practices:
    - 2D weight matrices (Linear weights, Embeddings) receive `weight_decay`.
    - 1D tensors (biases, LayerNorm gains/biases) receive `0.0` weight decay.
    """
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(optim_groups, lr=lr, betas=betas)

