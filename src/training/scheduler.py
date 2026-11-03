import math
from typing import Any, Dict

import torch


class TokenCosineScheduler:
    """
    Learning-rate scheduler driven directly by `tokens_seen` (matching the reference
    protocol: 5% linear warmup followed by cosine decay down to `min_lr_frac * base_lr`).
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        base_lr: float,
        token_budget: int = 20000000,
        warmup_frac: float = 0.05,
        min_lr_frac: float = 0.1,
    ) -> None:
        self.optimizer = optimizer
        self.base_lr = float(base_lr)
        self.token_budget = max(1, int(token_budget))
        self.warmup_tokens = max(1, int(round(self.token_budget * warmup_frac)))
        self.min_lr = self.base_lr * float(min_lr_frac)
        self.current_lr = self.get_lr(0)

    def get_lr(self, tokens_seen: int) -> float:
        if tokens_seen < self.warmup_tokens:
            return self.base_lr * float(tokens_seen + 1) / float(self.warmup_tokens)
        if tokens_seen >= self.token_budget:
            return self.min_lr

        progress = float(tokens_seen - self.warmup_tokens) / float(
            max(1, self.token_budget - self.warmup_tokens)
        )
        progress = min(max(progress, 0.0), 1.0)
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + cosine_factor * (self.base_lr - self.min_lr)

    def step(self, tokens_seen: int) -> float:
        lr = self.get_lr(tokens_seen)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        self.current_lr = lr
        return lr

    def state_dict(self) -> Dict[str, Any]:
        return {
            "base_lr": self.base_lr,
            "token_budget": self.token_budget,
            "warmup_tokens": self.warmup_tokens,
            "min_lr": self.min_lr,
            "current_lr": self.current_lr,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.base_lr = float(state.get("base_lr", self.base_lr))
        self.token_budget = int(state.get("token_budget", self.token_budget))
        self.warmup_tokens = int(state.get("warmup_tokens", self.warmup_tokens))
        self.min_lr = float(state.get("min_lr", self.min_lr))
        self.current_lr = float(state.get("current_lr", self.current_lr))

