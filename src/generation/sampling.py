from typing import Optional

import torch
import torch.nn.functional as F


def select_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
) -> torch.Tensor:
    """
    Select next token ID from unnormalized logits of shape `(batch_size, vocab_size)`.
    - If `temperature <= 0.0`, performs greedy decoding (`argmax`).
    - Otherwise applies temperature scaling, optional top-k filtering, optional nucleus (top-p)
      filtering, and multinomial sampling.
    """
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    scaled_logits = logits / float(temperature)

    if top_k is not None and top_k > 0:
        k = min(int(top_k), scaled_logits.size(-1))
        v, _ = torch.topk(scaled_logits, k, dim=-1)
        min_keep = v[:, [-1]]
        scaled_logits = scaled_logits.masked_fill(scaled_logits < min_keep, float("-inf"))

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        sorted_indices_to_remove = cumulative_probs > float(top_p)
        # Always keep at least the highest-probability token
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False

        indices_to_remove = torch.zeros_like(scaled_logits, dtype=torch.bool).scatter_(
            dim=-1, index=sorted_indices, src=sorted_indices_to_remove
        )
        scaled_logits = scaled_logits.masked_fill(indices_to_remove, float("-inf"))

    probs = F.softmax(scaled_logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)

