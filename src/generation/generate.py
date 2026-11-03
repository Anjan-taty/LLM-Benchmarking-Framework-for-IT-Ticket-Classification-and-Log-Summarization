from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from src.generation.sampling import select_next_token
from src.tokenizers.base_tokenizer import BaseTokenizer


@torch.no_grad()
def generate_tokens(
    model: nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: Optional[int] = 40,
    top_p: Optional[float] = 0.9,
    eos_id: Optional[int] = None,
) -> torch.Tensor:
    """
    Autoregressively generate `max_new_tokens` tokens.
    When the sequence length exceeds `model.config.block_size` (128 tokens),
    the conditioning context is cropped to the most recent 128 tokens (`idx[:, -block_size:]`).
    """
    model.eval()
    block_size = model.config.block_size if hasattr(model, "config") else 128

    for _ in range(max_new_tokens):
        idx_cond = idx if idx.size(1) <= block_size else idx[:, -block_size:]
        logits, _ = model(idx_cond)
        next_token_logits = logits[:, -1, :]

        # Mask out <pad> and <unk> during story generation if vocab size > 4
        if next_token_logits.size(-1) > 4:
            next_token_logits[:, 0] = float("-inf")
            next_token_logits[:, 1] = float("-inf")

        next_id = select_next_token(
            next_token_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        idx = torch.cat((idx, next_id), dim=1)

        if eos_id is not None and int(next_id[0, 0].item()) == int(eos_id):
            break

    return idx


@torch.no_grad()
def generate_story(
    model: nn.Module,
    tokenizer: BaseTokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: Optional[int] = 40,
    top_p: Optional[float] = 0.9,
    stop_on_eos: bool = True,
) -> Dict[str, Any]:
    """Encode prompt, run autoregressive generation on `model`, and decode generated story."""
    prompt_ids = tokenizer.encode(prompt, add_bos=False, add_eos=False)
    if not prompt_ids:
        prompt_ids = [tokenizer.bos_id]

    input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out_tensor = generate_tokens(
        model=model,
        idx=input_tensor,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_id=tokenizer.eos_id if stop_on_eos else None,
    )
    all_ids: List[int] = out_tensor[0].tolist()
    new_ids: List[int] = all_ids[len(prompt_ids) :]
    decoded_text = tokenizer.decode(all_ids, skip_special_tokens=True)

    return {
        "prompt": prompt,
        "generated_text": decoded_text,
        "prompt_tokens": len(prompt_ids),
        "new_tokens": len(new_ids),
        "total_tokens": len(all_ids),
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
    }

