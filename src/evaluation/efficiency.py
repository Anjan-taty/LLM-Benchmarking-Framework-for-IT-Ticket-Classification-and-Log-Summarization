import time
from typing import Any, Dict, List

import torch
import torch.nn as nn

from src.generation.generate import generate_tokens
from src.tokenizers.base_tokenizer import BaseTokenizer


@torch.no_grad()
def benchmark_generation_speed(
    model: nn.Module,
    tokenizer: BaseTokenizer,
    device: torch.device,
    lengths: List[int] = [32, 64, 128, 256, 512],
    prompt: str = "Once upon a time, there was a little",
    num_repeats: int = 3,
) -> Dict[str, Dict[str, float]]:
    """
    Measure autoregressive generation latency (ms) and speed (tokens/sec) across
    increasing sequence lengths (including sliding-window generation beyond block_size=128).
    """
    model.eval()
    prompt_ids = tokenizer.encode(prompt, add_bos=False, add_eos=False)
    if not prompt_ids:
        prompt_ids = [tokenizer.bos_id]
    input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    # Warmup pass
    _ = generate_tokens(model, input_tensor, max_new_tokens=8, temperature=0.0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    results: Dict[str, Dict[str, float]] = {}
    for gen_len in lengths:
        elapsed_times: List[float] = []
        for _ in range(num_repeats):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = generate_tokens(
                model=model,
                idx=input_tensor,
                max_new_tokens=int(gen_len),
                temperature=0.0,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed_times.append(time.perf_counter() - t0)

        mean_sec = sum(elapsed_times) / len(elapsed_times)
        latency_ms = round(mean_sec * 1000.0, 3)
        tok_per_sec = round(float(gen_len) / max(1e-8, mean_sec), 1)
        results[str(gen_len)] = {
            "latency_ms": latency_ms,
            "tokens_per_sec": tok_per_sec,
        }

    return results

