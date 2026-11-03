from typing import Any, Dict

import torch.nn as nn

from src.model.gpt import GPTModel


def count_model_parameters(model: nn.Module) -> Dict[str, Any]:
    """
    Compute exact programmatic breakdown of total and trainable parameters
    across embeddings, causal self-attention, feed-forward MLP, LayerNorms, and output head.
    Explicitly handles weight tying so shared tensors are never double-counted.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if not isinstance(model, GPTModel):
        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
        }

    cfg = model.config
    tok_emb_params = model.token_embedding.weight.numel()
    pos_emb_params = model.position_embedding.weight.numel()

    attn_params = 0
    mlp_params = 0
    block_ln_params = 0

    for block in model.blocks:
        attn_params += sum(p.numel() for p in block.attn.parameters())
        mlp_params += sum(p.numel() for p in block.mlp.parameters())
        block_ln_params += sum(p.numel() for p in block.ln_1.parameters())
        block_ln_params += sum(p.numel() for p in block.ln_2.parameters())

    final_ln_params = sum(p.numel() for p in model.ln_f.parameters())
    total_ln_params = block_ln_params + final_ln_params

    # If weight tying is enabled, lm_head.weight shares storage with token_embedding.weight
    tied = bool(cfg.tied_embeddings and (model.lm_head.weight.data_ptr() == model.token_embedding.weight.data_ptr()))
    output_head_unique_params = 0 if tied else model.lm_head.weight.numel()
    untied_equivalent_params = trainable_params + (tok_emb_params if tied else 0)

    component_sum = (
        tok_emb_params
        + pos_emb_params
        + attn_params
        + mlp_params
        + total_ln_params
        + output_head_unique_params
    )
    assert component_sum == trainable_params, (
        f"Component sum ({component_sum}) != trainable_params ({trainable_params})"
    )

    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "untied_equivalent_parameters": untied_equivalent_params,
        "tied_embeddings": tied,
        "token_embedding_parameters": tok_emb_params,
        "position_embedding_parameters": pos_emb_params,
        "embedding_parameters_total": tok_emb_params + pos_emb_params,
        "attention_parameters": attn_params,
        "feed_forward_parameters": mlp_params,
        "normalization_parameters": total_ln_params,
        "output_head_unique_parameters": output_head_unique_params,
        "n_layers": cfg.n_layers,
        "d_model": cfg.d_model,
        "n_heads": cfg.n_heads,
        "d_ff": cfg.d_ff,
        "vocab_size": cfg.vocab_size,
        "block_size": cfg.block_size,
    }


def auto_tune_dff_for_budget(
    vocab_size: int,
    block_size: int,
    n_layers: int,
    d_model: int,
    target_parameters: int = 1000000,
    bias: bool = True,
    tied_embeddings: bool = True,
) -> int:
    """
    Solve analytically for the exact `d_ff` that brings total trainable parameters
    closest to `target_parameters` for a given `(vocab_size, n_layers, d_model)`.
    """
    emb_params = vocab_size * d_model * (1 if tied_embeddings else 2) + block_size * d_model
    final_ln_params = (2 * d_model) if bias else d_model
    attn_per_layer = 4 * (d_model ** 2) + (4 * d_model if bias else 0)
    ln_per_layer = (4 * d_model) if bias else (2 * d_model)
    mlp_fixed_per_layer = d_model if bias else 0

    fixed_total = emb_params + final_ln_params + n_layers * (attn_per_layer + ln_per_layer + mlp_fixed_per_layer)
    remaining = max(target_parameters - fixed_total, n_layers * d_model)

    coeff_per_dff = n_layers * (2 * d_model + (1 if bias else 0))
    best_dff = int(round(remaining / coeff_per_dff))
    return max(32, best_dff)


def format_parameter_report(breakdown: Dict[str, Any], target_budget: int = 1000000) -> str:
    """Format a human-readable parameter audit report."""
    trainable = breakdown["trainable_parameters"]
    diff = trainable - target_budget
    pct = (diff / target_budget) * 100.0 if target_budget > 0 else 0.0
    lines = [
        "-" * 68,
        f"GPT-2 Parameter Count Breakdown (vocab_size={breakdown['vocab_size']}, block_size={breakdown['block_size']})",
        f"  Layers (L)={breakdown['n_layers']} | d_model={breakdown['d_model']} | n_heads={breakdown['n_heads']} | d_ff={breakdown['d_ff']}",
        f"  Token Embeddings     : {breakdown['token_embedding_parameters']:>10,d}",
        f"  Position Embeddings  : {breakdown['position_embedding_parameters']:>10,d}",
        f"  Causal Attention     : {breakdown['attention_parameters']:>10,d}",
        f"  Feed-Forward (MLP)   : {breakdown['feed_forward_parameters']:>10,d}",
        f"  LayerNorms           : {breakdown['normalization_parameters']:>10,d}",
        f"  LM Head (unique)     : {breakdown['output_head_unique_parameters']:>10,d} (tied_embeddings={breakdown['tied_embeddings']})",
        f"  Total Trainable      : {trainable:>10,d} (Target: {target_budget:,d} | Deviation: {diff:+d} / {pct:+.3f}%)",
        "-" * 68,
    ]
    return "\n".join(lines)

