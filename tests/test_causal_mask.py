import torch

from src.model.gpt import GPTConfig, GPTModel


def test_no_future_token_leakage() -> None:
    """
    Prove mathematically that modifying future tokens at positions > t
    has strictly zero effect on logits at positions <= t.
    """
    cfg = GPTConfig(vocab_size=200, block_size=128, n_layers=2, d_model=64, n_heads=4, d_ff=128, dropout=0.0)
    model = GPTModel(cfg)
    model.eval()

    seq_a = torch.randint(0, cfg.vocab_size, (2, 32), dtype=torch.long)
    seq_b = seq_a.clone()
    # Mutate tokens after index 15
    seq_b[:, 16:] = (seq_b[:, 16:] + 7) % cfg.vocab_size

    with torch.no_grad():
        logits_a, _ = model(seq_a)
        logits_b, _ = model(seq_b)

    # Logits up to position 15 must be identical to machine precision
    max_diff_prefix = (logits_a[:, :16, :] - logits_b[:, :16, :]).abs().max().item()
    assert max_diff_prefix < 1e-6, f"Causal mask violation! Future token changed past logits by {max_diff_prefix}"

