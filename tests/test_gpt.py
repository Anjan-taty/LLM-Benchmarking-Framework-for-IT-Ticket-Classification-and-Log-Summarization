import torch

from src.model.gpt import GPTConfig, GPTModel
from src.model.parameter_count import count_model_parameters


def test_gpt_forward_backward_and_1m_parameter_budgets() -> None:
    # Verify all three official 1M baseline configurations stay within ±1% of 1,000,000 parameters
    configs = [
        ("char", GPTConfig(vocab_size=100, block_size=128, n_layers=5, d_model=128, n_heads=4, d_ff=496)),
        ("word", GPTConfig(vocab_size=10000, block_size=128, n_layers=4, d_model=72, n_heads=4, d_ff=320)),
        ("bpe", GPTConfig(vocab_size=8000, block_size=128, n_layers=4, d_model=80, n_heads=4, d_ff=380)),
    ]

    for name, cfg in configs:
        model = GPTModel(cfg)
        breakdown = count_model_parameters(model)
        trainable = breakdown["trainable_parameters"]
        assert 990_000 <= trainable <= 1_010_000, (
            f"{name} config trainable parameters ({trainable}) outside 1M ± 1% tolerance!"
        )

        # Forward & backward shape check
        x = torch.randint(0, cfg.vocab_size, (4, 128), dtype=torch.long)
        y = torch.randint(0, cfg.vocab_size, (4, 128), dtype=torch.long)
        logits, loss = model(x, y)

        assert logits.shape == (4, 128, cfg.vocab_size)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()

        grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
        assert len(grad_norms) > 0 and all(g >= 0.0 for g in grad_norms)

