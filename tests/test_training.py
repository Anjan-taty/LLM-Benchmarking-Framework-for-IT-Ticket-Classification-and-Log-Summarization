from pathlib import Path
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.model.gpt import GPTConfig, GPTModel
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.optimizer import build_optimizer
from src.training.scheduler import TokenCosineScheduler


def test_synthetic_training_step_and_checkpoint_resume(tmp_path: Path) -> None:
    torch.manual_seed(42)
    cfg = GPTConfig(vocab_size=64, block_size=16, n_layers=2, d_model=32, n_heads=4, d_ff=64, dropout=0.0)
    model = GPTModel(cfg)
    optimizer = build_optimizer(model, lr=3e-3, weight_decay=0.01)
    scheduler = TokenCosineScheduler(optimizer, base_lr=3e-3, token_budget=1000)

    x = torch.randint(0, cfg.vocab_size, (8, 16), dtype=torch.long)
    y = torch.roll(x, shifts=-1, dims=1)

    _, initial_loss = model(x, y)
    assert torch.isfinite(initial_loss)

    for step in range(1, 15):
        scheduler.step(step * 128)
        optimizer.zero_grad()
        _, loss = model(x, y)
        loss.backward()
        optimizer.step()

    _, final_loss = model(x, y)
    assert final_loss.item() < initial_loss.item(), "Synthetic batch loss did not decrease after optimization steps!"

    ckpt_file = save_checkpoint(
        ckpt_dir=str(tmp_path),
        filename="test_ckpt.pt",
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        step=14,
        tokens_seen=1792,
        chars_seen=5000,
        stories_seen=8,
        best_val_loss=final_loss.item(),
        train_seconds=1.2,
        eval_seconds=0.1,
        ckpt_seconds=0.05,
        sessions=1,
        config={"run_id": "unit_test"},
    )
    assert ckpt_file.exists()

    model_reloaded = GPTModel(cfg)
    opt_reloaded = build_optimizer(model_reloaded, lr=3e-3, weight_decay=0.01)
    sched_reloaded = TokenCosineScheduler(opt_reloaded, base_lr=3e-3, token_budget=1000)

    loaded = load_checkpoint(
        str(ckpt_file),
        model=model_reloaded,
        optimizer=opt_reloaded,
        scheduler=sched_reloaded,
    )
    assert loaded["step"] == 14
    assert loaded["tokens_seen"] == 1792
    with torch.no_grad():
        logits_orig, _ = model(x)
        logits_reload, _ = model_reloaded(x)
    assert torch.allclose(logits_orig, logits_reload, atol=1e-6)

