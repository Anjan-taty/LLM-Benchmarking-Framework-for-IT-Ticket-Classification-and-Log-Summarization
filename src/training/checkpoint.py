from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from src.utils.seed import get_rng_state, set_rng_state


def save_checkpoint(
    ckpt_dir: str,
    filename: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    step: int,
    tokens_seen: int,
    chars_seen: int,
    stories_seen: int,
    best_val_loss: float,
    train_seconds: float,
    eval_seconds: float,
    ckpt_seconds: float,
    sessions: int,
    config: Dict[str, Any],
    extra_state: Optional[Dict[str, Any]] = None,
) -> Path:
    """Atomically save a full training checkpoint sufficient to resume interrupted runs."""
    out_dir = Path(ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_path = out_dir / filename
    tmp_path = out_dir / f"{filename}.tmp"

    payload: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "model_config": model.config.to_dict() if hasattr(model, "config") else {},
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else {},
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "chars_seen": int(chars_seen),
        "stories_seen": int(stories_seen),
        "best_val_loss": float(best_val_loss),
        "train_seconds": float(train_seconds),
        "eval_seconds": float(eval_seconds),
        "ckpt_seconds": float(ckpt_seconds),
        "sessions": int(sessions),
        "config": config,
        "rng_state": get_rng_state(),
        "extra_state": extra_state or {},
    }

    torch.save(payload, tmp_path)
    tmp_path.replace(target_path)
    return target_path


def load_checkpoint(
    ckpt_path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: Optional[torch.device] = None,
    restore_rng: bool = True,
) -> Dict[str, Any]:
    """Load checkpoint into model (and optionally optimizer, scheduler, and RNG states)."""
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    map_loc = device if device is not None else "cpu"
    ckpt = torch.load(path, map_location=map_loc, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if restore_rng and "rng_state" in ckpt:
        set_rng_state(ckpt["rng_state"])

    return ckpt

