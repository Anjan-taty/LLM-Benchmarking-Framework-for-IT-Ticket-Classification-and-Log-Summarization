import os
import random
from typing import Any, Dict

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Seed Python, NumPy, PyTorch CPU and CUDA generators for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_rng_state() -> Dict[str, Any]:
    """Capture all random number generator states for exact checkpoint resumption."""
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: Dict[str, Any]) -> None:
    """Restore random number generator states from a loaded checkpoint."""
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        cpu_state = state["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            torch.set_rng_state(cpu_state.cpu())
    if "torch_cuda" in state and torch.cuda.is_available():
        try:
            cuda_states = [s.cpu() if isinstance(s, torch.Tensor) else s for s in state["torch_cuda"]]
            torch.cuda.set_rng_state_all(cuda_states)
        except Exception:
            pass

