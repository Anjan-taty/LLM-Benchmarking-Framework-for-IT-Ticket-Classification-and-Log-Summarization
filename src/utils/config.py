import copy
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def _deep_update(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override dictionary into base dictionary."""
    result = copy.deepcopy(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_update(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def load_config(
    config_path: str,
    base_config_path: Optional[str] = "config/base.yaml",
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load base YAML config, merge experiment YAML config, and apply CLI overrides."""
    cfg: Dict[str, Any] = {}
    if base_config_path and Path(base_config_path).exists():
        with open(base_config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    cfg_file = Path(config_path)
    if not cfg_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(cfg_file, "r", encoding="utf-8") as f:
        exp_cfg = yaml.safe_load(f) or {}

    cfg = _deep_update(cfg, exp_cfg)
    if overrides:
        cfg = _deep_update(cfg, overrides)
    return cfg


def save_config(config: Dict[str, Any], save_path: str) -> None:
    """Persist resolved configuration dictionary to disk as YAML."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

