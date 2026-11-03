from pathlib import Path
from typing import Any, Dict, Optional

import torch

from src.data.dataset import create_dataloader
from src.data.preprocess import preprocess_and_cache
from src.data.split_dataset import create_or_load_splits, iter_split_stories
from src.evaluation.efficiency import benchmark_generation_speed
from src.evaluation.test import run_final_test_evaluation
from src.evaluation.validate import evaluate_split
from src.model.gpt import build_model
from src.model.parameter_count import (
    auto_tune_dff_for_budget,
    count_model_parameters,
    format_parameter_report,
)
from src.tokenizers.tokenizer_factory import get_tokenizer
from src.training.checkpoint import load_checkpoint
from src.training.optimizer import build_optimizer
from src.training.scheduler import TokenCosineScheduler
from src.training.trainer import GPTTrainer
from src.utils.config import load_config, save_config
from src.utils.device import auto_batch_config, print_device_banner, select_device
from src.utils.logging import ExperimentLogger
from src.utils.seed import set_seed


def run_training_from_config(
    config_path: str,
    base_config_path: str = "config/base.yaml",
    overrides: Optional[Dict[str, Any]] = None,
    resume: bool = True,
    max_stories_per_split: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    cfg = load_config(config_path, base_config_path=base_config_path, overrides=overrides)
    seed = int(cfg.get("seed", 42))
    set_seed(seed, deterministic=bool(cfg.get("deterministic", True)))

    device = select_device("auto")
    env_info = print_device_banner(device)

    run_id = str(cfg["run_id"])
    paths = cfg["paths"]
    logger = ExperimentLogger(run_id=run_id, out_root=paths["out_root"])

    # 1. Dataset splits
    logger.info("Verifying dataset splits...")
    create_or_load_splits(
        raw_dir=paths["raw_dir"],
        splits_dir=paths["splits_dir"],
        seed=seed,
        val_story_count_ref=int(cfg["dataset"]["val_story_count_ref"]),
        test_story_count_ref=int(cfg["dataset"]["test_story_count_ref"]),
        hf_dataset_name=str(cfg["dataset"]["hf_dataset_name"]),
    )

    if max_stories_per_split is None:
        default_train_cap = cfg["dataset"].get("max_train_cache_stories")
        if default_train_cap:
            max_stories_per_split = {"train": int(default_train_cap)}

    # 2. Tokenizer loading & strict vocabulary verification
    tok_type = str(cfg["tokenizer"]["type"]).lower()
    expected_vocab = int(cfg["tokenizer"].get("vocab_size", 100 if tok_type == "character" else 8000))
    tok_dir = Path(paths["tokenizers_dir"]) / tok_type
    tokenizer = get_tokenizer(tok_type, vocab_size=expected_vocab)

    needs_retrain = False
    try:
        tokenizer.load(str(tok_dir))
        if tokenizer.vocab_size != expected_vocab:
            logger.info(
                f"Existing '{tok_type}' tokenizer has vocab_size={tokenizer.vocab_size} "
                f"(expected {expected_vocab} — likely from a small smoke test). Rebuilding on full training split..."
            )
            needs_retrain = True
        else:
            logger.info(f"Loaded verified '{tok_type}' tokenizer (vocab_size={tokenizer.vocab_size}) from {tok_dir}")
    except FileNotFoundError:
        needs_retrain = True

    if needs_retrain:
        tokenizer = get_tokenizer(tok_type, vocab_size=expected_vocab)
        tok_train_limit = cfg["dataset"].get("tokenizer_train_stories", None)
        scope_str = "complete" if tok_train_limit is None else f"{int(tok_train_limit):,}-story"
        logger.info(f"Training '{tok_type}' tokenizer on {scope_str} training split (target vocab_size={expected_vocab})...")
        train_texts = (
            text for _, text in iter_split_stories(paths["splits_dir"], "train", max_stories=tok_train_limit)
        )
        tokenizer.train(train_texts)
        tokenizer.save(str(tok_dir))
        logger.info(f"Saved '{tok_type}' tokenizer (vocab_size={tokenizer.vocab_size}) to {tok_dir}")

    cfg["tokenizer"]["vocab_size"] = tokenizer.vocab_size

    # 3. Tokenize & chunk splits into 128-token windows
    block_size = int(cfg["training"]["block_size"])
    cache_meta = preprocess_and_cache(
        tokenizer=tokenizer,
        splits_dir=paths["splits_dir"],
        cache_dir=paths["cache_dir"],
        block_size=block_size,
        max_stories_per_split=max_stories_per_split,
        force_rebuild=needs_retrain,
    )

    # 4. Build GPT model and verify exact parameter budget
    model_cfg = cfg["model"]
    target_budget = int(model_cfg.get("target_parameters", 1000000))
    if tok_type in ("char", "character") and tokenizer.vocab_size != 100:
        model_cfg["d_ff"] = auto_tune_dff_for_budget(
            vocab_size=tokenizer.vocab_size,
            block_size=block_size,
            n_layers=int(model_cfg["n_layers"]),
            d_model=int(model_cfg["d_model"]),
            target_parameters=target_budget,
            bias=bool(model_cfg.get("bias", True)),
            tied_embeddings=bool(model_cfg.get("tied_embeddings", True)),
        )

    model = build_model(model_cfg, vocab_size=tokenizer.vocab_size, pad_id=tokenizer.pad_id)
    param_breakdown = count_model_parameters(model)
    logger.info("\n" + format_parameter_report(param_breakdown, target_budget=target_budget))

    # 5. Configure physical batch size and gradient accumulation for 4GB VRAM safety
    eff_bs = int(cfg["training"]["effective_batch_size"])
    req_phys_bs = int(cfg["training"].get("physical_batch_size", eff_bs))
    phys_bs, accum_steps = auto_batch_config(
        effective_batch_size=eff_bs,
        requested_physical_batch_size=req_phys_bs,
        device=device,
        vocab_size=tokenizer.vocab_size,
        trainable_params=param_breakdown["trainable_parameters"],
    )
    cfg["training"]["physical_batch_size"] = phys_bs
    cfg["training"]["grad_accum_steps"] = accum_steps
    logger.info(
        f"Batch config: effective_batch_size={eff_bs} "
        f"(physical_batch_size={phys_bs}, grad_accum_steps={accum_steps}, amp={cfg['training'].get('amp', True)})"
    )

    save_config(cfg, str(Path(paths["out_root"]) / "logs" / run_id / "resolved_config.yaml"))

    # 6. Create DataLoaders
    num_workers = int(cfg["training"].get("num_workers", 0))
    train_prefix = cache_meta["splits"]["train"]["prefix"]
    val_prefix = cache_meta["splits"]["validation"]["prefix"]
    test_prefix = cache_meta["splits"]["test"]["prefix"]

    train_loader = create_dataloader(
        split_prefix=train_prefix,
        batch_size=phys_bs,
        shuffle=True,
        seed=seed,
        num_workers=num_workers,
    )
    val_subset_loader = create_dataloader(
        split_prefix=val_prefix,
        batch_size=phys_bs,
        shuffle=False,
        seed=seed,
        num_workers=num_workers,
        max_stories=int(cfg["training"].get("eval_stories_subset", 2000)),
    )

    optimizer = build_optimizer(
        model=model,
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
        betas=tuple(cfg["training"].get("betas", [0.9, 0.95])),
    )
    scheduler = TokenCosineScheduler(
        optimizer=optimizer,
        base_lr=float(cfg["training"]["lr"]),
        token_budget=int(cfg["training"]["token_budget"]),
        warmup_frac=float(cfg["training"]["warmup_frac"]),
        min_lr_frac=float(cfg["training"]["min_lr_frac"]),
    )

    trainer = GPTTrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        val_subset_loader=val_subset_loader,
        device=device,
        config=cfg,
        logger=logger,
    )
    train_stats = trainer.train(resume=resume)

    # 7. Final Evaluation on Full Validation and Held-Out Test Splits using best.pt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    best_ckpt_path = Path(paths["out_root"]) / "checkpoints" / run_id / "best.pt"
    load_checkpoint(str(best_ckpt_path), model=model, device=device, restore_rng=False)

    eval_bs = min(64, phys_bs * 2)
    val_full_loader = create_dataloader(
        split_prefix=val_prefix,
        batch_size=eval_bs,
        shuffle=False,
        seed=seed,
        num_workers=num_workers,
    )
    logger.info("Running full validation evaluation on best checkpoint...")
    val_full_metrics = evaluate_split(
        model=model,
        dataloader=val_full_loader,
        device=device,
        split_name="validation",
        use_amp=bool(cfg["training"].get("amp", True)),
    )

    test_metrics = {}
    if bool(cfg["training"].get("final_eval", True)):
        logger.info("Running held-out test set evaluation on best checkpoint...")
        test_metrics = run_final_test_evaluation(
            model=model,
            test_prefix=test_prefix,
            batch_size=eval_bs,
            device=device,
            seed=seed,
            num_workers=num_workers,
            use_amp=bool(cfg["training"].get("amp", True)),
        )

    # 8. Benchmark autoregressive generation speeds across 32, 64, 128, 256, 512 tokens
    logger.info("Benchmarking autoregressive generation speed (32, 64, 128, 256, 512 tokens)...")
    gen_bench = benchmark_generation_speed(
        model=model,
        tokenizer=tokenizer,
        device=device,
        lengths=cfg["generation"]["benchmark_lengths"],
        prompt=cfg["generation"]["default_prompts"][0],
    )

    summary: Dict[str, Any] = {
        "run_id": run_id,
        "status": "complete",
        "architecture": "gpt",
        "tokenizer": tok_type,
        "seed": seed,
        "trainable_parameters": param_breakdown["trainable_parameters"],
        "parameter_breakdown": param_breakdown,
        "model_config": model.config.to_dict(),
        "config": {
            "run_id": run_id,
            "architecture": "gpt",
            "tokenizer": tok_type,
            "vocab_size": tokenizer.vocab_size,
            "cache_root": paths["cache_dir"],
            "out_root": paths["out_root"],
            "token_budget": int(cfg["training"]["token_budget"]),
            "batch_size": eff_bs,
            "physical_batch_size": phys_bs,
            "grad_accum_steps": accum_steps,
            "block": block_size,
            "lr": float(cfg["training"]["lr"]),
            "min_lr_frac": float(cfg["training"]["min_lr_frac"]),
            "warmup_frac": float(cfg["training"]["warmup_frac"]),
            "weight_decay": float(cfg["training"]["weight_decay"]),
            "grad_clip": float(cfg["training"]["grad_clip"]),
            "eval_every_tokens": int(cfg["training"]["eval_every_tokens"]),
            "eval_stories": int(cfg["training"]["eval_stories_subset"]),
            "seed": seed,
            "amp": bool(cfg["training"].get("amp", True)),
            "final_eval": bool(cfg["training"].get("final_eval", True)),
        },
        "tokens_seen": train_stats["tokens_seen"],
        "chars_seen": train_stats["chars_seen"],
        "stories_seen": train_stats["stories_seen"],
        "steps": train_stats["steps"],
        "train_seconds": train_stats["train_seconds"],
        "train_tokens_per_sec": train_stats["train_tokens_per_sec"],
        "eval_seconds": train_stats["eval_seconds"],
        "ckpt_seconds": train_stats["ckpt_seconds"],
        "best_val_subset_loss": train_stats["best_val_subset_loss"],
        "sessions": train_stats["sessions"],
        "peak_gpu_mem_mb": train_stats["peak_gpu_mem_mb"],
        "peak_host_ram_mb": train_stats["peak_host_ram_mb"],
        "environment": {
            "torch": env_info["torch"],
            "python": env_info["python"],
            "cuda": env_info["cuda_version"],
            "device": env_info["device"],
        },
        "validation": val_full_metrics,
        "test": test_metrics,
        "generation_benchmark": gen_bench,
    }

    summary_path = logger.save_summary(summary)
    logger.info(f"Experiment complete! Summary saved to {summary_path}")
    return summary
