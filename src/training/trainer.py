import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluation.validate import evaluate_split
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.scheduler import TokenCosineScheduler
from src.utils.device import (
    get_device_info,
    get_peak_memory_stats,
    reset_peak_memory_stats,
)
from src.utils.logging import ExperimentLogger


class GPTTrainer:
    """
    Restartable training engine supporting gradient accumulation, mixed precision,
    periodic subset validation every 2M tokens, and matched-character-exposure milestones.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: TokenCosineScheduler,
        train_loader: DataLoader,
        val_subset_loader: DataLoader,
        device: torch.device,
        config: Dict[str, Any],
        logger: ExperimentLogger,
    ) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.val_subset_loader = val_subset_loader
        self.device = device
        self.config = config
        self.logger = logger

        train_cfg = config["training"]
        self.run_id = str(config["run_id"])
        self.token_budget = int(train_cfg["token_budget"])
        self.grad_clip = float(train_cfg.get("grad_clip", 1.0))
        self.use_amp = bool(train_cfg.get("amp", False)) and (device.type == "cuda")
        self.eval_every_tokens = int(train_cfg.get("eval_every_tokens", 2000000))
        self.log_every_steps = int(train_cfg.get("log_every_steps", 50))
        self.grad_accum_steps = int(train_cfg.get("grad_accum_steps", 1))
        self.char_milestones: List[int] = sorted(
            int(m) for m in train_cfg.get("matched_char_milestones", [5000000, 10000000, 15000000, 20000000])
        )

        out_root = Path(config["paths"]["out_root"])
        self.ckpt_dir = out_root / "checkpoints" / self.run_id
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        # State counters
        self.step = 0
        self.tokens_seen = 0
        self.chars_seen = 0
        self.seen_story_ids: Set[int] = set()
        self.stories_seen_count = 0
        self.best_val_loss = float("inf")
        self.train_seconds = 0.0
        self.eval_seconds = 0.0
        self.ckpt_seconds = 0.0
        self.sessions = 1
        self.next_eval_token_threshold = self.eval_every_tokens
        self.completed_char_milestones: Set[int] = set()

    def maybe_resume(self, resume: bool = True) -> bool:
        """Resume from `last.pt` if present in `ckpt_dir`."""
        last_ckpt = self.ckpt_dir / "last.pt"
        if not resume or not last_ckpt.exists():
            return False

        ckpt = load_checkpoint(
            str(last_ckpt),
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            device=self.device,
            restore_rng=True,
        )
        self.step = int(ckpt["step"])
        self.tokens_seen = int(ckpt["tokens_seen"])
        self.chars_seen = int(ckpt.get("chars_seen", 0))
        self.stories_seen_count = int(ckpt.get("stories_seen", 0))
        self.best_val_loss = float(ckpt["best_val_loss"])
        self.train_seconds = float(ckpt.get("train_seconds", 0.0))
        self.eval_seconds = float(ckpt.get("eval_seconds", 0.0))
        self.ckpt_seconds = float(ckpt.get("ckpt_seconds", 0.0))
        self.sessions = int(ckpt.get("sessions", 1)) + 1

        extra = ckpt.get("extra_state", {})
        self.next_eval_token_threshold = int(
            extra.get(
                "next_eval_token_threshold",
                ((self.tokens_seen // self.eval_every_tokens) + 1) * self.eval_every_tokens,
            )
        )
        self.completed_char_milestones = set(extra.get("completed_char_milestones", []))

        self.logger.info(
            f"Resumed session #{self.sessions} from step={self.step}, "
            f"tokens_seen={self.tokens_seen:,}, best_val_loss={self.best_val_loss:.6f}"
        )
        return True

    def _save_state(self, filename: str) -> None:
        t0 = time.perf_counter()
        save_checkpoint(
            ckpt_dir=str(self.ckpt_dir),
            filename=filename,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            step=self.step,
            tokens_seen=self.tokens_seen,
            chars_seen=self.chars_seen,
            stories_seen=self.stories_seen_count + len(self.seen_story_ids),
            best_val_loss=self.best_val_loss,
            train_seconds=self.train_seconds,
            eval_seconds=self.eval_seconds,
            ckpt_seconds=self.ckpt_seconds,
            sessions=self.sessions,
            config=self.config,
            extra_state={
                "next_eval_token_threshold": self.next_eval_token_threshold,
                "completed_char_milestones": sorted(self.completed_char_milestones),
            },
        )
        self.ckpt_seconds += time.perf_counter() - t0

    def _run_subset_validation(self, trigger_reason: str = "token_interval") -> Dict[str, Any]:
        t0 = time.perf_counter()
        val_metrics = evaluate_split(
            model=self.model,
            dataloader=self.val_subset_loader,
            device=self.device,
            split_name="validation_subset",
            use_amp=self.use_amp,
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_eval = time.perf_counter() - t0
        self.eval_seconds += elapsed_eval

        val_loss = float(val_metrics["cross_entropy_nats"])
        total_stories_seen = self.stories_seen_count + len(self.seen_story_ids)

        row = {
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "chars_seen": self.chars_seen,
            "stories_seen": total_stories_seen,
            "wall_clock_train_sec": round(self.train_seconds, 3),
            "val_loss_nats": round(val_loss, 6),
            "val_perplexity": round(float(val_metrics["perplexity"]), 4),
            "val_bpc": round(float(val_metrics["bpc"]), 6),
            "val_top1_acc": round(float(val_metrics["top1_accuracy"]), 6),
            "val_top5_acc": round(float(val_metrics["top5_accuracy"]), 6),
            "trigger": trigger_reason,
        }

        if trigger_reason == "token_interval":
            self.logger.log_val_interval(row)
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self._save_state("best.pt")
            self._save_state("last.pt")
        else:
            self.logger.log_char_milestone(row)

        self.logger.info(
            f"[{trigger_reason}] step={self.step} | tokens={self.tokens_seen:,} | "
            f"chars={self.chars_seen:,} | val_loss={val_loss:.4f} | "
            f"val_ppl={val_metrics['perplexity']:.2f} | val_bpc={val_metrics['bpc']:.4f}"
        )
        self.model.train()
        return val_metrics

    def train(self, resume: bool = True) -> Dict[str, Any]:
        """Execute main training loop until `tokens_seen >= token_budget`."""
        self.maybe_resume(resume=resume)
        reset_peak_memory_stats(self.device)
        self.model.train()

        data_iter = iter(self.train_loader)

        while self.tokens_seen < self.token_budget:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t_step_start = time.perf_counter()

            lr = self.scheduler.step(self.tokens_seen)
            self.optimizer.zero_grad(set_to_none=True)

            step_loss_Weighted = 0.0
            step_valid_tokens = 0
            step_chars = 0

            for _ in range(self.grad_accum_steps):
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(self.train_loader)
                    batch = next(data_iter)

                input_ids = batch["input_ids"].to(self.device, non_blocking=True)
                labels = batch["labels"].to(self.device, non_blocking=True)
                valid_tokens = int(batch["valid_tokens"].sum().item())
                batch_chars = int(batch["char_count"].sum().item())
                for sid in batch["story_id"].tolist():
                    self.seen_story_ids.add(int(sid))

                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    _, loss = self.model(input_ids=input_ids, labels=labels)
                    scaled_loss = loss / float(self.grad_accum_steps)

                self.scaler.scale(scaled_loss).backward()

                step_loss_Weighted += float(loss.item()) * valid_tokens
                step_valid_tokens += valid_tokens
                step_chars += batch_chars

            if self.grad_clip > 0.0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

            self.scaler.step(self.optimizer)
            self.scaler.update()

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            step_elapsed = time.perf_counter() - t_step_start

            self.train_seconds += step_elapsed
            self.step += 1
            self.tokens_seen += step_valid_tokens
            self.chars_seen += step_chars
            mean_step_loss = step_loss_Weighted / max(1, step_valid_tokens)
            total_stories_seen = self.stories_seen_count + len(self.seen_story_ids)

            if self.step == 1 or self.step % self.log_every_steps == 0 or self.tokens_seen >= self.token_budget:
                tok_per_sec = self.tokens_seen / max(1e-6, self.train_seconds)
                self.logger.log_train_step(
                    {
                        "step": self.step,
                        "tokens_seen": self.tokens_seen,
                        "chars_seen": self.chars_seen,
                        "stories_seen": total_stories_seen,
                        "train_loss_nats": round(mean_step_loss, 6),
                        "lr": round(lr, 8),
                        "train_seconds": round(self.train_seconds, 3),
                        "tokens_per_sec": round(tok_per_sec, 1),
                    }
                )
                self.logger.info(
                    f"step={self.step:4d} | tokens={self.tokens_seen:10,d}/{self.token_budget:,d} | "
                    f"chars={self.chars_seen:10,d} | stories={total_stories_seen:6,d} | "
                    f"loss={mean_step_loss:.4f} | lr={lr:.6f} | tok/s={tok_per_sec:,.1f}"
                )

            # Check matched-character-exposure milestones
            for milestone in self.char_milestones:
                if milestone not in self.completed_char_milestones and self.chars_seen >= milestone:
                    self.completed_char_milestones.add(milestone)
                    self._run_subset_validation(trigger_reason=f"char_milestone_{milestone}")

            # Check periodic 2M-token validation interval
            if self.tokens_seen >= self.next_eval_token_threshold or self.tokens_seen >= self.token_budget:
                self._run_subset_validation(trigger_reason="token_interval")
                while self.next_eval_token_threshold <= self.tokens_seen:
                    self.next_eval_token_threshold += self.eval_every_tokens

        # Ensure a best.pt exists even if only 1 validation ran
        if not (self.ckpt_dir / "best.pt").exists():
            self._save_state("best.pt")
        self._save_state("last.pt")

        mem_stats = get_peak_memory_stats(self.device)
        avg_throughput = self.tokens_seen / max(1e-6, self.train_seconds)
        return {
            "steps": self.step,
            "tokens_seen": self.tokens_seen,
            "chars_seen": self.chars_seen,
            "stories_seen": self.stories_seen_count + len(self.seen_story_ids),
            "train_seconds": round(self.train_seconds, 2),
            "train_tokens_per_sec": round(avg_throughput, 1),
            "eval_seconds": round(self.eval_seconds, 2),
            "ckpt_seconds": round(self.ckpt_seconds, 2),
            "best_val_subset_loss": round(self.best_val_loss, 6),
            "sessions": self.sessions,
            "peak_gpu_mem_mb": mem_stats["peak_gpu_mem_mb"],
            "peak_host_ram_mb": mem_stats["peak_host_ram_mb"],
            "environment": get_device_info(self.device),
        }

