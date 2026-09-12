from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.losses.feature_consistency import FeatureConsistencyLoss
from src.losses.report_consistency import ReportConsistencyLoss
from src.models.ramt.ema import EMATeacherUpdater
from src.models.ramt.student import RAMTStudent
from src.models.ramt.teacher import RAMTTeacher
from src.preprocessing.tokenizer import SPECIAL_TOKENS, WordTokenizer
from src.utils.logger import get_logger


@dataclass
class RAMTTrainerConfig:
    epochs: int = 1
    accumulation_steps: int = 4
    lr_decoder: float = 1e-4
    lr_encoder: float = 1e-5
    grad_clip_norm: float = 1.0
    ema_alpha: float = 0.99
    beta: float = 0.2
    rampup_epochs: int = 5
    report_weight: float = 1.0
    report_temperature: float = 1.0
    feature_weight: float = 1.0
    feature_mode: str = "mse"
    checkpoint_dir: Path = Path("checkpoints/ramt")
    tensorboard_dir: Path = Path("runs/ramt")
    max_train_batches: int | None = None
    max_val_batches: int | None = None

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.accumulation_steps <= 0:
            raise ValueError("accumulation_steps must be positive")
        if self.grad_clip_norm <= 0.0:
            raise ValueError("grad_clip_norm must be positive")
        if self.beta < 0.0:
            raise ValueError("beta must be non-negative")
        if self.rampup_epochs < 0:
            raise ValueError("rampup_epochs must be non-negative")


def sigmoid_rampup(current: float, rampup_length: float) -> float:
    """Return exp(-5 * (1 - t/T)^2), clipped to the ramp-up interval."""
    if rampup_length < 0:
        raise ValueError("rampup_length must be non-negative")
    if rampup_length == 0:
        return 1.0
    phase = 1.0 - min(max(current, 0.0), rampup_length) / rampup_length
    return math.exp(-5.0 * phase * phase)


def supervised_labeled_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    labeled_mask: torch.Tensor,
    pad_id: int,
) -> torch.Tensor:
    if logits.ndim != 3 or logits.shape[:2] != target_ids.shape:
        raise ValueError(
            f"Expected logits [B, L, V] matching targets [B, L], got {tuple(logits.shape)} and {tuple(target_ids.shape)}"
        )
    if labeled_mask.shape != target_ids.shape[:1]:
        raise ValueError(f"Expected labeled_mask [B], got {tuple(labeled_mask.shape)}")
    labeled_mask = labeled_mask.to(device=logits.device, dtype=torch.bool)
    if not bool(labeled_mask.any()):
        raise ValueError("RAMT batch must contain at least one labeled sample for supervised CE.")
    labeled_logits = logits[labeled_mask]
    labeled_targets = target_ids[labeled_mask]
    return nn.functional.cross_entropy(
        labeled_logits.reshape(-1, labeled_logits.shape[-1]),
        labeled_targets.reshape(-1),
        ignore_index=pad_id,
    )


class RAMTTrainer:
    def __init__(
        self,
        student: RAMTStudent,
        teacher: RAMTTeacher,
        train_loader: DataLoader,
        val_loader: DataLoader,
        tokenizer: WordTokenizer,
        device: torch.device,
        config: RAMTTrainerConfig,
        raw_config: dict[str, Any],
    ) -> None:
        self.student = student
        self.teacher = teacher
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.tokenizer = tokenizer
        self.device = device
        self.config = config
        self.raw_config = raw_config
        self.logger = get_logger("ramt_trainer")
        self.report_loss = ReportConsistencyLoss(
            weight=config.report_weight,
            temperature=config.report_temperature,
        )
        self.feature_loss = FeatureConsistencyLoss(
            mode=config.feature_mode,
            weight=config.feature_weight,
        )
        self.ema = EMATeacherUpdater(alpha=config.ema_alpha)
        self.optimizer = self._build_optimizer()
        self.writer = SummaryWriter(log_dir=str(config.tensorboard_dir))
        self.best_val_loss = math.inf
        self.optimizer_steps = 0
        self.ema_steps = 0
        self.start_epoch = 1
        self.history: list[dict[str, float | int]] = []

    def _build_optimizer(self) -> torch.optim.Optimizer:
        seen: set[int] = set()

        def collect(module: nn.Module | None) -> list[nn.Parameter]:
            if module is None:
                return []
            params = []
            for param in module.parameters():
                if param.requires_grad and id(param) not in seen:
                    seen.add(id(param))
                    params.append(param)
            return params

        encoder_params = collect(getattr(self.student, "encoder", None))
        decoder_params = collect(getattr(self.student, "decoder", None))
        extra_params = [param for param in self.student.parameters() if param.requires_grad and id(param) not in seen]
        groups: list[dict[str, Any]] = []
        if encoder_params:
            groups.append({"params": encoder_params, "lr": self.config.lr_encoder})
        if extra_params:
            groups.append({"params": extra_params, "lr": self.config.lr_decoder})
        if decoder_params:
            groups.append({"params": decoder_params, "lr": self.config.lr_decoder})
        if not groups:
            raise RuntimeError("No trainable student parameters found.")
        teacher_ids = {id(param) for param in self.teacher.parameters()}
        if any(id(param) in teacher_ids for group in groups for param in group["params"]):
            raise RuntimeError("Teacher parameters must not be included in the optimizer.")
        return torch.optim.AdamW(groups)

    def train(self) -> dict[str, float]:
        self.student.to(self.device)
        self.teacher.to(self.device)
        self.teacher.freeze()
        final_metrics: dict[str, float] = {}
        try:
            if self.start_epoch > self.config.epochs:
                raise ValueError(
                    f"Checkpoint already reached epoch {self.start_epoch - 1}; "
                    f"target epochs is {self.config.epochs}."
                )
            for epoch in range(self.start_epoch, self.config.epochs + 1):
                train_metrics = self.train_one_epoch(epoch)
                val_loss = self.validate(epoch)
                final_metrics = {**train_metrics, "val_loss": val_loss}
                for name, value in train_metrics.items():
                    self.writer.add_scalar(f"epoch/{name}", value, epoch)
                self.writer.add_scalar("epoch/val_loss", val_loss, epoch)
                self.history.append(
                    {
                        "epoch": epoch,
                        **final_metrics,
                        "optimizer_steps": self.optimizer_steps,
                        "ema_steps": self.ema_steps,
                    }
                )
                self.save_checkpoints(epoch, val_loss, final_metrics)
                self.logger.info(
                    "Epoch %d | total=%.6f Ls=%.6f Lr=%.6f Li=%.6f lambda=%.4f beta=%.4f val=%.6f",
                    epoch,
                    train_metrics["total"],
                    train_metrics["Ls"],
                    train_metrics["Lr"],
                    train_metrics["Li"],
                    train_metrics["lambda"],
                    train_metrics["beta"],
                    val_loss,
                )
        except RuntimeError as exc:
            if self._is_memory_error(exc):
                raise RuntimeError(self.mps_oom_message()) from exc
            raise
        finally:
            self.writer.flush()
            self.writer.close()
        return final_metrics

    def load_checkpoint(self, path: Path | str) -> dict[str, Any]:
        checkpoint_path = Path(path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"RAMT checkpoint not found: {checkpoint_path}")
        self.student.to(self.device)
        self.teacher.to(self.device)
        payload = torch.load(checkpoint_path, map_location=self.device)
        required = {"epoch", "student_state_dict", "teacher_state_dict", "optimizer_state_dict"}
        missing = sorted(required.difference(payload))
        if missing:
            raise ValueError(f"Invalid RAMT checkpoint; missing keys: {', '.join(missing)}")
        self.student.load_state_dict(payload["student_state_dict"])
        self.teacher.load_state_dict(payload["teacher_state_dict"])
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        self.teacher.freeze()
        self.start_epoch = int(payload["epoch"]) + 1
        self.best_val_loss = float(payload.get("best_val_loss", payload.get("val_loss", math.inf)))
        self.optimizer_steps = int(payload.get("optimizer_steps", 0))
        self.ema_steps = int(payload.get("ema_steps", 0))
        self.history = list(payload.get("history", []))
        self.logger.info(
            "Resumed RAMT checkpoint %s at epoch %d (optimizer=%d, EMA=%d)",
            checkpoint_path,
            self.start_epoch,
            self.optimizer_steps,
            self.ema_steps,
        )
        return payload

    def train_one_epoch(self, epoch: int) -> dict[str, float]:
        self.student.train()
        self.teacher.eval()
        self.optimizer.zero_grad(set_to_none=True)
        totals = {name: 0.0 for name in ("total", "Ls", "Lr", "Li", "lambda")}
        steps = 0
        effective_batches = self.config.max_train_batches or len(self.train_loader)
        rampup_batches = self.config.rampup_epochs * effective_batches

        for batch_idx, batch in enumerate(self.train_loader, start=1):
            if self.config.max_train_batches is not None and batch_idx > self.config.max_train_batches:
                break
            student_images = batch["student_image"].to(self.device)
            teacher_images = batch["teacher_image"].to(self.device)
            input_ids = batch["input_ids"].to(self.device)
            target_ids = batch["target_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device, dtype=torch.bool)
            labeled_mask = batch["labeled_mask"].to(self.device, dtype=torch.bool)

            student_logits, student_features = self._forward_with_features(self.student, student_images, input_ids)
            with torch.no_grad():
                teacher_logits, teacher_features = self._forward_with_features(self.teacher, teacher_images, input_ids)
            self._validate_tensors(student_logits, teacher_logits, target_ids, attention_mask, labeled_mask)

            supervised = supervised_labeled_loss(student_logits, target_ids, labeled_mask, self.tokenizer.pad_id)
            report = self.report_loss(student_logits, teacher_logits, pad_mask=attention_mask)
            feature = self.feature_loss(student_features, teacher_features)
            progress = (epoch - 1) * effective_batches + batch_idx - 1
            consistency_weight = sigmoid_rampup(progress, rampup_batches)
            total = supervised + consistency_weight * (report + self.config.beta * feature)
            if not torch.isfinite(total):
                raise FloatingPointError(f"Non-finite RAMT loss at epoch={epoch} batch={batch_idx}: {total.item()}")

            (total / self.config.accumulation_steps).backward()
            if batch_idx % self.config.accumulation_steps == 0:
                self._optimizer_and_ema_step(epoch, batch_idx)

            values = {
                "total": float(total.detach().cpu()),
                "Ls": float(supervised.detach().cpu()),
                "Lr": float(report.detach().cpu()),
                "Li": float(feature.detach().cpu()),
                "lambda": consistency_weight,
            }
            for name, value in values.items():
                totals[name] += value
                self.writer.add_scalar(f"train/{name}", value, self._global_step(epoch, batch_idx))
            self.writer.add_scalar("train/beta", self.config.beta, self._global_step(epoch, batch_idx))
            steps += 1

        if steps and steps % self.config.accumulation_steps != 0:
            self._optimizer_and_ema_step(epoch, steps)
        if steps == 0:
            raise RuntimeError("No RAMT training batches were processed.")
        return {**{name: value / steps for name, value in totals.items()}, "beta": self.config.beta}

    @torch.no_grad()
    def validate(self, epoch: int) -> float:
        self.student.eval()
        total = 0.0
        steps = 0
        for batch_idx, batch in enumerate(self.val_loader, start=1):
            if self.config.max_val_batches is not None and batch_idx > self.config.max_val_batches:
                break
            images = batch["student_image"].to(self.device)
            input_ids = batch["input_ids"].to(self.device)
            target_ids = batch["target_ids"].to(self.device)
            labeled_mask = batch["labeled_mask"].to(self.device, dtype=torch.bool)
            logits, _ = self._forward_with_features(self.student, images, input_ids)
            loss = supervised_labeled_loss(logits, target_ids, labeled_mask, self.tokenizer.pad_id)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite validation loss at epoch={epoch} batch={batch_idx}")
            total += float(loss.cpu())
            steps += 1
        if steps == 0:
            raise RuntimeError("No validation batches were processed.")
        return total / steps

    @staticmethod
    def _forward_with_features(
        model: RAMTStudent | RAMTTeacher,
        images: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = model.extract_features(images)
        hybrid = getattr(features, "vhybrid", features)
        if not isinstance(hybrid, torch.Tensor) or hybrid.ndim != 4:
            raise RuntimeError("RAMT extract_features() must provide a [B, C, H, W] tensor or .vhybrid.")
        logits = model.decoder(visual_features=hybrid, input_ids=input_ids)
        return logits, hybrid

    def _optimizer_and_ema_step(self, epoch: int, batch_idx: int) -> None:
        grad_norm = torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.config.grad_clip_norm)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f"Non-finite gradient norm at epoch={epoch} batch={batch_idx}: {grad_norm}")
        self.optimizer.step()
        self.optimizer_steps += 1
        self.ema.step(self.student, self.teacher)
        self.ema_steps += 1
        self.optimizer.zero_grad(set_to_none=True)

    @staticmethod
    def _validate_tensors(
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        targets: torch.Tensor,
        attention_mask: torch.Tensor,
        labeled_mask: torch.Tensor,
    ) -> None:
        if student_logits.shape != teacher_logits.shape:
            raise RuntimeError("Student and teacher logits must have identical shapes.")
        if student_logits.shape[:2] != targets.shape or attention_mask.shape != targets.shape:
            raise RuntimeError("RAMT logits, targets and attention mask shapes are inconsistent.")
        if labeled_mask.shape != targets.shape[:1]:
            raise RuntimeError("RAMT labeled mask must have shape [B].")

    def save_checkpoints(self, epoch: int, val_loss: float, metrics: dict[str, float]) -> None:
        self.config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        is_best = val_loss < self.best_val_loss
        if is_best:
            self.best_val_loss = val_loss
        payload = {
            "epoch": epoch,
            "student_state_dict": self.student.state_dict(),
            "teacher_state_dict": self.teacher.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_loss": val_loss,
            "best_val_loss": self.best_val_loss,
            "metrics": metrics,
            "config": self.raw_config,
            "trainer_config": {**asdict(self.config), "checkpoint_dir": str(self.config.checkpoint_dir), "tensorboard_dir": str(self.config.tensorboard_dir)},
            "tokenizer": {
                "token_to_id": self.tokenizer.token_to_id,
                "max_length": self.tokenizer.max_length,
                "special_tokens": SPECIAL_TOKENS,
            },
            "optimizer_steps": self.optimizer_steps,
            "ema_steps": self.ema_steps,
            "history": self.history,
        }
        torch.save(payload, self.config.checkpoint_dir / "last.pt")
        if is_best:
            torch.save(payload, self.config.checkpoint_dir / "best.pt")

    def _global_step(self, epoch: int, batch_idx: int) -> int:
        length = self.config.max_train_batches or len(self.train_loader)
        return (epoch - 1) * length + batch_idx

    @staticmethod
    def _is_memory_error(exc: RuntimeError) -> bool:
        message = str(exc).lower()
        return "out of memory" in message or ("mps" in message and "memory" in message)

    @staticmethod
    def mps_oom_message() -> str:
        return (
            "MPS out of memory during RAMT training. Reduce ramt.physical_batch_size from 4 to 2 "
            "and use a 1+1 labeled/unlabeled batch, then reduce image.size 224->192 or "
            "ghfe.projection_dim/decoder.d_model 256->128. Increase accumulation_steps to preserve "
            "the effective batch size. Keep the encoder frozen for local M2 runs."
        )
