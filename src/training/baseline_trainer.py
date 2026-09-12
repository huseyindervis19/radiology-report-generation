from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.preprocessing.tokenizer import WordTokenizer
from src.utils.checkpoint import save_checkpoint
from src.utils.logger import get_logger


@dataclass
class BaselineTrainerConfig:
    epochs: int = 1
    accumulation_steps: int = 4
    lr_decoder: float = 1e-4
    lr_encoder: float = 1e-5
    grad_clip_norm: float = 1.0
    checkpoint_dir: Path = Path("checkpoints/baseline")
    generated_reports_dir: Path = Path("outputs/generated_reports")
    tensorboard_dir: Path = Path("runs/baseline")
    max_train_batches: int | None = None
    max_val_batches: int | None = None
    generation_max_length: int = 80
    generated_report_prefix: str = "baseline"


class BaselineTrainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        tokenizer: WordTokenizer,
        device: torch.device,
        config: BaselineTrainerConfig,
        raw_config: dict[str, Any],
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.tokenizer = tokenizer
        self.device = device
        self.config = config
        self.raw_config = raw_config
        self.logger = get_logger("baseline_trainer")
        self.criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)
        self.optimizer = self._build_optimizer()
        self.writer = SummaryWriter(log_dir=str(config.tensorboard_dir))
        self.best_val_loss = math.inf

    def _build_optimizer(self) -> torch.optim.Optimizer:
        seen_param_ids: set[int] = set()

        def collect(module: nn.Module | None) -> list[nn.Parameter]:
            if module is None:
                return []
            params = []
            for param in module.parameters():
                if param.requires_grad and id(param) not in seen_param_ids:
                    seen_param_ids.add(id(param))
                    params.append(param)
            return params

        encoder_params = collect(getattr(self.model, "encoder", None))
        decoder_params = collect(getattr(self.model, "decoder", None))
        extra_params = [param for param in self.model.parameters() if param.requires_grad and id(param) not in seen_param_ids]
        param_groups: list[dict[str, Any]] = []
        if encoder_params:
            param_groups.append({"params": encoder_params, "lr": self.config.lr_encoder})
        if extra_params:
            param_groups.append({"params": extra_params, "lr": self.config.lr_decoder})
        if decoder_params:
            param_groups.append({"params": decoder_params, "lr": self.config.lr_decoder})
        if not param_groups:
            raise RuntimeError("No trainable parameters found for report generation model.")
        return torch.optim.AdamW(param_groups)

    def train(self) -> dict[str, float]:
        self.model.to(self.device)
        final_train_loss = math.inf
        final_val_loss = math.inf
        try:
            for epoch in range(1, self.config.epochs + 1):
                final_train_loss = self.train_one_epoch(epoch)
                final_val_loss = self.validate(epoch)
                self.writer.add_scalar("loss/train_epoch", final_train_loss, epoch)
                self.writer.add_scalar("loss/val_epoch", final_val_loss, epoch)
                self.save_checkpoints(epoch, final_val_loss)
                self.write_generated_report(epoch)
                self.logger.info(
                    "Epoch %d complete | train_loss=%.6f | val_loss=%.6f",
                    epoch,
                    final_train_loss,
                    final_val_loss,
                )
        finally:
            self.writer.flush()
            self.writer.close()
        return {"train_loss": final_train_loss, "val_loss": final_val_loss}

    def train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        steps = 0

        for batch_idx, batch in enumerate(self.train_loader, start=1):
            if self.config.max_train_batches is not None and batch_idx > self.config.max_train_batches:
                break

            images = batch["image"].to(self.device)
            input_ids = batch["input_ids"].to(self.device)
            target_ids = batch["target_ids"].to(self.device)
            logits = self.model(images=images, input_ids=input_ids)
            self._validate_training_tensors(images, input_ids, target_ids, logits)
            loss = self.compute_loss(logits, target_ids)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite train loss at epoch={epoch} batch={batch_idx}: {loss.item()}")

            scaled_loss = loss / self.config.accumulation_steps
            scaled_loss.backward()
            if batch_idx % self.config.accumulation_steps == 0:
                self._optimizer_step(epoch, batch_idx)

            total_loss += float(loss.detach().cpu())
            steps += 1
            self.writer.add_scalar("loss/train_step", float(loss.detach().cpu()), self._global_step(epoch, batch_idx))

        if steps and steps % self.config.accumulation_steps != 0:
            self._optimizer_step(epoch, steps)
        if steps == 0:
            raise RuntimeError("No training batches were processed.")
        return total_loss / steps

    def validate(self, epoch: int) -> float:
        self.model.eval()
        total_loss = 0.0
        steps = 0
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.val_loader, start=1):
                if self.config.max_val_batches is not None and batch_idx > self.config.max_val_batches:
                    break
                images = batch["image"].to(self.device)
                input_ids = batch["input_ids"].to(self.device)
                target_ids = batch["target_ids"].to(self.device)
                logits = self.model(images=images, input_ids=input_ids)
                loss = self.compute_loss(logits, target_ids)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite val loss at epoch={epoch} batch={batch_idx}: {loss.item()}")
                total_loss += float(loss.detach().cpu())
                steps += 1
        if steps == 0:
            raise RuntimeError("No validation batches were processed.")
        return total_loss / steps

    def compute_loss(self, logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        return self.criterion(logits.reshape(-1, logits.shape[-1]), target_ids.reshape(-1))

    def _optimizer_step(self, epoch: int, batch_idx: int) -> None:
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f"Non-finite gradient norm at epoch={epoch} batch={batch_idx}: {grad_norm}")
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    def _validate_training_tensors(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        target_ids: torch.Tensor,
        logits: torch.Tensor,
    ) -> None:
        if logits.shape[:2] != target_ids.shape:
            raise RuntimeError(f"Logits/target shape mismatch: logits={tuple(logits.shape)}, target={tuple(target_ids.shape)}")
        if input_ids.shape != target_ids.shape:
            raise RuntimeError(f"Input/target shape mismatch: input={tuple(input_ids.shape)}, target={tuple(target_ids.shape)}")
        if images.dtype != torch.float32:
            raise RuntimeError(f"Expected float32 images on M2 baseline, got {images.dtype}")

    def save_checkpoints(self, epoch: int, val_loss: float) -> None:
        last_path = self.config.checkpoint_dir / "last.pt"
        save_checkpoint(last_path, self.model, self.optimizer, epoch, self.raw_config, self.tokenizer, val_loss)
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            best_path = self.config.checkpoint_dir / "best.pt"
            save_checkpoint(best_path, self.model, self.optimizer, epoch, self.raw_config, self.tokenizer, val_loss)

    @torch.no_grad()
    def write_generated_report(self, epoch: int) -> None:
        self.config.generated_reports_dir.mkdir(parents=True, exist_ok=True)
        self.model.eval()
        batch = next(iter(self.val_loader))
        images = batch["image"].to(self.device)
        generated_ids = self.model.generate(images=images[:1], max_length=self.config.generation_max_length)
        generated = self.tokenizer.decode(generated_ids[0].detach().cpu().tolist())
        reference = batch["raw_report"][0]
        output_path = self.config.generated_reports_dir / f"{self.config.generated_report_prefix}_epoch_{epoch:03d}.txt"
        output_path.write_text(
            "\n".join(
                [
                    f"epoch: {epoch}",
                    f"study_id: {batch['study_id'][0]}",
                    f"image_id: {batch['image_id'][0]}",
                    f"generated: {generated}",
                    f"reference: {reference}",
                    "",
                ]
            ),
            encoding="utf-8",
        )

    def _global_step(self, epoch: int, batch_idx: int) -> int:
        loader_length = self.config.max_train_batches or len(self.train_loader)
        return (epoch - 1) * loader_length + batch_idx
