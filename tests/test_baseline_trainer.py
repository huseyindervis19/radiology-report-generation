from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.preprocessing.tokenizer import WordTokenizer
from src.training.baseline_trainer import BaselineTrainer, BaselineTrainerConfig


class TinyBaseline(torch.nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.encoder = torch.nn.Conv2d(3, 4, kernel_size=1)
        self.decoder = torch.nn.Linear(4, vocab_size)
        self.bos_id = 1
        self.eos_id = 2
        self.pad_id = 0

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        pooled = self.encoder(images).mean(dim=(2, 3))
        logits = self.decoder(pooled).unsqueeze(1).repeat(1, input_ids.shape[1], 1)
        return logits

    @torch.no_grad()
    def generate(self, images: torch.Tensor, max_length: int | None = None) -> torch.Tensor:
        length = max_length or 4
        output = torch.full((images.shape[0], length), self.pad_id, dtype=torch.long, device=images.device)
        output[:, 0] = self.bos_id
        output[:, -1] = self.eos_id
        return output


def make_loader() -> DataLoader:
    batch = {
        "image": torch.randn(2, 3, 8, 8),
        "input_ids": torch.tensor([[1, 4, 2], [1, 5, 2]], dtype=torch.long),
        "target_ids": torch.tensor([[4, 2, 0], [5, 2, 0]], dtype=torch.long),
        "raw_report": ["no pneumothorax.", "normal chest."],
        "study_id": ["S1", "S2"],
        "image_id": ["I1", "I2"],
    }
    return DataLoader([batch], batch_size=None)


def test_baseline_trainer_one_epoch_writes_outputs(tmp_path: Path):
    tokenizer = WordTokenizer.build(["no pneumothorax.", "normal chest."], max_length=8)
    model = TinyBaseline(vocab_size=tokenizer.vocab_size)
    config = BaselineTrainerConfig(
        epochs=1,
        accumulation_steps=1,
        checkpoint_dir=tmp_path / "checkpoints",
        generated_reports_dir=tmp_path / "generated",
        tensorboard_dir=tmp_path / "runs",
        max_train_batches=1,
        max_val_batches=1,
        generation_max_length=6,
    )
    trainer = BaselineTrainer(
        model=model,
        train_loader=make_loader(),
        val_loader=make_loader(),
        tokenizer=tokenizer,
        device=torch.device("cpu"),
        config=config,
        raw_config={"seed": 42},
    )

    metrics = trainer.train()

    assert metrics["train_loss"] > 0
    assert metrics["val_loss"] > 0
    assert (tmp_path / "checkpoints" / "last.pt").exists()
    assert (tmp_path / "checkpoints" / "best.pt").exists()
    assert (tmp_path / "generated" / "baseline_epoch_001.txt").exists()
    checkpoint = torch.load(tmp_path / "checkpoints" / "last.pt", map_location="cpu")
    assert checkpoint["epoch"] == 1
    assert checkpoint["config"] == {"seed": 42}
    assert "tokenizer" in checkpoint
