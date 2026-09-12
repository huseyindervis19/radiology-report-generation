from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from torch import nn

from src.models.ramt.student import RAMTStudent
from src.models.ramt.teacher import create_teacher_from_student
from src.preprocessing.tokenizer import WordTokenizer
from src.training.ramt_trainer import RAMTTrainer, RAMTTrainerConfig, sigmoid_rampup, supervised_labeled_loss


class TinyDecoder(nn.Module):
    def __init__(self, channels: int, vocab_size: int) -> None:
        super().__init__()
        self.visual_projection = nn.Linear(channels, vocab_size)
        self.token_embedding = nn.Embedding(vocab_size, vocab_size)

    def forward(self, visual_features: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        pooled = visual_features.mean(dim=(2, 3))
        return self.visual_projection(pooled).unsqueeze(1) + self.token_embedding(input_ids)


class TinyFeatureModel(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.encoder = nn.Conv2d(3, 4, kernel_size=1)
        self.decoder = TinyDecoder(4, vocab_size)

    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images)

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.extract_features(images), input_ids)


def make_tokenizer() -> WordTokenizer:
    return WordTokenizer.build(["normal chest", "mild opacity"], max_length=8)


def make_batch(tokenizer: WordTokenizer) -> dict[str, torch.Tensor]:
    input_ids = torch.tensor(
        [
            [tokenizer.bos_id, tokenizer.token_to_id["normal"], tokenizer.token_to_id["chest"]],
            [tokenizer.bos_id, tokenizer.token_to_id["mild"], tokenizer.token_to_id["opacity"]],
        ]
    )
    target_ids = torch.tensor(
        [
            [tokenizer.token_to_id["normal"], tokenizer.token_to_id["chest"], tokenizer.eos_id],
            [tokenizer.token_to_id["mild"], tokenizer.token_to_id["opacity"], tokenizer.eos_id],
        ]
    )
    torch.manual_seed(7)
    return {
        "student_image": torch.randn(2, 3, 2, 2),
        "teacher_image": torch.randn(2, 3, 2, 2),
        "input_ids": input_ids,
        "target_ids": target_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labeled_mask": torch.tensor([True, False]),
    }


def test_sigmoid_rampup_matches_required_formula() -> None:
    assert sigmoid_rampup(0, 10) == pytest.approx(math.exp(-5.0))
    assert sigmoid_rampup(5, 10) == pytest.approx(math.exp(-1.25))
    assert sigmoid_rampup(10, 10) == pytest.approx(1.0)
    assert sigmoid_rampup(20, 10) == pytest.approx(1.0)
    assert sigmoid_rampup(0, 0) == pytest.approx(1.0)


def test_supervised_loss_uses_only_labeled_samples() -> None:
    logits = torch.tensor(
        [
            [[4.0, 0.0], [0.0, 4.0]],
            [[-20.0, 20.0], [20.0, -20.0]],
        ],
        requires_grad=True,
    )
    targets = torch.tensor([[0, 1], [0, 1]])
    expected = nn.functional.cross_entropy(logits[0], targets[0])

    actual = supervised_labeled_loss(logits, targets, torch.tensor([True, False]), pad_id=-1)

    assert actual.detach().item() == pytest.approx(expected.detach().item())
    actual.backward()
    assert logits.grad is not None
    assert torch.count_nonzero(logits.grad[1]) == 0


def test_one_epoch_updates_student_then_teacher_and_saves_both(tmp_path: Path) -> None:
    tokenizer = make_tokenizer()
    student = RAMTStudent(TinyFeatureModel(tokenizer.vocab_size))
    teacher = create_teacher_from_student(student)
    batch = make_batch(tokenizer)
    initial_student = next(student.parameters()).detach().clone()
    initial_teacher = next(teacher.parameters()).detach().clone()
    trainer = RAMTTrainer(
        student=student,
        teacher=teacher,
        train_loader=[batch],
        val_loader=[batch],
        tokenizer=tokenizer,
        device=torch.device("cpu"),
        config=RAMTTrainerConfig(
            epochs=1,
            accumulation_steps=1,
            ema_alpha=0.5,
            rampup_epochs=0,
            checkpoint_dir=tmp_path / "checkpoints",
            tensorboard_dir=tmp_path / "runs",
        ),
        raw_config={"test": True},
    )

    metrics = trainer.train()

    assert set(metrics) == {"total", "Ls", "Lr", "Li", "lambda", "beta", "val_loss"}
    assert trainer.optimizer_steps == 1
    assert trainer.ema_steps == 1
    assert not torch.allclose(next(student.parameters()), initial_student)
    assert not torch.allclose(next(teacher.parameters()), initial_teacher)
    assert all(param.grad is None for param in teacher.parameters())
    optimizer_param_ids = {id(param) for group in trainer.optimizer.param_groups for param in group["params"]}
    assert optimizer_param_ids.isdisjoint({id(param) for param in teacher.parameters()})

    checkpoint = torch.load(tmp_path / "checkpoints" / "last.pt", map_location="cpu")
    assert "student_state_dict" in checkpoint
    assert "teacher_state_dict" in checkpoint
    assert checkpoint["optimizer_steps"] == checkpoint["ema_steps"] == 1
    assert (tmp_path / "checkpoints" / "best.pt").exists()


def test_checkpoint_resume_restores_training_state_and_continues(tmp_path: Path) -> None:
    tokenizer = make_tokenizer()
    batch = make_batch(tokenizer)

    first_student = RAMTStudent(TinyFeatureModel(tokenizer.vocab_size))
    first_trainer = RAMTTrainer(
        student=first_student,
        teacher=create_teacher_from_student(first_student),
        train_loader=[batch],
        val_loader=[batch],
        tokenizer=tokenizer,
        device=torch.device("cpu"),
        config=RAMTTrainerConfig(
            epochs=1,
            accumulation_steps=1,
            rampup_epochs=0,
            checkpoint_dir=tmp_path / "first" / "checkpoints",
            tensorboard_dir=tmp_path / "first" / "runs",
        ),
        raw_config={"test": True},
    )
    first_trainer.train()
    checkpoint_path = tmp_path / "first" / "checkpoints" / "last.pt"
    saved_parameter = next(first_student.parameters()).detach().clone()

    resumed_student = RAMTStudent(TinyFeatureModel(tokenizer.vocab_size))
    resumed_trainer = RAMTTrainer(
        student=resumed_student,
        teacher=create_teacher_from_student(resumed_student),
        train_loader=[batch],
        val_loader=[batch],
        tokenizer=tokenizer,
        device=torch.device("cpu"),
        config=RAMTTrainerConfig(
            epochs=2,
            accumulation_steps=1,
            rampup_epochs=0,
            checkpoint_dir=tmp_path / "resumed" / "checkpoints",
            tensorboard_dir=tmp_path / "resumed" / "runs",
        ),
        raw_config={"test": True},
    )

    payload = resumed_trainer.load_checkpoint(checkpoint_path)

    assert payload["epoch"] == 1
    assert resumed_trainer.start_epoch == 2
    assert resumed_trainer.optimizer_steps == resumed_trainer.ema_steps == 1
    assert torch.allclose(next(resumed_student.parameters()), saved_parameter)

    resumed_trainer.train()
    resumed_checkpoint = torch.load(
        tmp_path / "resumed" / "checkpoints" / "last.pt", map_location="cpu"
    )
    assert resumed_checkpoint["epoch"] == 2
    assert resumed_checkpoint["optimizer_steps"] == resumed_checkpoint["ema_steps"] == 2
