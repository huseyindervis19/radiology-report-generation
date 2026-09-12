from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.preprocessing.tokenizer import WordTokenizer


def tokenizer_state(tokenizer: WordTokenizer) -> dict[str, Any]:
    return {
        "token_to_id": tokenizer.token_to_id,
        "max_length": tokenizer.max_length,
    }


def save_checkpoint(
    path: Path | str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    config: dict[str, Any],
    tokenizer: WordTokenizer,
    val_loss: float,
) -> None:
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "config": config,
        "tokenizer": tokenizer_state(tokenizer),
        "val_loss": val_loss,
    }
    torch.save(payload, checkpoint_path)
