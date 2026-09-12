from __future__ import annotations

import torch
from torch import nn

from src.models.transformer_decoder import TransformerReportDecoder
from src.models.visual_encoder import DenseNet121VisualEncoder


class BaselineReportGenerator(nn.Module):
    """Image -> DenseNet121 spatial features -> Transformer decoder -> token logits."""

    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        bos_id: int,
        eos_id: int,
        encoder: DenseNet121VisualEncoder | None = None,
        pretrained: bool = True,
        freeze_encoder: bool = True,
        visual_dim: int = 1024,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_length: int = 80,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.max_length = max_length
        self.encoder = encoder if encoder is not None else DenseNet121VisualEncoder(
            pretrained=pretrained,
            freeze_encoder=freeze_encoder,
        )
        self.decoder = TransformerReportDecoder(
            vocab_size=vocab_size,
            visual_dim=visual_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_length=max_length,
            pad_id=pad_id,
        )

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        visual_features = self.encoder(images)
        return self.decoder(visual_features=visual_features, input_ids=input_ids)

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        max_length: int | None = None,
        force_eos_at_max_length: bool = True,
    ) -> torch.Tensor:
        self.eval()
        effective_max_length = max_length if max_length is not None else self.max_length
        if effective_max_length < 2:
            raise ValueError("max_length must be at least 2 for BOS/EOS generation.")

        visual_features = self.encoder(images)
        generated = torch.full(
            (images.shape[0], 1),
            fill_value=self.bos_id,
            dtype=torch.long,
            device=images.device,
        )

        finished = torch.zeros(images.shape[0], dtype=torch.bool, device=images.device)
        for _ in range(effective_max_length - 1):
            logits = self.decoder(visual_features=visual_features, input_ids=generated)
            next_token = logits[:, -1, :].argmax(dim=-1)
            next_token = torch.where(finished, torch.full_like(next_token, self.pad_id), next_token)
            generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)
            finished = finished | next_token.eq(self.eos_id)
            if bool(finished.all()):
                break
        if force_eos_at_max_length and generated.shape[1] == effective_max_length:
            generated[:, -1] = torch.where(
                finished,
                generated[:, -1],
                torch.full_like(generated[:, -1], self.eos_id),
            )
        return generated


def create_baseline_model(
    vocab_size: int,
    pad_id: int,
    bos_id: int,
    eos_id: int,
    pretrained: bool = True,
    freeze_encoder: bool = True,
    d_model: int = 256,
    nhead: int = 4,
    num_layers: int = 2,
    dim_feedforward: int = 512,
    dropout: float = 0.1,
    max_length: int = 80,
) -> BaselineReportGenerator:
    return BaselineReportGenerator(
        vocab_size=vocab_size,
        pad_id=pad_id,
        bos_id=bos_id,
        eos_id=eos_id,
        pretrained=pretrained,
        freeze_encoder=freeze_encoder,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        max_length=max_length,
    )
