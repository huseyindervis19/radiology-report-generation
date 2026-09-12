from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_length: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        positions = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
        div_terms = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_length, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(positions * div_terms)
        pe[:, 1::2] = torch.cos(positions * div_terms[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        if embeddings.ndim != 3:
            raise ValueError(f"Expected embeddings [B, L, D], got {tuple(embeddings.shape)}")
        seq_len = embeddings.shape[1]
        if seq_len > self.pe.shape[1]:
            raise ValueError(f"Sequence length {seq_len} exceeds max positional length {self.pe.shape[1]}")
        return self.dropout(embeddings + self.pe[:, :seq_len].to(dtype=embeddings.dtype, device=embeddings.device))


class TransformerReportDecoder(nn.Module):
    """Transformer decoder that attends over spatial visual feature tokens."""

    def __init__(
        self,
        vocab_size: int,
        visual_dim: int = 1024,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_length: int = 80,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        if d_model % nhead != 0:
            raise ValueError(f"d_model={d_model} must be divisible by nhead={nhead}")

        self.vocab_size = vocab_size
        self.visual_dim = visual_dim
        self.d_model = d_model
        self.max_length = max_length
        self.pad_id = pad_id

        self.visual_projection = nn.Linear(visual_dim, d_model)
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.position_encoding = SinusoidalPositionalEncoding(d_model=d_model, max_length=max_length, dropout=dropout)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=False,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.output_projection = nn.Linear(d_model, vocab_size)

    def visual_features_to_memory(self, visual_features: torch.Tensor) -> torch.Tensor:
        if visual_features.ndim != 4:
            raise ValueError(f"Expected visual features [B, C, H, W], got {tuple(visual_features.shape)}")
        if visual_features.shape[1] != self.visual_dim:
            raise ValueError(f"Expected visual feature channels {self.visual_dim}, got {visual_features.shape[1]}")
        memory = visual_features.flatten(2).transpose(1, 2)
        return self.visual_projection(memory)

    def create_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1)

    def forward(self, visual_features: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError(f"Expected input_ids [B, L], got {tuple(input_ids.shape)}")
        if input_ids.shape[1] > self.max_length:
            raise ValueError(f"Input length {input_ids.shape[1]} exceeds max_length {self.max_length}")

        memory = self.visual_features_to_memory(visual_features)
        token_embeddings = self.token_embedding(input_ids) * math.sqrt(self.d_model)
        token_embeddings = self.position_encoding(token_embeddings)
        causal_mask = self.create_causal_mask(input_ids.shape[1], input_ids.device)
        padding_mask = input_ids.eq(self.pad_id)
        decoded = self.decoder(
            tgt=token_embeddings,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=padding_mask,
        )
        logits = self.output_projection(decoded)
        if logits.shape != (*input_ids.shape, self.vocab_size):
            raise RuntimeError(f"Expected logits [B, L, V], got {tuple(logits.shape)}")
        return logits
