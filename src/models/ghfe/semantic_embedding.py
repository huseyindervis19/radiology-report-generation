from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from src.metrics.clinical import CHEXPERT_OBSERVATIONS


@dataclass(frozen=True)
class SemanticEmbeddingOutput:
    """Semantic Embedding output.

    Shapes:
    - vs: [B, C, H, W]
    - term_logits: [B, num_terms]
    - term_probs: [B, num_terms]
    - topk_indices: [B, K]
    - topk_terms: list[list[str]] when debug=True, else []
    """

    vs: torch.Tensor
    term_logits: torch.Tensor
    term_probs: torch.Tensor
    topk_indices: torch.Tensor
    topk_terms: list[list[str]]


class SemanticEmbedding(nn.Module):
    """GHFE Semantic Embedding branch.

    MVP: uses 14 CheXpert-style observation names as the medical term space.
    Paper reproduction can later replace this with the exact paper term vocabulary.
    """

    def __init__(
        self,
        visual_dim: int = 1024,
        hidden_dim: int = 256,
        term_dim: int = 256,
        top_k: int = 3,
        terms: list[str] | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.visual_dim = visual_dim
        self.hidden_dim = hidden_dim
        self.term_dim = term_dim
        self.terms = terms or CHEXPERT_OBSERVATIONS
        self.num_terms = len(self.terms)
        if self.num_terms == 0:
            raise ValueError("SemanticEmbedding requires at least one medical term.")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if top_k > self.num_terms:
            raise ValueError(f"top_k={top_k} cannot exceed num_terms={self.num_terms}")
        self.top_k = top_k

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.term_classifier = nn.Sequential(
            nn.Linear(visual_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.num_terms),
        )
        self.term_embeddings = nn.Embedding(self.num_terms, term_dim)
        self.query_projection = nn.Linear(visual_dim, term_dim)
        self.context_projection = nn.Linear(term_dim, visual_dim)
        self.output_norm = nn.BatchNorm2d(visual_dim)

    def forward(self, visual_features: torch.Tensor, debug: bool = False) -> SemanticEmbeddingOutput:
        if visual_features.ndim != 4:
            raise ValueError(f"Expected visual_features [B, C, H, W], got {tuple(visual_features.shape)}")
        batch_size, channels, height, width = visual_features.shape
        if channels != self.visual_dim:
            raise ValueError(f"Expected visual_dim={self.visual_dim}, got channels={channels}")

        pooled = self.global_pool(visual_features).flatten(1)
        term_logits = self.term_classifier(pooled)
        term_probs = torch.sigmoid(term_logits)
        _, topk_indices = torch.topk(term_probs, k=self.top_k, dim=1)

        selected_term_embeddings = self.term_embeddings(topk_indices)
        spatial_tokens = visual_features.flatten(2).transpose(1, 2)
        queries = self.query_projection(spatial_tokens)
        attention_scores = torch.matmul(queries, selected_term_embeddings.transpose(1, 2))
        attention_scores = attention_scores / (self.term_dim**0.5)
        attention_weights = torch.softmax(attention_scores, dim=-1)
        semantic_context = torch.matmul(attention_weights, selected_term_embeddings)
        semantic_context = self.context_projection(semantic_context)
        semantic_context = semantic_context.transpose(1, 2).reshape(batch_size, channels, height, width)

        vs = self.output_norm(visual_features + semantic_context)
        topk_terms = [[self.terms[index] for index in row.tolist()] for row in topk_indices] if debug else []
        return SemanticEmbeddingOutput(
            vs=vs,
            term_logits=term_logits,
            term_probs=term_probs,
            topk_indices=topk_indices,
            topk_terms=topk_terms,
        )


def create_semantic_embedding(
    visual_dim: int = 1024,
    hidden_dim: int = 256,
    term_dim: int = 256,
    top_k: int = 3,
    dropout: float = 0.1,
) -> SemanticEmbedding:
    return SemanticEmbedding(
        visual_dim=visual_dim,
        hidden_dim=hidden_dim,
        term_dim=term_dim,
        top_k=top_k,
        dropout=dropout,
    )
