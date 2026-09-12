from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.metrics.clinical import CHEXPERT_OBSERVATIONS


@dataclass(frozen=True)
class GraphEmbeddingOutput:
    """Graph Embedding output.

    Shapes:
    - vg: [B, C, H, W]
    - graph_node_features: [B, N, hidden_dim]
    - attention_weights: [B, H*W, N]
    """

    vg: torch.Tensor
    graph_node_features: torch.Tensor
    attention_weights: torch.Tensor
    node_names: list[str]


class GraphConvolution(nn.Module):
    """Small dense-adjacency GCN layer for Apple Silicon friendly MVP runs."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(in_dim, out_dim)

    def forward(self, node_features: torch.Tensor, normalized_adjacency: torch.Tensor) -> torch.Tensor:
        if node_features.ndim != 3:
            raise ValueError(f"Expected node_features [B, N, F], got {tuple(node_features.shape)}")
        propagated = torch.matmul(normalized_adjacency.unsqueeze(0), node_features)
        return self.projection(propagated)


class GraphEmbedding(nn.Module):
    """GHFE Graph Embedding branch.

    MVP: uses the train-split disease co-occurrence graph from FAZ 10 and a
    custom dense 2-layer GCN. This intentionally avoids a PyTorch Geometric
    dependency while keeping the paper reproduction boundary explicit.
    """

    def __init__(
        self,
        adjacency: torch.Tensor,
        node_names: list[str] | None = None,
        visual_dim: int = 1024,
        node_feature_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.visual_dim = visual_dim
        self.node_feature_dim = node_feature_dim
        self.hidden_dim = hidden_dim
        self.node_names = node_names or CHEXPERT_OBSERVATIONS
        self.num_nodes = len(self.node_names)
        self._validate_adjacency(adjacency)

        normalized_adjacency = normalize_adjacency(adjacency.float())
        self.register_buffer("adjacency", adjacency.float())
        self.register_buffer("normalized_adjacency", normalized_adjacency)

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.visual_to_node_features = nn.Linear(visual_dim, self.num_nodes * node_feature_dim)
        self.node_embeddings = nn.Parameter(torch.randn(self.num_nodes, node_feature_dim) * 0.02)
        self.gcn1 = GraphConvolution(node_feature_dim, hidden_dim)
        self.gcn2 = GraphConvolution(hidden_dim, hidden_dim)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.query_projection = nn.Linear(visual_dim, hidden_dim)
        self.context_projection = nn.Linear(hidden_dim, visual_dim)
        self.output_norm = nn.BatchNorm2d(visual_dim)

    def _validate_adjacency(self, adjacency: torch.Tensor) -> None:
        if adjacency.ndim != 2:
            raise ValueError(f"Expected adjacency [N, N], got {tuple(adjacency.shape)}")
        if adjacency.shape[0] != adjacency.shape[1]:
            raise ValueError(f"Adjacency must be square, got {tuple(adjacency.shape)}")
        if adjacency.shape[0] != self.num_nodes:
            raise ValueError(f"Adjacency nodes={adjacency.shape[0]} does not match node_names={self.num_nodes}")

    def forward(self, visual_features: torch.Tensor) -> GraphEmbeddingOutput:
        if visual_features.ndim != 4:
            raise ValueError(f"Expected visual_features [B, C, H, W], got {tuple(visual_features.shape)}")
        batch_size, channels, height, width = visual_features.shape
        if channels != self.visual_dim:
            raise ValueError(f"Expected visual_dim={self.visual_dim}, got channels={channels}")

        pooled = self.global_pool(visual_features).flatten(1)
        visual_node_features = self.visual_to_node_features(pooled)
        visual_node_features = visual_node_features.reshape(batch_size, self.num_nodes, self.node_feature_dim)
        node_features = visual_node_features + self.node_embeddings.unsqueeze(0)

        graph_node_features = self.gcn1(node_features, self.normalized_adjacency)
        graph_node_features = self.activation(graph_node_features)
        graph_node_features = self.dropout(graph_node_features)
        graph_node_features = self.gcn2(graph_node_features, self.normalized_adjacency)

        spatial_tokens = visual_features.flatten(2).transpose(1, 2)
        queries = self.query_projection(spatial_tokens)
        attention_scores = torch.matmul(queries, graph_node_features.transpose(1, 2))
        attention_scores = attention_scores / (self.hidden_dim**0.5)
        attention_weights = torch.softmax(attention_scores, dim=-1)
        graph_context = torch.matmul(attention_weights, graph_node_features)
        graph_context = self.context_projection(graph_context)
        graph_context = graph_context.transpose(1, 2).reshape(batch_size, channels, height, width)

        vg = self.output_norm(visual_features + graph_context)
        return GraphEmbeddingOutput(
            vg=vg,
            graph_node_features=graph_node_features,
            attention_weights=attention_weights,
            node_names=list(self.node_names),
        )


def normalize_adjacency(adjacency: torch.Tensor) -> torch.Tensor:
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError(f"Expected square adjacency [N, N], got {tuple(adjacency.shape)}")
    adjacency = adjacency.clone().float()
    adjacency.fill_diagonal_(1.0)
    degree = adjacency.sum(dim=1).clamp_min(1e-12)
    degree_inv_sqrt = torch.pow(degree, -0.5)
    return degree_inv_sqrt[:, None] * adjacency * degree_inv_sqrt[None, :]


def load_disease_graph_tensor(path: Path | str, expected_node_names: list[str] | None = None) -> tuple[torch.Tensor, list[str], dict[str, Any]]:
    graph_path = Path(path)
    if not graph_path.exists():
        raise FileNotFoundError(f"Disease graph tensor not found: {graph_path}")
    payload = torch.load(graph_path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Disease graph tensor must contain a dict payload: {graph_path}")
    adjacency = payload.get("adjacency")
    node_names = payload.get("node_names")
    if not isinstance(adjacency, torch.Tensor):
        raise ValueError(f"Disease graph tensor missing adjacency tensor: {graph_path}")
    if not isinstance(node_names, list) or not all(isinstance(node, str) for node in node_names):
        raise ValueError(f"Disease graph tensor missing node_names list: {graph_path}")
    if expected_node_names is not None and node_names != expected_node_names:
        raise ValueError("Disease graph node_names do not match the expected observation order.")
    return adjacency, node_names, payload


def create_graph_embedding(
    graph_tensor_path: Path | str = Path("data/processed/disease_graph.pt"),
    visual_dim: int = 1024,
    node_feature_dim: int = 128,
    hidden_dim: int = 128,
    dropout: float = 0.1,
) -> GraphEmbedding:
    adjacency, node_names, _ = load_disease_graph_tensor(
        graph_tensor_path,
        expected_node_names=CHEXPERT_OBSERVATIONS,
    )
    return GraphEmbedding(
        adjacency=adjacency,
        node_names=node_names,
        visual_dim=visual_dim,
        node_feature_dim=node_feature_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
    )
