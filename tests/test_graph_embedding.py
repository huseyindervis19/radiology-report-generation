from pathlib import Path

import pytest
import torch

from src.metrics.clinical import CHEXPERT_OBSERVATIONS
from src.models.ghfe.graph_embedding import (
    GraphEmbedding,
    create_graph_embedding,
    load_disease_graph_tensor,
    normalize_adjacency,
)


def make_adjacency(num_nodes: int) -> torch.Tensor:
    adjacency = torch.eye(num_nodes)
    adjacency[0, 1] = 0.5
    adjacency[1, 0] = 0.5
    adjacency[1, 2] = 0.25
    adjacency[2, 1] = 0.25
    return adjacency


def test_normalize_adjacency_returns_symmetric_square_matrix():
    adjacency = make_adjacency(4)

    normalized = normalize_adjacency(adjacency)

    assert normalized.shape == (4, 4)
    assert torch.allclose(normalized, normalized.T)
    assert torch.all(normalized.diag() > 0)


def test_graph_embedding_shapes():
    node_names = CHEXPERT_OBSERVATIONS[:4]
    module = GraphEmbedding(
        adjacency=make_adjacency(len(node_names)),
        node_names=node_names,
        visual_dim=16,
        node_feature_dim=8,
        hidden_dim=8,
        dropout=0.0,
    )
    module.eval()
    vf = torch.randn(2, 16, 4, 5)

    with torch.no_grad():
        output = module(vf)

    assert output.vg.shape == vf.shape
    assert output.graph_node_features.shape == (2, len(node_names), 8)
    assert output.attention_weights.shape == (2, 20, len(node_names))
    assert output.node_names == node_names
    assert torch.allclose(output.attention_weights.sum(dim=-1), torch.ones(2, 20), atol=1e-5)


def test_graph_embedding_rejects_bad_shapes():
    node_names = CHEXPERT_OBSERVATIONS[:3]
    module = GraphEmbedding(adjacency=torch.eye(3), node_names=node_names, visual_dim=16)

    with pytest.raises(ValueError, match="Expected visual_features"):
        module(torch.randn(16, 4, 5))

    with pytest.raises(ValueError, match="Expected visual_dim"):
        module(torch.randn(1, 15, 4, 5))

    with pytest.raises(ValueError, match="Adjacency must be square"):
        GraphEmbedding(adjacency=torch.ones(3, 4), node_names=node_names, visual_dim=16)

    with pytest.raises(ValueError, match="does not match"):
        GraphEmbedding(adjacency=torch.eye(4), node_names=node_names, visual_dim=16)


def test_load_and_create_graph_embedding_from_tensor(tmp_path: Path):
    graph_path = tmp_path / "disease_graph.pt"
    payload = {
        "node_names": CHEXPERT_OBSERVATIONS,
        "adjacency": torch.eye(len(CHEXPERT_OBSERVATIONS)),
        "note": "test graph",
    }
    torch.save(payload, graph_path)

    adjacency, node_names, loaded_payload = load_disease_graph_tensor(graph_path, expected_node_names=CHEXPERT_OBSERVATIONS)
    module = create_graph_embedding(
        graph_tensor_path=graph_path,
        visual_dim=16,
        node_feature_dim=8,
        hidden_dim=8,
        dropout=0.0,
    )

    assert adjacency.shape == (len(CHEXPERT_OBSERVATIONS), len(CHEXPERT_OBSERVATIONS))
    assert node_names == CHEXPERT_OBSERVATIONS
    assert loaded_payload["note"] == "test graph"
    assert module.num_nodes == len(CHEXPERT_OBSERVATIONS)


def test_load_disease_graph_rejects_node_order_mismatch(tmp_path: Path):
    graph_path = tmp_path / "disease_graph.pt"
    torch.save({"node_names": list(reversed(CHEXPERT_OBSERVATIONS)), "adjacency": torch.eye(14)}, graph_path)

    with pytest.raises(ValueError, match="node_names"):
        load_disease_graph_tensor(graph_path, expected_node_names=CHEXPERT_OBSERVATIONS)
