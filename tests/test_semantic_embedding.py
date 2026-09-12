import pytest
import torch

from src.metrics.clinical import CHEXPERT_OBSERVATIONS
from src.models.ghfe.semantic_embedding import SemanticEmbedding, create_semantic_embedding


def test_semantic_embedding_shapes_and_debug_terms():
    module = create_semantic_embedding(visual_dim=16, hidden_dim=8, term_dim=8, top_k=3, dropout=0.0)
    module.eval()
    vf = torch.randn(2, 16, 4, 5)

    with torch.no_grad():
        output = module(vf, debug=True)

    assert output.vs.shape == vf.shape
    assert output.term_logits.shape == (2, len(CHEXPERT_OBSERVATIONS))
    assert output.term_probs.shape == (2, len(CHEXPERT_OBSERVATIONS))
    assert output.topk_indices.shape == (2, 3)
    assert len(output.topk_terms) == 2
    assert len(output.topk_terms[0]) == 3


def test_semantic_embedding_rejects_bad_shapes():
    module = SemanticEmbedding(visual_dim=16, hidden_dim=8, term_dim=8, top_k=3)

    with pytest.raises(ValueError, match="Expected visual_features"):
        module(torch.randn(16, 4, 5))

    with pytest.raises(ValueError, match="Expected visual_dim"):
        module(torch.randn(1, 15, 4, 5))


def test_semantic_embedding_validates_top_k():
    with pytest.raises(ValueError, match="top_k"):
        SemanticEmbedding(visual_dim=16, hidden_dim=8, term_dim=8, top_k=0)

    with pytest.raises(ValueError, match="cannot exceed"):
        SemanticEmbedding(visual_dim=16, hidden_dim=8, term_dim=8, top_k=99)
