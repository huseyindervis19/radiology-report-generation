import pytest
import torch

from src.metrics.clinical import CHEXPERT_OBSERVATIONS
from src.models.ghfe.ghfe import GHFE, GHFEReportGenerator
from src.models.ghfe.graph_embedding import GraphEmbedding
from src.models.ghfe.semantic_embedding import SemanticEmbedding


class TinyEncoder(torch.nn.Module):
    def __init__(self, out_channels: int = 16) -> None:
        super().__init__()
        self.proj = torch.nn.Conv2d(3, out_channels, kernel_size=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.nn.functional.adaptive_avg_pool2d(images, output_size=(4, 5)))


def make_semantic(visual_dim: int = 16) -> SemanticEmbedding:
    return SemanticEmbedding(visual_dim=visual_dim, hidden_dim=8, term_dim=8, top_k=3, dropout=0.0)


def make_graph(visual_dim: int = 16) -> GraphEmbedding:
    adjacency = torch.eye(len(CHEXPERT_OBSERVATIONS))
    adjacency[1, 2] = 0.25
    adjacency[2, 1] = 0.25
    return GraphEmbedding(
        adjacency=adjacency,
        node_names=CHEXPERT_OBSERVATIONS,
        visual_dim=visual_dim,
        node_feature_dim=8,
        hidden_dim=8,
        dropout=0.0,
    )


@pytest.mark.parametrize(
    "use_visual,use_graph,use_semantic",
    [
        (True, False, False),
        (True, False, True),
        (True, True, False),
        (True, True, True),
    ],
)
def test_ghfe_forward_variants(use_visual: bool, use_graph: bool, use_semantic: bool):
    module = GHFE(
        visual_dim=16,
        projection_dim=8,
        semantic_embedding=make_semantic() if use_semantic else None,
        graph_embedding=make_graph() if use_graph else None,
        use_visual=use_visual,
        use_graph=use_graph,
        use_semantic=use_semantic,
    )
    module.eval()
    vf = torch.randn(2, 16, 4, 5)

    with torch.no_grad():
        output = module(vf)

    assert output.vhybrid.shape == (2, 8, 4, 5)
    assert output.vf.shape == vf.shape
    assert (output.vg is not None) is use_graph
    assert (output.vs is not None) is use_semantic


def test_ghfe_rejects_invalid_configuration_and_shapes():
    with pytest.raises(ValueError, match="at least one"):
        GHFE(visual_dim=16, projection_dim=8, use_visual=False, use_graph=False, use_semantic=False)

    with pytest.raises(ValueError, match="semantic_embedding"):
        GHFE(visual_dim=16, projection_dim=8, use_visual=True, use_graph=False, use_semantic=True)

    with pytest.raises(ValueError, match="graph_embedding"):
        GHFE(visual_dim=16, projection_dim=8, use_visual=True, use_graph=True, use_semantic=False)

    module = GHFE(visual_dim=16, projection_dim=8, use_visual=True, use_graph=False, use_semantic=False)
    with pytest.raises(ValueError, match="Expected visual_features"):
        module(torch.randn(16, 4, 5))
    with pytest.raises(ValueError, match="Expected visual_dim"):
        module(torch.randn(1, 15, 4, 5))


def test_ghfe_report_generator_forward_and_generation_shapes():
    ghfe = GHFE(
        visual_dim=16,
        projection_dim=8,
        semantic_embedding=make_semantic(),
        graph_embedding=make_graph(),
        use_visual=True,
        use_graph=True,
        use_semantic=True,
    )
    model = GHFEReportGenerator(
        vocab_size=17,
        pad_id=0,
        bos_id=1,
        eos_id=2,
        encoder=TinyEncoder(out_channels=16),
        ghfe=ghfe,
        pretrained=False,
        freeze_encoder=False,
        visual_dim=16,
        projection_dim=8,
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        max_length=8,
    )
    images = torch.randn(2, 3, 224, 224)
    input_ids = torch.tensor([[1, 4, 5, 2], [1, 7, 8, 0]])

    logits = model(images, input_ids)
    features = model.extract_features(images)
    generated = model.generate(images, max_length=6)

    assert features.vhybrid.shape == (2, 8, 4, 5)
    assert logits.shape == (2, 4, 17)
    assert generated.shape[0] == 2
    assert generated.shape[1] <= 6
    assert torch.equal(generated[:, 0], torch.tensor([1, 1]))
    assert torch.equal(generated[:, -1], torch.tensor([2, 2]))
