import torch

from src.models.baseline import BaselineReportGenerator
from src.models.transformer_decoder import TransformerReportDecoder


class TinyEncoder(torch.nn.Module):
    out_channels = 1024

    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Conv2d(3, 1024, kernel_size=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.nn.functional.adaptive_avg_pool2d(images, output_size=(7, 7)))


def test_transformer_decoder_forward_shape_and_memory_tokens():
    decoder = TransformerReportDecoder(
        vocab_size=13,
        visual_dim=1024,
        d_model=32,
        nhead=4,
        num_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        max_length=8,
        pad_id=0,
    )
    visual_features = torch.randn(2, 1024, 7, 7)
    input_ids = torch.tensor([[1, 4, 5, 2], [1, 6, 0, 0]])

    memory = decoder.visual_features_to_memory(visual_features)
    logits = decoder(visual_features, input_ids)

    assert memory.shape == (2, 49, 32)
    assert logits.shape == (2, 4, 13)


def test_transformer_decoder_causal_mask_shape_and_values():
    decoder = TransformerReportDecoder(vocab_size=10, d_model=16, nhead=4, num_layers=1, dim_feedforward=32)
    mask = decoder.create_causal_mask(seq_len=4, device=torch.device("cpu"))

    assert mask.shape == (4, 4)
    assert mask.dtype == torch.bool
    assert mask[0, 1].item() is True
    assert mask[1, 0].item() is False


def test_baseline_forward_and_greedy_generation_shapes():
    model = BaselineReportGenerator(
        vocab_size=17,
        pad_id=0,
        bos_id=1,
        eos_id=2,
        encoder=TinyEncoder(),
        pretrained=False,
        freeze_encoder=False,
        d_model=32,
        nhead=4,
        num_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        max_length=8,
    )
    images = torch.randn(2, 3, 224, 224)
    input_ids = torch.tensor([[1, 4, 5, 2], [1, 7, 8, 0]])

    logits = model(images, input_ids)
    generated = model.generate(images, max_length=6)

    assert logits.shape == (2, 4, 17)
    assert generated.shape[0] == 2
    assert generated.shape[1] <= 6
    assert torch.equal(generated[:, 0], torch.tensor([1, 1]))
    assert torch.equal(generated[:, -1], torch.tensor([2, 2]))
