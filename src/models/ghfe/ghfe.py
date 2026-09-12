from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from src.models.ghfe.graph_embedding import GraphEmbedding, create_graph_embedding
from src.models.ghfe.semantic_embedding import SemanticEmbedding, create_semantic_embedding
from src.models.transformer_decoder import TransformerReportDecoder
from src.models.visual_encoder import DenseNet121VisualEncoder


@dataclass(frozen=True)
class GHFEOutput:
    """Graph-guided hybrid feature output.

    Shapes:
    - vhybrid: [B, projection_dim, H, W]
    - vf: [B, C, H, W]
    - vg: [B, C, H, W] when graph branch is enabled, else None
    - vs: [B, C, H, W] when semantic branch is enabled, else None
    """

    vhybrid: torch.Tensor
    vf: torch.Tensor
    vg: torch.Tensor | None
    vs: torch.Tensor | None


class GHFE(nn.Module):
    """Graph-guided hybrid feature extractor.

    FAZ 12 MVP: concatenate selected visual, graph and semantic features, then
    project them to a M2-friendly channel count for the Transformer decoder.
    """

    def __init__(
        self,
        visual_dim: int = 1024,
        projection_dim: int = 256,
        semantic_embedding: SemanticEmbedding | None = None,
        graph_embedding: GraphEmbedding | None = None,
        use_visual: bool = True,
        use_semantic: bool = True,
        use_graph: bool = True,
    ) -> None:
        super().__init__()
        self.visual_dim = visual_dim
        self.projection_dim = projection_dim
        self.use_visual = use_visual
        self.use_semantic = use_semantic
        self.use_graph = use_graph
        if not any([use_visual, use_semantic, use_graph]):
            raise ValueError("GHFE requires at least one active feature source.")
        if use_semantic and semantic_embedding is None:
            raise ValueError("semantic_embedding is required when use_semantic=True")
        if use_graph and graph_embedding is None:
            raise ValueError("graph_embedding is required when use_graph=True")

        self.semantic_embedding = semantic_embedding
        self.graph_embedding = graph_embedding
        input_channels = visual_dim * sum([use_visual, use_semantic, use_graph])
        self.fusion_projection = nn.Sequential(
            nn.Conv2d(input_channels, projection_dim, kernel_size=1),
            nn.BatchNorm2d(projection_dim),
            nn.ReLU(),
        )

    def forward(self, visual_features: torch.Tensor) -> GHFEOutput:
        if visual_features.ndim != 4:
            raise ValueError(f"Expected visual_features [B, C, H, W], got {tuple(visual_features.shape)}")
        if visual_features.shape[1] != self.visual_dim:
            raise ValueError(f"Expected visual_dim={self.visual_dim}, got channels={visual_features.shape[1]}")

        features = []
        vg = None
        vs = None
        if self.use_visual:
            features.append(visual_features)
        if self.use_graph:
            assert self.graph_embedding is not None
            graph_output = self.graph_embedding(visual_features)
            vg = graph_output.vg
            features.append(vg)
        if self.use_semantic:
            assert self.semantic_embedding is not None
            semantic_output = self.semantic_embedding(visual_features)
            vs = semantic_output.vs
            features.append(vs)

        fused = torch.cat(features, dim=1)
        vhybrid = self.fusion_projection(fused)
        return GHFEOutput(vhybrid=vhybrid, vf=visual_features, vg=vg, vs=vs)


class GHFEReportGenerator(nn.Module):
    """Image -> DenseNet121 -> GHFE -> Transformer decoder -> token logits."""

    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        bos_id: int,
        eos_id: int,
        encoder: DenseNet121VisualEncoder | nn.Module | None = None,
        ghfe: GHFE | None = None,
        pretrained: bool = True,
        freeze_encoder: bool = True,
        visual_dim: int = 1024,
        projection_dim: int = 256,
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
        self.ghfe = ghfe if ghfe is not None else create_ghfe(
            visual_dim=visual_dim,
            projection_dim=projection_dim,
            dropout=dropout,
        )
        self.decoder = TransformerReportDecoder(
            vocab_size=vocab_size,
            visual_dim=projection_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_length=max_length,
            pad_id=pad_id,
        )

    def extract_features(self, images: torch.Tensor) -> GHFEOutput:
        visual_features = self.encoder(images)
        return self.ghfe(visual_features)

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        ghfe_output = self.extract_features(images)
        return self.decoder(visual_features=ghfe_output.vhybrid, input_ids=input_ids)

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

        ghfe_output = self.extract_features(images)
        generated = torch.full(
            (images.shape[0], 1),
            fill_value=self.bos_id,
            dtype=torch.long,
            device=images.device,
        )
        finished = torch.zeros(images.shape[0], dtype=torch.bool, device=images.device)
        for _ in range(effective_max_length - 1):
            logits = self.decoder(visual_features=ghfe_output.vhybrid, input_ids=generated)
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


def create_ghfe(
    visual_dim: int = 1024,
    projection_dim: int = 256,
    graph_tensor_path: Path | str = Path("data/processed/disease_graph.pt"),
    semantic_top_k: int = 3,
    graph_hidden_dim: int = 128,
    dropout: float = 0.1,
    use_visual: bool = True,
    use_semantic: bool = True,
    use_graph: bool = True,
) -> GHFE:
    semantic_embedding = create_semantic_embedding(
        visual_dim=visual_dim,
        hidden_dim=projection_dim,
        term_dim=projection_dim,
        top_k=semantic_top_k,
        dropout=dropout,
    ) if use_semantic else None
    graph_embedding = create_graph_embedding(
        graph_tensor_path=graph_tensor_path,
        visual_dim=visual_dim,
        node_feature_dim=graph_hidden_dim,
        hidden_dim=graph_hidden_dim,
        dropout=dropout,
    ) if use_graph else None
    return GHFE(
        visual_dim=visual_dim,
        projection_dim=projection_dim,
        semantic_embedding=semantic_embedding,
        graph_embedding=graph_embedding,
        use_visual=use_visual,
        use_semantic=use_semantic,
        use_graph=use_graph,
    )


def create_ghfe_model(
    vocab_size: int,
    pad_id: int,
    bos_id: int,
    eos_id: int,
    graph_tensor_path: Path | str = Path("data/processed/disease_graph.pt"),
    pretrained: bool = True,
    freeze_encoder: bool = True,
    visual_dim: int = 1024,
    projection_dim: int = 256,
    semantic_top_k: int = 3,
    graph_hidden_dim: int = 128,
    use_visual: bool = True,
    use_semantic: bool = True,
    use_graph: bool = True,
    d_model: int = 256,
    nhead: int = 4,
    num_layers: int = 2,
    dim_feedforward: int = 512,
    dropout: float = 0.1,
    max_length: int = 80,
) -> GHFEReportGenerator:
    ghfe = create_ghfe(
        visual_dim=visual_dim,
        projection_dim=projection_dim,
        graph_tensor_path=graph_tensor_path,
        semantic_top_k=semantic_top_k,
        graph_hidden_dim=graph_hidden_dim,
        dropout=dropout,
        use_visual=use_visual,
        use_semantic=use_semantic,
        use_graph=use_graph,
    )
    return GHFEReportGenerator(
        vocab_size=vocab_size,
        pad_id=pad_id,
        bos_id=bos_id,
        eos_id=eos_id,
        ghfe=ghfe,
        pretrained=pretrained,
        freeze_encoder=freeze_encoder,
        visual_dim=visual_dim,
        projection_dim=projection_dim,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        max_length=max_length,
    )
