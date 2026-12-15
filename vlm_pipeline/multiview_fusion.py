"""
Multi-View Cross-Attention Fusion Module for Dual-View Chest X-Rays.
Fuses Frontal (PA/AP) and Lateral ViT visual tokens into a unified, view-aware clinical representation.
Anchored on Frontal view with Lateral depth/retrocardiac enrichment.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class MultiViewFusion(nn.Module):
    """
    Cross-View Attention Fusion Module.
    Combines Frontal and Lateral ViT visual patch tokens [B, N, D] into an enriched token sequence.
    Preserves token length N=577 so downstream ViT-GHFE and BLIP text decoder remain fully compatible.
    """
    def __init__(
        self,
        dim: int = 768,
        num_heads: int = 8,
        dropout: float = 0.1,
        ffn_expansion: int = 2,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim, "dim must be divisible by num_heads"

        # 1. Learnable View Embeddings (Differentiates Frontal vs Lateral perspective)
        self.view_embed_frontal = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.view_embed_lateral = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        # 2. Multi-Head Cross-Attention (Query = Frontal, Key/Value = Lateral)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # 3. Feed-Forward Network
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ffn_expansion, dim),
            nn.Dropout(dropout)
        )

        # 4. Residual Gate (Initialized to 1.0 for full multi-view information and gradient flow)
        self.gate = nn.Parameter(torch.ones(1))

    def forward(
        self,
        tokens_frontal: torch.Tensor,
        tokens_lateral: Optional[torch.Tensor] = None,
        has_dual_view: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            tokens_frontal: [B, N, D] Frontal ViT patch tokens.
            tokens_lateral: [B, N, D] Lateral ViT patch tokens (optional).
            has_dual_view: [B] Boolean tensor indicating whether sample has true lateral view.
        Returns:
            fused_tokens: [B, N, D] Multi-view enriched visual tokens.
        """
        B, N, D = tokens_frontal.shape

        # If no lateral tokens provided or identical fallback, return frontal with zero-cost
        if tokens_lateral is None:
            return tokens_frontal

        # Add view embeddings
        q = self.norm_q(tokens_frontal + self.view_embed_frontal)
        k = self.norm_kv(tokens_lateral + self.view_embed_lateral)
        v = k

        # Cross-Attention: Frontal queries lateral view for complementary findings
        attn_out, _ = self.cross_attn(query=q, key=k, value=v)

        # FFN processing
        res = attn_out
        ffn_out = self.ffn(self.norm_ffn(res))

        # Gated fusion
        fusion_delta = self.gate * ffn_out

        # Mask out lateral contribution for studies that only have single-view
        if has_dual_view is not None:
            # has_dual_view: [B] -> [B, 1, 1]
            mask = has_dual_view.view(B, 1, 1).to(dtype=tokens_frontal.dtype, device=tokens_frontal.device)
            fusion_delta = fusion_delta * mask

        fused = tokens_frontal + fusion_delta
        return fused
