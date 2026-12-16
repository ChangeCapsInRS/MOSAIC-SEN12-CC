"""DE + TGF change encoder (ablation).

The cross-attention layers use difference encoding (DE, see
:mod:`experiments.de_mbf`) instead of DiME; the attended streams of the last
layer are fused by Temporal Gated Fusion (TGF) as in DiME-TGF.

The attribute names and the order in which parameters are created are kept
from the original implementation, so a fixed seed reproduces the original
initialisation.
"""

import torch
from torch import nn
from torch.nn.init import xavier_uniform_

from experiments.de_mbf import CrossTransformer, add_position_embedding, add_projections, project_features
from mosaic_cc.models.dime_tgf import TemporalGatedFusion, resblock


class MCCFormers_diff_as_Q(nn.Module):
    """DE + TGF change encoder.

    Args:
        feature_dim: Channels of the backbone features (1024 for ResNet-101 ``layer3``).
        dropout: Dropout rate of the cross-attention layers.
        h: Height of the token grid.
        w: Width of the token grid.
        d_model: Token dimension.
        n_head: Number of attention heads.
        n_layers: Number of cross-attention layers.

    ``embedding_1D`` and ``projection2``-``projection4`` are not used in the
    forward pass. They are kept because they are part of the seeded parameter
    initialisation of the original runs.
    """

    def __init__(self, feature_dim: int, dropout: float, h: int, w: int, d_model: int = 512,
                 n_head: int = 4, n_layers: int = 3):
        super().__init__()
        self.d_model = d_model
        self.h = h
        self.w = w
        self.n_layers = n_layers

        self.w_embedding = nn.Embedding(w, int(d_model / 2))
        self.h_embedding = nn.Embedding(h, int(d_model / 2))
        self.embedding_1D = nn.Embedding(h * w, int(d_model))
        add_projections(self, feature_dim, d_model, single_projection=False)

        self.transformer = nn.ModuleList([CrossTransformer(dropout, d_model, n_head) for _ in range(n_layers)])
        self.temporal_fusion = TemporalGatedFusion(d_model=d_model, hidden_ratio=1.0)
        self.resblock_tgf = resblock(d_model * 2, d_model * 2)
        self.LN_tgf = nn.LayerNorm(d_model * 2)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Applies Xavier-uniform initialisation to all weight matrices."""
        for p in self.parameters():
            if p.dim() > 1:
                xavier_uniform_(p)

    def forward(self, img_feat1: torch.Tensor, img_feat2: torch.Tensor) -> torch.Tensor:
        """Encodes a bitemporal feature pair.

        Args:
            img_feat1: Before features, shape ``(B, feature_dim, h, w)``.
            img_feat2: After features, shape ``(B, feature_dim, h, w)``.

        Returns:
            Decoder memory of shape ``(h * w, B, 2 * d_model)``.
        """
        h, w = img_feat1.size(2), img_feat1.size(3)
        output1, output2 = add_position_embedding(self, *project_features(self, img_feat1, img_feat2))
        for layer in self.transformer:
            output1, output2 = layer(output1, output2)

        fused, diff_p, _ = self.temporal_fusion(output1, output2)
        tokens = torch.cat([fused, diff_p], dim=-1)
        batch = tokens.size(1)
        grid = tokens.permute(1, 2, 0).contiguous().view(batch, 2 * self.d_model, h, w)
        grid = self.resblock_tgf(grid)
        output = grid.view(batch, 2 * self.d_model, -1).permute(2, 0, 1).contiguous()
        return self.LN_tgf(output)
