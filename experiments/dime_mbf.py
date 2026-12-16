"""DiME + MBF change encoder (ablation).

The cross-attention layers use DiME change tokens as in DiME-TGF; the
outputs of all layers are fused by multi-branch fusion (MBF, see
:mod:`experiments.de_mbf`) instead of TGF.

The attribute names and the order in which parameters are created are kept
from the original implementation, so a fixed seed reproduces the original
initialisation.
"""

import torch
from torch import nn
from torch.nn.init import xavier_uniform_

from experiments.de_mbf import add_position_embedding, add_projections, multi_branch_fusion, project_features
from mosaic_cc.models.dime_tgf import CrossTransformer, resblock


class MCCFormers_diff_as_Q(nn.Module):
    """DiME + MBF change encoder.

    Args:
        feature_dim: Channels of the backbone features (1024 for ResNet-101 ``layer3``).
        dropout: Dropout rate of the cross-attention layers.
        h: Height of the token grid.
        w: Width of the token grid.
        d_model: Token dimension.
        n_head: Number of attention heads.
        n_layers: Number of cross-attention layers and fusion blocks.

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

        self.transformer = nn.ModuleList([
            CrossTransformer(dropout=dropout, d_model=d_model, n_head=n_head, h=h, w=w)
            for _ in range(n_layers)
        ])
        self.resblock = nn.ModuleList([resblock(d_model * 2, d_model * 2) for _ in range(n_layers)])
        self.LN = nn.ModuleList([nn.LayerNorm(d_model * 2) for _ in range(n_layers)])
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
        output1_list = []
        output2_list = []
        for layer in self.transformer:
            output1, output2 = layer(output1, output2)
            output1_list.append(output1)
            output2_list.append(output2)
        return multi_branch_fusion(output1_list, output2_list, self.resblock, self.LN, h, w)
