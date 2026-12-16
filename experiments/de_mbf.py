"""Difference encoding (DE) and multi-branch fusion (MBF) from RSICCformer.

DE uses the raw difference of the bitemporal tokens as key and value of each
cross-attention layer; MBF fuses the outputs of all layers with a stack of
residual blocks. Together they form the change encoder of the SAR & MS Joint
Encoder, MS Only and SAR Only rows of the paper. The DE + TGF and DiME + MBF
ablations import the DE layer and the MBF fusion from this module.

Adapted from RSICCformer: C. Liu, R. Zhao, H. Chen, Z. Zou and Z. Shi, "Remote
Sensing Image Change Captioning With Dual-Branch Transformers: A New Method and
a Large Scale Dataset", IEEE TGRS, 2022; code at
https://github.com/Chen-Yang-Liu/RSICC.

The attribute names and the order in which parameters are created are kept
from the original implementation, so a fixed seed reproduces the original
initialisation.
"""

from typing import List

import torch
from torch import nn
from torch.nn.init import xavier_uniform_

from mosaic_cc.models.dime_tgf import resblock


class CrossTransformer(nn.Module):
    """Cross-attention layer whose keys and values are the feature difference.

    Args:
        dropout: Dropout rate.
        d_model: Token dimension.
        n_head: Number of attention heads.
    """

    def __init__(self, dropout: float, d_model: int = 512, n_head: int = 4):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, n_head, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = nn.ReLU()
        self.linear1 = nn.Linear(d_model, d_model * 4)
        self.linear2 = nn.Linear(d_model * 4, d_model)

    def forward(self, input1: torch.Tensor, input2: torch.Tensor):
        """Attends both streams to their difference.

        Args:
            input1: Before tokens, shape ``(S, B, d)``.
            input2: After tokens, shape ``(S, B, d)``.

        Returns:
            The updated before and after tokens.
        """
        dif = input2 - input1
        return self.cross(input1, dif), self.cross(input2, dif)

    def cross(self, input: torch.Tensor, dif: torch.Tensor) -> torch.Tensor:
        """Applies cross-attention, residual connections and the feed-forward block.

        Args:
            input: Query tokens, shape ``(S, B, d)``.
            dif: Key and value tokens, shape ``(S, B, d)``.

        Returns:
            Tokens of shape ``(S, B, d)``.
        """
        attn_output, _ = self.attention(input, dif, dif)
        output = input + self.dropout1(attn_output)
        output = self.norm1(output)
        ff_output = self.linear2(self.dropout2(self.activation(self.linear1(output))))
        output = output + self.dropout3(ff_output)
        return self.norm2(output)


def multi_branch_fusion(outputs1: List[torch.Tensor], outputs2: List[torch.Tensor], blocks: nn.ModuleList,
                        norms: nn.ModuleList, h: int, w: int) -> torch.Tensor:
    """Fuses the outputs of all cross-attention layers (MBF).

    The before and after tokens of layer ``i`` are concatenated, added to the
    running fusion, passed through residual block ``i`` on the ``h x w`` grid
    and normalised by ``norms[i]``.

    Args:
        outputs1: Before tokens of every layer, each of shape ``(h * w, B, d)``.
        outputs2: After tokens of every layer, each of shape ``(h * w, B, d)``.
        blocks: One residual block per layer.
        norms: One layer norm per layer.
        h: Height of the token grid.
        w: Width of the token grid.

    Returns:
        Decoder memory of shape ``(h * w, B, 2 * d)``.
    """
    batch, channels = outputs1[0].size(1), 2 * outputs1[0].size(2)
    output = torch.zeros((h * w, batch, channels), device=outputs1[0].device)
    for i, block in enumerate(blocks):
        output = output + torch.cat([outputs1[i], outputs2[i]], dim=-1)
        output = output.permute(1, 2, 0).view(batch, channels, h, w)
        output = block(output)
        output = output.view(batch, channels, -1).permute(2, 0, 1)
        output = norms[i](output)
    return output


def add_position_embedding(encoder: nn.Module, img_feat1: torch.Tensor, img_feat2: torch.Tensor):
    """Adds the learned 2D position embedding of ``encoder`` and flattens both feature maps into tokens.

    Args:
        encoder: Module with ``w_embedding``, ``h_embedding`` and ``d_model``.
        img_feat1: Projected before features, shape ``(B, d, h, w)``.
        img_feat2: Projected after features, shape ``(B, d, h, w)``.

    Returns:
        Before and after tokens, each of shape ``(h * w, B, d)``.
    """
    batch, _, h, w = img_feat1.shape
    device = img_feat1.device
    embed_w = encoder.w_embedding(torch.arange(w, device=device))
    embed_h = encoder.h_embedding(torch.arange(h, device=device))
    position_embedding = torch.cat([embed_w.unsqueeze(0).repeat(h, 1, 1),
                                    embed_h.unsqueeze(1).repeat(1, w, 1)], dim=-1)
    position_embedding = position_embedding.permute(2, 0, 1).unsqueeze(0).repeat(batch, 1, 1, 1)
    tokens1 = (img_feat1 + position_embedding).view(batch, encoder.d_model, -1).permute(2, 0, 1)
    tokens2 = (img_feat2 + position_embedding).view(batch, encoder.d_model, -1).permute(2, 0, 1)
    return tokens1, tokens2


def project_features(encoder: nn.Module, img_feat1: torch.Tensor, img_feat2: torch.Tensor):
    """Projects both backbone feature maps to ``d_model`` channels.

    The 12-band encoders select ``projection`` to ``projection4`` by the number
    of input channels; the single-sensor encoders have one ``input_proj``.
    """
    if hasattr(encoder, "input_proj"):
        return encoder.input_proj(img_feat1), encoder.input_proj(img_feat2)
    layer = {1024: encoder.projection, 768: encoder.projection2, 512: encoder.projection3,
             256: encoder.projection4}[img_feat1.size(1)]
    return layer(img_feat1), layer(img_feat2)


def add_projections(encoder: nn.Module, feature_dim: int, d_model: int, single_projection: bool) -> None:
    """Creates the input projections of a change encoder in the original order.

    Args:
        encoder: Module that receives the projection layers.
        feature_dim: Channels of the backbone features.
        d_model: Token dimension.
        single_projection: ``True`` for the single-sensor layout with one
            ``input_proj``; ``False`` for the 12-band layout with
            ``projection`` to ``projection4`` (only ``projection`` is used
            with ResNet-101 ``layer3`` features).
    """
    if single_projection:
        encoder.input_proj = nn.Conv2d(feature_dim, d_model, kernel_size=1)
    else:
        encoder.projection = nn.Conv2d(feature_dim, d_model, kernel_size=1)
        encoder.projection2 = nn.Conv2d(768, d_model, kernel_size=1)
        encoder.projection3 = nn.Conv2d(512, d_model, kernel_size=1)
        encoder.projection4 = nn.Conv2d(256, d_model, kernel_size=1)


class MCCFormers_diff_as_Q(nn.Module):
    """DE + MBF change encoder.

    Args:
        feature_dim: Channels of the backbone features (1024 for ResNet-101 ``layer3``).
        dropout: Dropout rate of the cross-attention layers.
        h: Height of the token grid.
        w: Width of the token grid.
        d_model: Token dimension.
        n_head: Number of attention heads.
        n_layers: Number of cross-attention layers and fusion blocks.
        single_projection: Projection layout, see :func:`add_projections`:
            ``False`` for the SAR & MS Joint Encoder, ``True`` for MS Only and
            SAR Only.

    ``embedding_1D`` and the unused projections are not part of the forward
    pass. They are kept because they are part of the seeded parameter
    initialisation of the original runs.
    """

    def __init__(self, feature_dim: int, dropout: float, h: int, w: int, d_model: int = 512,
                 n_head: int = 4, n_layers: int = 3, single_projection: bool = False):
        super().__init__()
        self.d_model = d_model
        self.h = h
        self.w = w
        self.n_layers = n_layers

        self.w_embedding = nn.Embedding(w, int(d_model / 2))
        self.h_embedding = nn.Embedding(h, int(d_model / 2))
        self.embedding_1D = nn.Embedding(h * w, int(d_model))
        add_projections(self, feature_dim, d_model, single_projection)

        self.transformer = nn.ModuleList([CrossTransformer(dropout, d_model, n_head) for _ in range(n_layers)])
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
