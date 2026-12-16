"""DiME-TGF change encoder.

Direction-Magnitude Encoding (DiME) splits the temporal difference of the
bitemporal tokens into a unit direction and an L2 magnitude, projects both and
recombines them with a learned per-dimension gate into change tokens. The
change tokens serve as keys and values of a cross-attention stack. Temporal
Gated Fusion (TGF) then fuses the two attended streams token by token into the
memory that the caption decoder attends to.

The attribute names and the order in which parameters are created are kept
from the original implementation, so released checkpoints load directly and a
fixed seed reproduces the original initialisation.
"""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.init import xavier_uniform_


class TemporalGatedFusion(nn.Module):
    """Token-wise gated fusion of the before and after streams.

    Args:
        d_model: Token dimension.
        hidden_ratio: Width of the gate MLP relative to ``4 * d_model`` input.
    """

    def __init__(self, d_model: int = 512, hidden_ratio: float = 1.0):
        super().__init__()
        hidden = int(d_model * hidden_ratio)
        self.gate_mlp = nn.Sequential(
            nn.Linear(4 * d_model, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )
        self.diff_proj = nn.Linear(d_model, d_model)

    def forward(self, o1: torch.Tensor, o2: torch.Tensor):
        """Fuses two token sequences.

        Args:
            o1: Before tokens, shape ``(S, B, d)``.
            o2: After tokens, shape ``(S, B, d)``.

        Returns:
            A tuple ``(fused, diff_p, gate)`` with shapes ``(S, B, d)``,
            ``(S, B, d)`` and ``(S, B, 1)``.
        """
        diff = o2 - o1
        prod = o1 * o2
        gate_in = torch.cat([o1, o2, diff, prod], dim=-1)
        gate = torch.sigmoid(self.gate_mlp(gate_in))
        fused = gate * o2 + (1.0 - gate) * o1
        diff_p = self.diff_proj(diff)
        return fused, diff_p, gate


class CrossTransformer(nn.Module):
    """Cross-attention layer whose keys and values are DiME change tokens.

    Args:
        dropout: Dropout rate.
        d_model: Token dimension.
        n_head: Number of attention heads.
        h: Height of the token grid.
        w: Width of the token grid.
    """

    def __init__(self, dropout: float, d_model: int = 512, n_head: int = 4, h: int = 15, w: int = 15):
        super().__init__()
        self.d_model = d_model
        self.h = h
        self.w = w

        self.attention = nn.MultiheadAttention(d_model, n_head, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = nn.ReLU()
        self.linear1 = nn.Linear(d_model, d_model * 4)
        self.linear2 = nn.Linear(d_model * 4, d_model)

        self.dir_proj = nn.Linear(d_model, d_model)
        self.mag_proj = nn.Linear(1, d_model)
        self.gate_proj = nn.Linear(2 * d_model, d_model)
        self.gate_act = nn.Sigmoid()

    def _build_change_tokens(self, input1: torch.Tensor, input2: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Computes DiME change tokens.

        Args:
            input1: Before tokens, shape ``(S, B, d)``.
            input2: After tokens, shape ``(S, B, d)``.
            eps: Stabiliser added to the magnitude before normalisation.

        Returns:
            Change tokens of shape ``(S, B, d)``.
        """
        delta = input2 - input1
        mag = torch.norm(delta, dim=-1, keepdim=True)
        dir_vec = delta / (mag + eps)
        dir_feat = self.dir_proj(dir_vec)
        mag_feat = self.mag_proj(mag)
        gate = self.gate_act(self.gate_proj(torch.cat([dir_feat, mag_feat], dim=-1)))
        return gate * dir_feat + (1.0 - gate) * mag_feat

    def forward(self, input1: torch.Tensor, input2: torch.Tensor):
        """Attends both streams to the shared change tokens.

        Args:
            input1: Before tokens, shape ``(S, B, d)``.
            input2: After tokens, shape ``(S, B, d)``.

        Returns:
            The updated before and after tokens.
        """
        change_tokens = self._build_change_tokens(input1, input2)
        output_1 = self.cross(input1, change_tokens)
        output_2 = self.cross(input2, change_tokens)
        return output_1, output_2

    def cross(self, input: torch.Tensor, change_tokens: torch.Tensor) -> torch.Tensor:
        """Applies cross-attention, residual connections and the feed-forward block.

        Args:
            input: Query tokens, shape ``(S, B, d)``.
            change_tokens: Key and value tokens, shape ``(S, B, d)``.

        Returns:
            Tokens of shape ``(S, B, d)``.
        """
        attn_output, _ = self.attention(input, change_tokens, change_tokens)
        x = input + self.dropout1(attn_output)
        x = self.norm1(x)
        ff_output = self.linear2(self.dropout2(self.activation(self.linear1(x))))
        x = x + self.dropout3(ff_output)
        return self.norm2(x)


class resblock(nn.Module):
    """Bottleneck residual block applied to the fused token grid.

    Args:
        inchannel: Input channels.
        outchannel: Output channels; must equal ``inchannel``.
        stride: Unused; kept for checkpoint compatibility.
        shortcut: Unused; kept for checkpoint compatibility.
    """

    def __init__(self, inchannel: int, outchannel: int, stride: int = 1, shortcut=None):
        super().__init__()
        self.left = nn.Sequential(
            nn.Conv2d(inchannel, int(outchannel / 2), kernel_size=1),
            nn.BatchNorm2d(int(outchannel / 2)),
            nn.ReLU(inplace=True),
            nn.Conv2d(int(outchannel / 2), int(outchannel / 2), kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(int(outchannel / 2)),
            nn.ReLU(inplace=True),
            nn.Conv2d(int(outchannel / 2), outchannel, kernel_size=1),
            nn.BatchNorm2d(outchannel),
        )
        self.right = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns ``relu(left(x) + x)``."""
        out = self.left(x)
        out += x
        return F.relu(out)


class MCCFormers_diff_as_Q(nn.Module):
    """DiME-TGF change encoder.

    Args:
        feature_dim: Channels of the backbone features (1024 for ResNet-101 ``layer3``).
        dropout: Dropout rate of the cross-attention layers.
        h: Height of the token grid.
        w: Width of the token grid.
        d_model: Token dimension.
        n_head: Number of attention heads.
        n_layers: Number of cross-attention layers.

    ``embedding_1D`` and ``projection2``-``projection4`` are not used in the
    forward pass. They are kept because they are part of the released
    checkpoints and of the seeded parameter initialisation.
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

        self.projection = nn.Conv2d(feature_dim, d_model, kernel_size=1)
        self.projection2 = nn.Conv2d(768, d_model, kernel_size=1)
        self.projection3 = nn.Conv2d(512, d_model, kernel_size=1)
        self.projection4 = nn.Conv2d(256, d_model, kernel_size=1)

        self.transformer = nn.ModuleList([
            CrossTransformer(dropout=dropout, d_model=d_model, n_head=n_head, h=h, w=w)
            for _ in range(n_layers)
        ])
        self.resblock = resblock(d_model * 2, d_model * 2)
        self.LN = nn.LayerNorm(d_model * 2)
        self.temporal_fusion = TemporalGatedFusion(d_model=d_model, hidden_ratio=1.0)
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
        batch = img_feat1.size(0)
        feature_dim = img_feat1.size(1)
        w, h = img_feat1.size(2), img_feat1.size(3)
        device = img_feat1.device

        if feature_dim == 1024:
            img_feat1 = self.projection(img_feat1)
            img_feat2 = self.projection(img_feat2)
        if feature_dim == 768:
            img_feat1 = self.projection2(img_feat1)
            img_feat2 = self.projection2(img_feat2)
        if feature_dim == 512:
            img_feat1 = self.projection3(img_feat1)
            img_feat2 = self.projection3(img_feat2)
        if feature_dim == 256:
            img_feat1 = self.projection4(img_feat1)
            img_feat2 = self.projection4(img_feat2)

        embed_w = self.w_embedding(torch.arange(w, device=device))
        embed_h = self.h_embedding(torch.arange(h, device=device))
        position_embedding = torch.cat([embed_w.unsqueeze(0).repeat(h, 1, 1),
                                        embed_h.unsqueeze(1).repeat(1, w, 1)], dim=-1)
        position_embedding = position_embedding.permute(2, 0, 1).unsqueeze(0).repeat(batch, 1, 1, 1)

        img_feat1 = img_feat1 + position_embedding
        img_feat2 = img_feat2 + position_embedding

        output1 = img_feat1.view(batch, self.d_model, -1).permute(2, 0, 1)
        output2 = img_feat2.view(batch, self.d_model, -1).permute(2, 0, 1)
        for layer in self.transformer:
            output1, output2 = layer(output1, output2)

        fused, diff_p, _ = self.temporal_fusion(output1, output2)
        tokens = torch.cat([fused, diff_p], dim=-1)

        _, batch, _ = tokens.size()
        grid = tokens.permute(1, 2, 0).contiguous().view(batch, 2 * self.d_model, self.h, self.w)
        grid = self.resblock(grid)
        output = grid.view(batch, 2 * self.d_model, -1).permute(2, 0, 1).contiguous()
        return self.LN(output)
