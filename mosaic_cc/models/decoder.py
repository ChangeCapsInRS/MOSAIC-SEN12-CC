"""Transformer caption decoder shared by all model variants."""

import math
from typing import Optional

import torch
from torch import Tensor, nn


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding for sequence-first tensors.

    Args:
        d_model: Embedding dimension.
        dropout: Dropout applied after adding the encoding.
        max_len: Longest supported sequence.

    ``embedding_1D`` is not used in the forward pass. It is kept because it is
    part of the released checkpoints and of the seeded parameter
    initialisation.
    """

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer("pe", pe)
        self.embedding_1D = nn.Embedding(52, int(d_model))

    def forward(self, x: Tensor) -> Tensor:
        """Adds the encoding to ``x`` of shape ``(length, batch, d_model)``."""
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


class Mesh_TransformerDecoderLayer(nn.Module):
    """Decoder layer: masked self-attention, cross-attention and feed-forward.

    Args:
        d_model: Model dimension.
        nhead: Number of attention heads.
        dim_feedforward: Hidden size of the feed-forward block.
        dropout: Dropout rate.
        layer_norm_eps: Epsilon of the layer normalisations.
        batch_first: Unused; inputs are sequence-first.
        norm_first: Unused; normalisation is applied after each block.
        device: Unused.
        dtype: Unused.

    ``self_attn2``, ``multihead_attn``, ``multihead_attn3``, ``fc_alpha1``-
    ``fc_alpha3`` and ``dropout5`` are not used in the forward pass. They are
    kept because they are part of the released checkpoints and of the seeded
    parameter initialisation.
    """

    __constants__ = ["batch_first", "norm_first"]

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1,
                 layer_norm_eps: float = 1e-5, batch_first: bool = False, norm_first: bool = False,
                 device=None, dtype=None) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.self_attn2 = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(int(d_model), nhead, dropout=dropout)
        self.multihead_attn2 = nn.MultiheadAttention(d_model, int(nhead), dropout=dropout)
        self.multihead_attn3 = nn.MultiheadAttention(int(d_model), int(nhead), dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm_first = norm_first
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm3 = nn.LayerNorm(d_model, eps=layer_norm_eps)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.dropout4 = nn.Dropout(dropout)
        self.dropout5 = nn.Dropout(dropout)

        self.activation = nn.ReLU()
        self.activation2 = nn.Softmax(dim=-1)

        self.fc_alpha1 = nn.Linear(d_model + d_model, d_model)
        self.fc_alpha2 = nn.Linear(d_model + d_model, d_model)
        self.fc_alpha3 = nn.Linear(d_model + d_model, d_model)
        self.init_weights()

    def init_weights(self) -> None:
        """Initialises the unused gating projections as in the original model."""
        nn.init.xavier_uniform_(self.fc_alpha1.weight)
        nn.init.xavier_uniform_(self.fc_alpha2.weight)
        nn.init.xavier_uniform_(self.fc_alpha3.weight)
        nn.init.constant_(self.fc_alpha1.bias, 0)
        nn.init.constant_(self.fc_alpha2.bias, 0)
        nn.init.constant_(self.fc_alpha3.bias, 0)

    def forward(self, tgt: Tensor, memory: Tensor, tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None, tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None, **kwargs) -> Tensor:
        """Runs one decoder layer.

        Args:
            tgt: Target embeddings, shape ``(length, batch, d_model)``.
            memory: Encoder memory, shape ``(S, batch, d_model)``.
            tgt_mask: Causal attention mask.
            memory_mask: Optional memory attention mask.
            tgt_key_padding_mask: Optional target padding mask.
            memory_key_padding_mask: Optional memory padding mask.
            **kwargs: Ignored; accepted for ``nn.TransformerDecoder`` compatibility.

        Returns:
            Tensor of shape ``(length, batch, d_model)``.
        """
        self_att_tgt = self.norm1(tgt + self._sa_block(tgt, tgt_mask, tgt_key_padding_mask))
        enc_att, _ = self._mha_block2(self_att_tgt, memory, memory_mask, memory_key_padding_mask)
        x = self.norm2(self_att_tgt + enc_att)
        return self.norm3(x + self._ff_block(x))

    def _sa_block(self, x: Tensor, attn_mask: Optional[Tensor], key_padding_mask: Optional[Tensor]) -> Tensor:
        """Masked self-attention block."""
        x = self.self_attn(x, x, x, attn_mask=attn_mask, key_padding_mask=key_padding_mask,
                           need_weights=False)[0]
        return self.dropout1(x)

    def _mha_block2(self, x: Tensor, mem: Tensor, attn_mask: Optional[Tensor],
                    key_padding_mask: Optional[Tensor]):
        """Cross-attention block over the encoder memory."""
        x, att_weight = self.multihead_attn2(x, mem, mem, attn_mask=attn_mask,
                                             key_padding_mask=key_padding_mask, need_weights=True)
        return self.dropout3(x), att_weight

    def _ff_block(self, x: Tensor) -> Tensor:
        """Position-wise feed-forward block."""
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout4(x)


class DecoderTransformer(nn.Module):
    """Transformer decoder that predicts the next caption token.

    Args:
        feature_dim: Model dimension; equals the encoder memory dimension.
        vocab_size: Size of the word map.
        n_head: Number of attention heads.
        n_layers: Number of decoder layers.
        dropout: Dropout rate.
    """

    def __init__(self, feature_dim: int, vocab_size: int, n_head: int, n_layers: int, dropout: float):
        super().__init__()
        self.feature_dim = feature_dim
        self.embed_dim = feature_dim
        self.vocab_size = vocab_size
        self.dropout = dropout

        self.vocab_embedding = nn.Embedding(vocab_size, self.embed_dim)
        decoder_layer = Mesh_TransformerDecoderLayer(feature_dim, n_head, dim_feedforward=feature_dim * 4,
                                                     dropout=self.dropout)
        self.transformer = nn.TransformerDecoder(decoder_layer, n_layers)
        self.position_encoding = PositionalEncoding(feature_dim)
        self.wdc = nn.Linear(feature_dim, vocab_size)
        self.dropout = nn.Dropout(p=self.dropout)
        self.init_weights()

    def init_weights(self) -> None:
        """Initialises the word embedding and output projection uniformly."""
        self.vocab_embedding.weight.data.uniform_(-0.1, 0.1)
        self.wdc.bias.data.fill_(0)
        self.wdc.weight.data.uniform_(-0.1, 0.1)

    def forward(self, memory: Tensor, encoded_captions: Tensor, caption_lengths: Tensor):
        """Computes teacher-forced token scores.

        Args:
            memory: Encoder memory, shape ``(S, batch, feature_dim)``.
            encoded_captions: Token ids, shape ``(batch, length)``.
            caption_lengths: Caption lengths, shape ``(batch, 1)``.

        Returns:
            A tuple ``(scores, sorted_captions, decode_lengths, sort_ind)``
            where the batch is sorted by decreasing caption length.
        """
        tgt = encoded_captions.permute(1, 0)
        tgt_length = tgt.size(0)
        mask = (torch.triu(torch.ones(tgt_length, tgt_length)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float("-inf")).masked_fill(mask == 1, float(0.0))
        mask = mask.to(memory.device)

        tgt_embedding = self.position_encoding(self.vocab_embedding(tgt))
        pred = self.transformer(tgt_embedding, memory, tgt_mask=mask)
        pred = self.wdc(self.dropout(pred))
        pred = pred.permute(1, 0, 2)

        caption_lengths, sort_ind = caption_lengths.squeeze(1).sort(dim=0, descending=True)
        encoded_captions = encoded_captions[sort_ind]
        pred = pred[sort_ind]
        decode_lengths = (caption_lengths - 1).tolist()
        return pred, encoded_captions, decode_lengths, sort_ind
