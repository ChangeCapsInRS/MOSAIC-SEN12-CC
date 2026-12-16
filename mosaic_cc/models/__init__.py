"""Model components and the factory that assembles them.

The main model is DiME-TGF on the 12-band MS + SAR input. The change
encoders of the ablations in ``experiments/`` are added with
:func:`register_change_encoder`.
"""

from typing import Callable, Dict

from torch import nn

from . import dime_tgf
from .backbone import BIGEARTHNET_REPOS, MODALITY_CHANNELS, CNN_Encoder
from .decoder import DecoderTransformer

__all__ = ["BIGEARTHNET_REPOS", "CHANGE_ENCODERS", "CNN_Encoder", "DEFAULT_CHANGE_ENCODER", "DecoderTransformer",
           "MODALITY_CHANNELS", "build_change_encoder", "build_decoder", "register_change_encoder"]

#: Change encoder of the released model; also assumed for checkpoints whose config names none.
DEFAULT_CHANGE_ENCODER = "dime_tgf"


def _build_dime_tgf(feature_dim: int, dropout: float, encoded_image_size: int, n_heads: int,
                    n_layers: int) -> nn.Module:
    """Creates the DiME-TGF change encoder."""
    return dime_tgf.MCCFormers_diff_as_Q(feature_dim=feature_dim, dropout=dropout, h=encoded_image_size,
                                         w=encoded_image_size, d_model=512, n_head=n_heads, n_layers=n_layers)


#: Change encoder builder per name.
CHANGE_ENCODERS: Dict[str, Callable[..., nn.Module]] = {DEFAULT_CHANGE_ENCODER: _build_dime_tgf}


def register_change_encoder(name: str, builder: Callable[..., nn.Module]) -> None:
    """Adds a change encoder.

    Args:
        name: Name stored as ``change_encoder`` in the checkpoint config.
        builder: Callable with the keyword arguments ``feature_dim``,
            ``dropout``, ``encoded_image_size``, ``n_heads`` and ``n_layers``.
    """
    CHANGE_ENCODERS[name] = builder


def build_change_encoder(name: str = DEFAULT_CHANGE_ENCODER, feature_dim: int = 1024, dropout: float = 0.5,
                         encoded_image_size: int = 15, n_heads: int = 8, n_layers: int = 3) -> nn.Module:
    """Creates a registered change encoder.

    Args:
        name: ``dime_tgf``, or a name added with :func:`register_change_encoder`.
        feature_dim: Channels of the backbone features.
        dropout: Dropout rate of the cross-attention layers.
        encoded_image_size: Side length of the token grid.
        n_heads: Number of attention heads.
        n_layers: Number of cross-attention layers.

    Returns:
        The change encoder module.
    """
    if name not in CHANGE_ENCODERS:
        raise ValueError(f"No change encoder registered as {name!r}; the ablation models are run through "
                         "experiments/run.py")
    return CHANGE_ENCODERS[name](feature_dim=feature_dim, dropout=dropout, encoded_image_size=encoded_image_size,
                                 n_heads=n_heads, n_layers=n_layers)


def build_decoder(vocab_size: int, feature_dim: int = 1024, n_heads: int = 8, n_layers: int = 1,
                  dropout: float = 0.5) -> DecoderTransformer:
    """Creates the caption decoder.

    Args:
        vocab_size: Size of the word map.
        feature_dim: Model dimension.
        n_heads: Number of attention heads.
        n_layers: Number of decoder layers.
        dropout: Dropout rate.

    Returns:
        The decoder module.
    """
    return DecoderTransformer(feature_dim=feature_dim, vocab_size=vocab_size, n_head=n_heads,
                              n_layers=n_layers, dropout=dropout)
