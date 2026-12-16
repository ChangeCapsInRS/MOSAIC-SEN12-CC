"""BigEarthNet-pretrained ResNet-101 image encoder shared by all model variants."""

from typing import Optional

import timm
import torch
from torch import nn

#: Number of input channels per modality.
MODALITY_CHANNELS = {"ms_sar": 12, "ms": 10, "sar": 2}

#: Hugging Face repositories of the BigEarthNet v2.0 backbones used for each modality.
BIGEARTHNET_REPOS = {
    "ms_sar": "BIFOLD-BigEarthNetv2-0/resnet101-all-v0.1.1",
    "ms": "BIFOLD-BigEarthNetv2-0/resnet101-s2-v0.1.1",
    "sar": "BIFOLD-BigEarthNetv2-0/resnet101-s1-v0.1.1",
}

#: Key prefix of the backbone weights in the BigEarthNet ``model.safetensors`` files.
BIGEARTHNET_KEY_PREFIX = "model.vision_encoder."


def build_resnet101(in_chans: int) -> nn.Module:
    """Builds the timm ResNet-101 layout of the BigEarthNet v0.1.1 models.

    The models were trained with dropout and drop-path rates of 0.15; the drop-path
    layers stay active when the encoder is fine-tuned. The random initialisation
    does not advance the global random number generator, so the layers built after
    the backbone are initialised as when the backbone is loaded from a file.

    Args:
        in_chans: Number of input channels (12, 10 or 2).

    Returns:
        A randomly initialised ``timm`` ResNet-101 with 19 output classes.
    """
    with torch.random.fork_rng(devices=[]):
        return timm.create_model("resnet101", pretrained=False, in_chans=in_chans, num_classes=19,
                                 drop_rate=0.15, drop_path_rate=0.15)


class CNN_Encoder(nn.Module):
    """Truncated ResNet-101 that maps one image to a grid of feature vectors.

    The classification head and the last residual stage are removed, so the
    encoder returns the output of ``layer3`` (1024 channels), resized to a
    fixed spatial grid by adaptive average pooling.

    Args:
        backbone: A timm ``ResNet`` whose last three children are
            ``layer4``, ``global_pool`` and ``fc``.
        encoded_image_size: Side length of the output feature grid.
    """

    def __init__(self, backbone: nn.Module, encoded_image_size: int = 15):
        super().__init__()
        self.NetType = "resnet101"
        self.enc_image_size = encoded_image_size
        self.net = nn.Sequential(*list(backbone.children())[:-3])
        self.adaptive_pool = nn.AdaptiveAvgPool2d((encoded_image_size, encoded_image_size))
        self.fine_tune()

    @classmethod
    def from_pretrained(cls, weight_path: str, encoded_image_size: int = 15,
                        device: Optional[torch.device] = None) -> "CNN_Encoder":
        """Builds the encoder from BigEarthNet ResNet-101 weights.

        Two formats are accepted: the ``model.safetensors`` file of a BigEarthNet
        v2.0 Hugging Face repository (see ``BIGEARTHNET_REPOS``), and a pickled timm
        ResNet-101 module saved with ``torch.save``. Both give identical weights for
        the v0.1.1 models.

        Args:
            weight_path: Path to the weights file.
            encoded_image_size: Side length of the output feature grid.
            device: Device the backbone is moved to before truncation.

        Returns:
            The initialised encoder.
        """
        if weight_path.endswith(".safetensors"):
            from safetensors.torch import load_file

            state = {k[len(BIGEARTHNET_KEY_PREFIX):]: v for k, v in load_file(weight_path).items()
                     if k.startswith(BIGEARTHNET_KEY_PREFIX)}
            backbone = build_resnet101(state["conv1.weight"].shape[1])
            backbone.load_state_dict(state)
        else:
            backbone = torch.load(weight_path, map_location="cpu", weights_only=False)
        if device is not None:
            backbone = backbone.to(device)
        return cls(backbone, encoded_image_size)

    @classmethod
    def from_architecture(cls, in_chans: int, encoded_image_size: int = 15) -> "CNN_Encoder":
        """Builds a randomly initialised encoder with the BigEarthNet layout.

        Use this when the weights come from a released checkpoint.

        Args:
            in_chans: Number of input channels (12, 10 or 2).
            encoded_image_size: Side length of the output feature grid.

        Returns:
            The encoder, ready for ``load_state_dict``.
        """
        return cls(build_resnet101(in_chans), encoded_image_size)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Encodes a batch of images.

        Args:
            images: Tensor of shape ``(batch, channels, height, width)``.

        Returns:
            Tensor of shape ``(batch, 1024, encoded_image_size, encoded_image_size)``.
        """
        out = self.net(images)
        return self.adaptive_pool(out)

    def fine_tune(self, fine_tune: bool = True) -> None:
        """Freezes the backbone and optionally unfreezes ``layer2`` and ``layer3``.

        Args:
            fine_tune: Whether ``layer2`` and ``layer3`` receive gradients.
        """
        for p in self.net.parameters():
            p.requires_grad = False
        for child in list(self.net.children())[5:]:
            for p in child.parameters():
                p.requires_grad = fine_tune
