"""Training utilities and checkpoint input/output."""

import json
import os
from typing import Dict, Optional

import torch
from torch import nn

from .models import DEFAULT_CHANGE_ENCODER, MODALITY_CHANNELS, CNN_Encoder, build_change_encoder, build_decoder

CHECKPOINT_FORMAT = "mosaic-sen12-cc/1"
TRAIN_STATE_FORMAT = "mosaic-sen12-cc/1-train-state"
MODEL_PARTS = ("encoder_image", "encoder_feat", "decoder")


class AverageMeter:
    """Tracks the latest value, sum, count and running average of a metric."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        """Clears all statistics."""
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        """Adds ``val`` observed ``n`` times."""
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(scores: torch.Tensor, targets: torch.Tensor, k: int) -> float:
    """Top-k token accuracy in percent.

    Args:
        scores: Packed token scores, shape ``(tokens, vocab)``.
        targets: Packed target ids, shape ``(tokens,)``.
        k: Number of top predictions that count as correct.

    Returns:
        The percentage of targets found among the top-k predictions.
    """
    batch_size = targets.size(0)
    _, ind = scores.topk(k, 1, True, True)
    correct = ind.eq(targets.view(-1, 1).expand_as(ind))
    return correct.view(-1).float().sum().item() * (100.0 / batch_size)


def clip_gradient(optimizer: torch.optim.Optimizer, grad_clip: float) -> None:
    """Clamps every gradient handled by ``optimizer`` to ``[-grad_clip, grad_clip]``."""
    for group in optimizer.param_groups:
        for param in group["params"]:
            if param.grad is not None:
                param.grad.data.clamp_(-grad_clip, grad_clip)


def adjust_learning_rate(optimizer: torch.optim.Optimizer, shrink_factor: float) -> None:
    """Multiplies the learning rate of every parameter group by ``shrink_factor``."""
    for param_group in optimizer.param_groups:
        param_group["lr"] = param_group["lr"] * shrink_factor
    print(f"Learning rate decayed to {optimizer.param_groups[0]['lr']:f}")


def _weights(encoder_image: nn.Module, encoder_feat: nn.Module, decoder: nn.Module) -> Dict[str, Dict]:
    """Returns the state dicts of the three model parts keyed by part name."""
    return {"encoder_image": encoder_image.state_dict(), "encoder_feat": encoder_feat.state_dict(),
            "decoder": decoder.state_dict()}


def save_checkpoint(path: str, encoder_image: nn.Module, encoder_feat: nn.Module, decoder: nn.Module,
                    config: Dict, epoch: Optional[int] = None, val_metrics: Optional[Dict] = None) -> None:
    """Writes the model weights and the settings needed to rebuild the model.

    Args:
        path: Output file.
        encoder_image: Image encoder.
        encoder_feat: Change encoder.
        decoder: Caption decoder.
        config: Model settings (``modality``, ``change_encoder``,
            ``vocab_size``, ``encoded_image_size``, ``n_heads``,
            ``n_layers``, ``decoder_n_layers``, ``feature_dim``) and
            optional metadata.
        epoch: Epoch the weights come from.
        val_metrics: Validation metrics of that epoch.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"format": CHECKPOINT_FORMAT, "config": config, "epoch": epoch, "val_metrics": val_metrics,
                **_weights(encoder_image, encoder_feat, decoder)}, path)


def save_training_state(path: str, encoder_image: nn.Module, encoder_feat: nn.Module, decoder: nn.Module,
                        optimizers: Dict[str, Optional[torch.optim.Optimizer]], config: Dict, epoch: int,
                        epochs_since_improvement: int, best_score: float, val_metrics: Optional[Dict] = None,
                        rng_state: Optional[Dict] = None) -> None:
    """Writes everything needed to continue training with ``train.py --resume``.

    Args:
        path: Output file.
        encoder_image: Image encoder.
        encoder_feat: Change encoder.
        decoder: Caption decoder.
        optimizers: Optimizers keyed by ``encoder_image`` (``None`` when the
            backbone is frozen), ``encoder_feat`` and ``decoder``.
        config: Model settings, as for :func:`save_checkpoint`.
        epoch: Last completed epoch (zero-based).
        epochs_since_improvement: Epochs since the best validation score.
        best_score: Best validation score so far.
        val_metrics: Validation metrics of ``epoch``.
        rng_state: Optional random number generator states, as returned by
            :func:`get_rng_state`.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"format": TRAIN_STATE_FORMAT, "config": config, "epoch": epoch,
                "epochs_since_improvement": epochs_since_improvement, "best_score": best_score,
                "val_metrics": val_metrics, **_weights(encoder_image, encoder_feat, decoder),
                "optimizers": {k: (opt.state_dict() if opt is not None else None) for k, opt in optimizers.items()},
                "rng_state": rng_state}, path)


def get_rng_state() -> Dict:
    """Returns the CPU and CUDA random number generator states of PyTorch."""
    return {"cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(state: Dict) -> None:
    """Restores generator states returned by :func:`get_rng_state`."""
    torch.set_rng_state(state["cpu"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_safetensors(path: str, checkpoint: Dict) -> None:
    """Writes a checkpoint or a training state as one ``.safetensors`` file.

    Model tensors are stored as ``<part>.<parameter>``. For a training state,
    the tensors of the optimizer states are stored as
    ``optimizers.<name>.<index>.<key>`` and the random number generator
    states as ``rng_state.<device>``; every non-tensor value (settings,
    counters, scores, parameter groups) is stored as JSON in the file
    metadata.

    Args:
        path: Output file.
        checkpoint: A dictionary as written by :func:`save_checkpoint` or
            :func:`save_training_state`.
    """
    from safetensors.torch import save_file

    tensors = {f"{part}.{name}": tensor.contiguous() for part in MODEL_PARTS
               for name, tensor in checkpoint[part].items()}
    metadata = {"format": checkpoint["format"]}
    for key in ("config", "epoch", "val_metrics", "epochs_since_improvement", "best_score"):
        if key in checkpoint:
            metadata[key] = json.dumps(checkpoint[key])
    if checkpoint["format"] == TRAIN_STATE_FORMAT:
        optimizers = {}
        for name, state_dict in checkpoint["optimizers"].items():
            if state_dict is None:
                optimizers[name] = None
                continue
            scalars = {}
            for index, state in state_dict["state"].items():
                for key, value in state.items():
                    if torch.is_tensor(value):
                        tensors[f"optimizers.{name}.{index}.{key}"] = value.contiguous()
                    else:
                        scalars.setdefault(str(index), {})[key] = value
            optimizers[name] = {"param_groups": state_dict["param_groups"], "scalars": scalars}
        metadata["optimizers"] = json.dumps(optimizers)
        rng_state = checkpoint.get("rng_state")
        if rng_state is not None:
            tensors["rng_state.cpu"] = rng_state["cpu"]
            for i, state in enumerate(rng_state.get("cuda") or []):
                tensors[f"rng_state.cuda.{i}"] = state
    save_file(tensors, path, metadata=metadata)


def _read_safetensors(path: str) -> Dict:
    """Reads a file written by :func:`save_safetensors` back into checkpoint form."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(path, framework="pt") as f:
        metadata = f.metadata() or {}
    tensors = load_file(path)
    checkpoint = {"format": metadata.get("format")}
    for key in ("config", "epoch", "val_metrics", "epochs_since_improvement", "best_score"):
        if key in metadata:
            checkpoint[key] = json.loads(metadata[key])
    for part in MODEL_PARTS:
        prefix = part + "."
        checkpoint[part] = {k[len(prefix):]: v for k, v in tensors.items() if k.startswith(prefix)}
    if checkpoint["format"] == TRAIN_STATE_FORMAT:
        checkpoint["optimizers"] = {}
        for name, saved in json.loads(metadata["optimizers"]).items():
            if saved is None:
                checkpoint["optimizers"][name] = None
                continue
            state: Dict[int, Dict] = {}
            prefix = f"optimizers.{name}."
            for key, value in tensors.items():
                if key.startswith(prefix):
                    index, field = key[len(prefix):].split(".", 1)
                    state.setdefault(int(index), {})[field] = value
            for index, values in saved["scalars"].items():
                state.setdefault(int(index), {}).update(values)
            param_groups = saved["param_groups"]
            for group in param_groups:
                if "betas" in group:
                    group["betas"] = tuple(group["betas"])
            checkpoint["optimizers"][name] = {"state": dict(sorted(state.items())), "param_groups": param_groups}
        cuda_keys = sorted((k for k in tensors if k.startswith("rng_state.cuda.")),
                           key=lambda k: int(k.rsplit(".", 1)[1]))
        cuda = [tensors[k] for k in cuda_keys]
        checkpoint["rng_state"] = ({"cpu": tensors["rng_state.cpu"], "cuda": cuda or None}
                                   if "rng_state.cpu" in tensors else None)
    return checkpoint


def read_checkpoint(path: str) -> Dict:
    """Reads a checkpoint written by this package without building the model.

    Accepts weight files (``.pth`` from :func:`save_checkpoint`), training
    states (``.pth`` from :func:`save_training_state`) and the
    ``.safetensors`` form of either (:func:`save_safetensors`).

    Args:
        path: Checkpoint file.

    Returns:
        The checkpoint dictionary, with the state dicts under the part names.
    """
    if path.endswith(".safetensors"):
        checkpoint = _read_safetensors(path)
    else:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") not in (CHECKPOINT_FORMAT, TRAIN_STATE_FORMAT):
        raise ValueError(f"{path} is not a {CHECKPOINT_FORMAT} checkpoint")
    return checkpoint


def build_model(config: Dict):
    """Builds the three model parts described by a checkpoint ``config``, with random weights.

    Returns:
        A tuple ``(encoder_image, encoder_feat, decoder)``.
    """
    encoder_image = CNN_Encoder.from_architecture(MODALITY_CHANNELS[config["modality"]],
                                                  config["encoded_image_size"])
    encoder_feat = build_change_encoder(config.get("change_encoder", DEFAULT_CHANGE_ENCODER),
                                        feature_dim=config["feature_dim"],
                                        encoded_image_size=config["encoded_image_size"], n_heads=config["n_heads"],
                                        n_layers=config["n_layers"])
    decoder = build_decoder(config["vocab_size"], feature_dim=config["feature_dim"], n_heads=config["n_heads"],
                            n_layers=config["decoder_n_layers"])
    return encoder_image, encoder_feat, decoder


def load_checkpoint(path: str, device: torch.device):
    """Rebuilds the three model parts from a checkpoint.

    Works with every format accepted by :func:`read_checkpoint`. No backbone
    file or network access is needed.

    Args:
        path: Checkpoint file.
        device: Device to load the weights onto.

    Returns:
        A tuple ``(encoder_image, encoder_feat, decoder, checkpoint)``.
    """
    checkpoint = read_checkpoint(path)
    parts = build_model(checkpoint["config"])
    for part, module in zip(MODEL_PARTS, parts):
        module.load_state_dict(checkpoint[part])
    encoder_image, encoder_feat, decoder = (module.to(device) for module in parts)
    return encoder_image, encoder_feat, decoder, checkpoint
