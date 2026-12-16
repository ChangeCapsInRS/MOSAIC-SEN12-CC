"""Trains a change captioning model on MOSAIC-SEN12-CC.

Trains DiME-TGF on the 12-band MS + SAR input; the ablation models are
trained through ``experiments/run.py``. The model with the best validation score is saved to
``<output_dir>/best_checkpoint.pth`` and evaluated on the test split when
training ends; ``<output_dir>/last_checkpoint.pth`` holds the full training
state after every epoch and can be passed to ``--resume``.

The BigEarthNet v0.1.1 backbones are read from
``<backbone_dir>/<repository name>/model.safetensors`` (see
``tools/download_backbones.py``); ``<backbone_dir>`` is ``BigEarthnetModels``
or the ``MOSAIC_BACKBONE_DIR`` environment variable.

Example:
    python train/train.py --data_folder ./MOSAIC-SEN12-CC --prepared_folder ./prepared
"""

import argparse
import datetime
import json
import os
import sys
import time

import torch
import torch.backends.cudnn as cudnn
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mosaic_cc.data import CaptionDataset, ReferenceRecoder, load_json, load_word_map  # noqa: E402
from mosaic_cc.decoding import evaluate  # noqa: E402
from mosaic_cc.metrics import s_star_m  # noqa: E402
from mosaic_cc.models import (BIGEARTHNET_REPOS, CHANGE_ENCODERS, DEFAULT_CHANGE_ENCODER,  # noqa: E402
                              MODALITY_CHANNELS, CNN_Encoder, build_change_encoder, build_decoder)
from mosaic_cc.training import (TRAIN_STATE_FORMAT, AverageMeter, accuracy, adjust_learning_rate,  # noqa: E402
                                clip_gradient, get_rng_state, load_checkpoint, read_checkpoint, save_checkpoint,
                                save_training_state, set_rng_state)


class Logger:
    """Prints messages and keeps a copy that is written to ``log.txt``."""

    def __init__(self):
        self.lines = []

    def __call__(self, text) -> None:
        """Prints ``text`` and records it."""
        print(text)
        self.lines.append(str(text))

    def save(self, path: str) -> None:
        """Writes all recorded messages to ``path``."""
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines) + "\n")


def parse_args() -> argparse.Namespace:
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data = parser.add_argument_group("data")
    data.add_argument("--data_folder", default="./MOSAIC-SEN12-CC",
                      help="dataset folder with MOSAIC-SEN12-CC.json and images/")
    data.add_argument("--prepared_folder", default="./prepared",
                      help="folder with the word map and split files written by tools/create_input_files.py")
    data.add_argument("--data_name", default="MOSAIC-SEN12-CC_5_cap_per_img_5_min_word_freq",
                      help="base name shared by the split files")
    data.add_argument("--modality", default="ms_sar", choices=sorted(MODALITY_CHANNELS),
                      help="input bands: ms_sar (12), ms (10) or sar (2)")
    data.add_argument("--val_split", default="VAL", help="split used for model selection")
    data.add_argument("--test_split", default="TEST", help="split evaluated with the best model after training")

    model = parser.add_argument_group("model")
    model.add_argument("--change_encoder", default=DEFAULT_CHANGE_ENCODER, choices=sorted(CHANGE_ENCODERS),
                       help="change encoder; the ablation encoders are registered by experiments/run.py")
    model.add_argument("--word_map", default=None,
                       help="model word map, if it differs from the dataset word map (e.g. the 647-token map of "
                            "the released checkpoint); captions are re-encoded into it")
    model.add_argument("--backbone_path", default=None,
                       help="BigEarthNet ResNet-101 weights (model.safetensors or a pickled timm module); default: "
                            "<backbone_dir>/<repository>/model.safetensors for the chosen modality")
    model.add_argument("--n_heads", type=int, default=8, help="attention heads in encoder and decoder")
    model.add_argument("--n_layers", type=int, default=3, help="cross-attention layers in the change encoder")
    model.add_argument("--decoder_n_layers", type=int, default=1, help="transformer decoder layers")
    model.add_argument("--feature_dim", type=int, default=1024, help="backbone feature and decoder dimension")
    model.add_argument("--encoded_image_size", type=int, default=15, help="side length of the token grid")
    model.add_argument("--encoder_dropout", type=float, default=0.5, help="dropout of the change encoder")
    model.add_argument("--decoder_dropout", type=float, default=0.5, help="dropout of the decoder")

    train = parser.add_argument_group("training")
    train.add_argument("--seed", type=int, default=1, help="seed passed to torch.manual_seed")
    train.add_argument("--epochs", type=int, default=200, help="maximum number of epochs")
    train.add_argument("--stop_criteria", type=int, default=10,
                       help="stop after this many epochs without improvement")
    train.add_argument("--batch_size", type=int, default=16, help="training batch size")
    train.add_argument("--workers", type=int, default=8, help="data loading workers")
    train.add_argument("--encoder_lr", type=float, default=5e-5, help="learning rate of both encoders")
    train.add_argument("--decoder_lr", type=float, default=5e-5, help="learning rate of the decoder")
    train.add_argument("--label_smoothing", type=float, default=0.0, help="label smoothing of the caption loss")
    train.add_argument("--grad_clip", type=float, default=None,
                       help="clamp the gradients of the decoder and the image encoder to this absolute value")
    train.add_argument("--clip_encoder_feat", action="store_true",
                       help="also clip the gradients of the change encoder when --grad_clip is set")
    train.add_argument("--freeze_encoder", action="store_true",
                       help="do not fine-tune layer2 and layer3 of the backbone")
    train.add_argument("--best_metric_mode", default="avg", choices=["bleu4", "avg"],
                       help="model selection score: BLEU-4 or S*m (mean of BLEU-4, METEOR, ROUGE-L, CIDEr, SPICE)")
    train.add_argument("--beam_size", type=int, default=5, help="beam size for validation and testing")
    train.add_argument("--print_freq", type=int, default=100, help="print training statistics every N batches")
    train.add_argument("--resume", default=None,
                       help="training state to continue from (last_checkpoint.pth or the released "
                            "*_resume.safetensors); a weights-only checkpoint only initialises the model")
    train.add_argument("--max_train_steps", type=int, default=None,
                       help="stop each epoch after this many batches (for quick tests)")
    train.add_argument("--max_val_images", type=int, default=None,
                       help="validate and test on only this many image pairs (for quick tests)")
    train.add_argument("--output_dir", default=None, help="run folder (default: runs/<date>_<n>)")
    return parser.parse_args()


def default_backbone_path(modality: str) -> str:
    """Returns ``<backbone_dir>/<repository name>/model.safetensors`` for ``modality``."""
    backbone_dir = os.environ.get("MOSAIC_BACKBONE_DIR", "BigEarthnetModels")
    return os.path.join(backbone_dir, BIGEARTHNET_REPOS[modality].split("/")[-1], "model.safetensors")


def recode_captions(dataset: CaptionDataset, recoder: ReferenceRecoder) -> None:
    """Re-encodes the padded captions of ``dataset`` into the model word map in place."""
    dataset.captions = [recoder.recode_padded(dataset.image_names[i // dataset.cpi], caption)
                        for i, caption in enumerate(dataset.captions)]


def default_output_dir() -> str:
    """Returns the first unused ``runs/<YYYYMMDD>_<n>`` folder."""
    date = datetime.date.today().strftime("%Y%m%d")
    index = 0
    while os.path.exists(os.path.join("runs", f"{date}_{index}")):
        index += 1
    return os.path.join("runs", f"{date}_{index}")


def train_one_epoch(args, loader, encoder_image, encoder_feat, decoder, criterion, optimizers, epoch, device, log,
                    history) -> None:
    """Runs one epoch of teacher-forced training with mixed precision.

    A new gradient scaler is created for every epoch, as in the original training script.

    Args:
        args: Parsed command line.
        loader: Training data loader.
        encoder_image: Image encoder.
        encoder_feat: Change encoder.
        decoder: Caption decoder.
        criterion: Token-level loss.
        optimizers: Dict with ``encoder_image`` (or ``None``), ``encoder_feat`` and ``decoder`` optimizers.
        epoch: Zero-based epoch index.
        device: Training device.
        log: Logger.
        history: Dict of lists that receives loss and accuracy values.
    """
    encoder_image.train()
    encoder_feat.train()
    decoder.train()
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    start = time.time()
    active = [opt for opt in (optimizers["decoder"], optimizers["encoder_feat"], optimizers["encoder_image"])
              if opt is not None]
    clip_keys = ["decoder", "encoder_feat", "encoder_image"] if args.clip_encoder_feat else ["decoder", "encoder_image"]
    clipped = [optimizers[k] for k in clip_keys if optimizers[k] is not None]

    for i, (img_pairs, caps, caplens) in enumerate(loader):
        if args.max_train_steps is not None and i >= args.max_train_steps:
            break
        img_pairs = img_pairs.to(device, non_blocking=True)
        caps = caps.to(device, non_blocking=True)
        caplens = caplens.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            feat_a = encoder_image(img_pairs[:, 0])
            feat_b = encoder_image(img_pairs[:, 1])
            fused = encoder_feat(feat_a, feat_b)
            scores, caps_sorted, decode_lengths, _ = decoder(fused, caps, caplens)
            targets = caps_sorted[:, 1:]
            scores = pack_padded_sequence(scores, decode_lengths, batch_first=True).data
            targets = pack_padded_sequence(targets, decode_lengths, batch_first=True).data
            loss = criterion(scores, targets)

        for opt in active:
            opt.zero_grad()
        scaler.scale(loss).backward()
        if args.grad_clip is not None:
            for opt in clipped:
                scaler.unscale_(opt)
                clip_gradient(opt, args.grad_clip)
        for opt in active:
            scaler.step(opt)
        scaler.update()

        losses.update(loss.item(), sum(decode_lengths))
        top1.update(accuracy(scores, targets, 1), sum(decode_lengths))
        batch_time.update(time.time() - start)
        start = time.time()

        if i % args.print_freq == 0:
            log(f"Epoch: {epoch + 1}/{args.epochs} | Step: {i}/{len(loader)} | Loss: {losses.val:.4f} | "
                f"Avg Loss: {losses.avg:.4f} | Top-1 Accuracy: {top1.val:.4f} | Batch Time: {batch_time.val:.4f}s")
            history["loss"].append(losses.val)
            history["avg_loss"].append(losses.avg)
            history["top1_acc"].append(top1.val)


def main() -> None:
    """Trains, selects the best epoch on the validation split and tests it."""
    args = parse_args()
    torch.manual_seed(args.seed)
    args.backbone_path = args.backbone_path or default_backbone_path(args.modality)
    args.output_dir = args.output_dir or default_output_dir()
    os.makedirs(args.output_dir, exist_ok=True)

    log = Logger()
    log(vars(args))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cudnn.benchmark = True
    dataset_word_map = load_word_map(args.prepared_folder, args.data_name)
    word_map = load_json(args.word_map) if args.word_map else dataset_word_map
    recoder = None
    if word_map != dataset_word_map:
        recoder = ReferenceRecoder(dataset_word_map, word_map, os.path.join(args.data_folder, "MOSAIC-SEN12-CC.json"))

    resume = read_checkpoint(args.resume) if args.resume else None
    full_resume = resume is not None and resume["format"] == TRAIN_STATE_FORMAT
    fine_tune = not args.freeze_encoder
    if resume is not None:
        encoder_image = CNN_Encoder.from_architecture(MODALITY_CHANNELS[args.modality], args.encoded_image_size)
    else:
        if not os.path.isfile(args.backbone_path):
            raise FileNotFoundError(f"BigEarthNet backbone not found: {args.backbone_path}. Download it with "
                                    "tools/download_backbones.py or pass --backbone_path.")
        encoder_image = CNN_Encoder.from_pretrained(args.backbone_path, args.encoded_image_size, device)
    encoder_image.fine_tune(fine_tune)
    encoder_feat = build_change_encoder(args.change_encoder, feature_dim=args.feature_dim,
                                        dropout=args.encoder_dropout, encoded_image_size=args.encoded_image_size,
                                        n_heads=args.n_heads, n_layers=args.n_layers)
    decoder = build_decoder(len(word_map), feature_dim=args.feature_dim, n_heads=args.n_heads,
                            n_layers=args.decoder_n_layers, dropout=args.decoder_dropout)
    config = {"modality": args.modality, "change_encoder": args.change_encoder, "vocab_size": len(word_map),
              "encoded_image_size": args.encoded_image_size,
              "n_heads": args.n_heads, "n_layers": args.n_layers, "decoder_n_layers": args.decoder_n_layers,
              "feature_dim": args.feature_dim, "data_name": args.data_name}
    if resume is not None:
        saved = resume["config"]
        saved_encoder = saved.get("change_encoder", DEFAULT_CHANGE_ENCODER)
        if (saved["modality"] != args.modality or saved_encoder != args.change_encoder
                or saved["vocab_size"] != len(word_map)):
            raise ValueError("--resume checkpoint does not match --modality, --change_encoder or the word map "
                             "(see --word_map).")
        encoder_image.load_state_dict(resume["encoder_image"])
        encoder_feat.load_state_dict(resume["encoder_feat"])
        decoder.load_state_dict(resume["decoder"])

    optimizers = {"encoder_image": torch.optim.Adam(
        params=filter(lambda p: p.requires_grad, encoder_image.parameters()), lr=args.encoder_lr)
        if fine_tune else None}
    optimizers["encoder_feat"] = torch.optim.Adam(
        params=filter(lambda p: p.requires_grad, encoder_feat.parameters()), lr=args.encoder_lr)
    optimizers["decoder"] = torch.optim.Adam(
        params=filter(lambda p: p.requires_grad, decoder.parameters()), lr=args.decoder_lr)

    encoder_image = encoder_image.to(device)
    encoder_feat = encoder_feat.to(device)
    decoder = decoder.to(device)

    start_epoch = 0
    best_score = 0.0
    epochs_since_improvement = 0
    if full_resume:
        for name, optimizer in optimizers.items():
            if optimizer is not None and resume["optimizers"].get(name) is not None:
                optimizer.load_state_dict(resume["optimizers"][name])
        start_epoch = resume["epoch"] + 1
        best_score = resume["best_score"]
        epochs_since_improvement = resume["epochs_since_improvement"]
        if resume.get("rng_state") is not None:
            set_rng_state(resume["rng_state"])
        log(f"Resumed from {args.resume}: epoch {start_epoch}, best score {best_score:.4f}, "
            f"{epochs_since_improvement} epochs since improvement")
    elif resume is not None:
        log(f"Initialised the model weights from {args.resume}; optimizers start fresh.")

    criterion = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=args.label_smoothing).to(device)
    train_set = CaptionDataset(args.data_folder, args.prepared_folder, args.data_name, "TRAIN",
                               modality=args.modality)
    if recoder is not None:
        recode_captions(train_set, recoder)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                              pin_memory=True, prefetch_factor=4 if args.workers > 0 else None,
                              persistent_workers=args.workers > 0)

    best_path = os.path.join(args.output_dir, "best_checkpoint.pth")
    last_path = os.path.join(args.output_dir, "last_checkpoint.pth")
    train_history = {"loss": [], "avg_loss": [], "top1_acc": []}
    val_history = []

    for epoch in range(start_epoch, args.epochs):
        if epochs_since_improvement == args.stop_criteria:
            log(f"No improvement in the last {args.stop_criteria} epochs; stopping.")
            break
        if epochs_since_improvement > 0 and epochs_since_improvement % 3 == 0:
            adjust_learning_rate(optimizers["decoder"], 0.7)
            if optimizers["encoder_image"] is not None:
                adjust_learning_rate(optimizers["encoder_image"], 0.8)

        log(time.strftime("%m-%d %H:%M:%S"))
        train_one_epoch(args, train_loader, encoder_image, encoder_feat, decoder, criterion, optimizers, epoch,
                        device, log, train_history)

        result = evaluate(encoder_image, encoder_feat, decoder, args.data_folder, args.prepared_folder,
                          args.data_name, args.val_split, args.modality, word_map, beam_size=args.beam_size,
                          device=device, reference_recoder=recoder, max_images=args.max_val_images)
        metrics = result["metrics"]
        val_history.append({"epoch": epoch, "metrics": metrics, "change_metrics": result["change_metrics"],
                            "nochange_metrics": result["nochange_metrics"]})
        score = metrics["Bleu_4"] if args.best_metric_mode == "bleu4" else s_star_m(metrics)
        log(f"[epoch {epoch + 1}] {args.val_split} {args.best_metric_mode}={score:.4f} {metrics}")

        if score > best_score:
            best_score = score
            epochs_since_improvement = 0
            save_checkpoint(best_path, encoder_image, encoder_feat, decoder, config, epoch, metrics)
        else:
            epochs_since_improvement += 1
            log(f"Epochs since last improvement: {epochs_since_improvement}")
        save_training_state(last_path, encoder_image, encoder_feat, decoder, optimizers, config, epoch,
                            epochs_since_improvement, best_score, metrics, get_rng_state())

    with open(os.path.join(args.output_dir, "train_history.json"), "w", encoding="utf-8") as f:
        json.dump(train_history, f, indent=2)
    with open(os.path.join(args.output_dir, "val_history.json"), "w", encoding="utf-8") as f:
        json.dump(val_history, f, indent=2)

    if os.path.isfile(best_path):
        encoder_image, encoder_feat, decoder, _ = load_checkpoint(best_path, device)
        result = evaluate(encoder_image, encoder_feat, decoder, args.data_folder, args.prepared_folder,
                          args.data_name, args.test_split, args.modality, word_map, beam_size=args.beam_size,
                          device=device, reference_recoder=recoder, max_images=args.max_val_images)
        with open(os.path.join(args.output_dir, f"metrics_{args.test_split}.json"), "w", encoding="utf-8") as f:
            json.dump({k: result[k] for k in ("metrics", "change_metrics", "nochange_metrics", "change_acc",
                                              "nochange_acc")}, f, indent=2)
        with open(os.path.join(args.output_dir, f"predictions_{args.test_split}.json"), "w",
                  encoding="utf-8") as f:
            json.dump(result["samples"], f, indent=2, ensure_ascii=False)
        log(f"{args.test_split} beam {args.beam_size}: {result['metrics']}")
    else:
        log("No epoch improved the best validation score; best_checkpoint.pth was not written.")
    log.save(os.path.join(args.output_dir, "log.txt"))


if __name__ == "__main__":
    main()
