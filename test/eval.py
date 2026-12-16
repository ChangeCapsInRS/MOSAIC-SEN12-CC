"""Evaluates a trained checkpoint on one split of MOSAIC-SEN12-CC.

Writes ``metrics_<SPLIT>.json`` (overall, change and no-change metrics) and
``predictions_<SPLIT>.json`` (one record per image pair, usable as input of
``laaj/judge.py``) to ``--output_dir``.

The released checkpoint uses its own word map, which is downloaded with it.
Pass it with ``--word_map``; references are then re-encoded into that
vocabulary, with words that are ``<unk>`` in the release encoding restored
from the annotation file.

The checkpoint may be a ``.pth`` or ``.safetensors`` file with weights or a
full training state; no BigEarthNet backbone file or network access is
needed.

Example:
    python test/eval.py --checkpoint checkpoints/dime_tgf_seed1_v1.0.safetensors \\
        --word_map checkpoints/WORDMAP_MOSAIC-SEN12-CC_5_cap_per_img_5_min_word_freq.json
"""

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mosaic_cc.data import ReferenceRecoder, load_json, load_word_map  # noqa: E402
from mosaic_cc.decoding import evaluate  # noqa: E402
from mosaic_cc.metrics import s_star_m  # noqa: E402
from mosaic_cc.training import load_checkpoint  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True,
                        help="checkpoint (.pth or .safetensors) written by train/train.py or downloaded")
    parser.add_argument("--data_folder", default="./MOSAIC-SEN12-CC",
                        help="dataset folder with MOSAIC-SEN12-CC.json and images/")
    parser.add_argument("--prepared_folder", default="./prepared",
                        help="folder with the word map and split files written by tools/create_input_files.py")
    parser.add_argument("--data_name", default="MOSAIC-SEN12-CC_5_cap_per_img_5_min_word_freq",
                        help="base name shared by the split files")
    parser.add_argument("--split", default="TEST", choices=["TRAIN", "VAL", "TEST"], help="split to evaluate")
    parser.add_argument("--word_map", default=None,
                        help="word map of the checkpoint, if it differs from the dataset word map")
    parser.add_argument("--annotations", default=None,
                        help="MOSAIC-SEN12-CC.json used to restore <unk> reference words "
                             "(default: <data_folder>/MOSAIC-SEN12-CC.json)")
    parser.add_argument("--beam_size", type=int, default=5, help="beam size")
    parser.add_argument("--max_images", type=int, default=None, help="evaluate only the first N image pairs")
    parser.add_argument("--no_metrics", action="store_true", help="only generate captions")
    parser.add_argument("--output_dir", default="eval_outputs", help="folder for metrics and predictions")
    return parser.parse_args()


def main() -> None:
    """Loads the checkpoint, captions the split and writes the results."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder_image, encoder_feat, decoder, checkpoint = load_checkpoint(args.checkpoint, device)
    modality = checkpoint["config"]["modality"]

    dataset_word_map = load_word_map(args.prepared_folder, args.data_name)
    word_map = load_json(args.word_map) if args.word_map else dataset_word_map
    if len(word_map) != checkpoint["config"]["vocab_size"]:
        raise ValueError(f"The checkpoint expects {checkpoint['config']['vocab_size']} tokens but the word map "
                         f"has {len(word_map)}; pass the checkpoint word map with --word_map.")
    recoder = None
    if word_map != dataset_word_map:
        annotations = args.annotations or os.path.join(args.data_folder, "MOSAIC-SEN12-CC.json")
        recoder = ReferenceRecoder(dataset_word_map, word_map, annotations if os.path.isfile(annotations) else None)

    result = evaluate(encoder_image, encoder_feat, decoder, args.data_folder, args.prepared_folder, args.data_name,
                      args.split, modality, word_map, beam_size=args.beam_size, device=device,
                      reference_recoder=recoder, max_images=args.max_images, compute_metrics=not args.no_metrics)

    os.makedirs(args.output_dir, exist_ok=True)
    summary = {k: result[k] for k in ("metrics", "change_metrics", "nochange_metrics", "change_acc", "nochange_acc")}
    if result["metrics"]:
        summary["S*m"] = s_star_m(result["metrics"])
        print(f"{args.split} beam {args.beam_size}: " + " ".join(
            f"{k} {v * 100:.2f}" for k, v in result["metrics"].items()) + f" S*m {summary['S*m'] * 100:.2f}")
    with open(os.path.join(args.output_dir, f"metrics_{args.split}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.output_dir, f"predictions_{args.split}.json"), "w", encoding="utf-8") as f:
        json.dump(result["samples"], f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
