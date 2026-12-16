"""Builds the word map and the encoded split files of MOSAIC-SEN12-CC.

Reads ``MOSAIC-SEN12-CC.json`` and checks ``images/`` in the dataset folder,
and writes ``WORDMAP_*``, ``{TRAIN,VAL,TEST}_NAMES_*``,
``{TRAIN,VAL,TEST}_CAPTIONS_*`` and ``{TRAIN,VAL,TEST}_CAPLENS_*`` to the
prepared folder that ``train/train.py`` and ``test/eval.py`` read with
``--prepared_folder``. The default settings give the 643-token word map of
the paper setup.

Example:
    python tools/create_input_files.py --data_folder ./MOSAIC-SEN12-CC --output ./prepared
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mosaic_cc.prepare import create_input_files  # noqa: E402


def main() -> None:
    """Parses the command line and writes the files."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_folder", default="./MOSAIC-SEN12-CC",
                        help="dataset folder with MOSAIC-SEN12-CC.json and images/")
    parser.add_argument("--output", default="./prepared", help="prepared folder for the generated files")
    parser.add_argument("--dataset", default="MOSAIC-SEN12-CC", help="prefix of the output base name")
    parser.add_argument("--captions-per-image", type=int, default=5, help="captions sampled per image pair")
    parser.add_argument("--min-word-freq", type=int, default=5,
                        help="words must occur more than this many times to enter the vocabulary")
    parser.add_argument("--max-len", type=int, default=25, help="longest caption kept, in tokens")
    args = parser.parse_args()
    create_input_files(dataset=args.dataset,
                       karpathy_json_path=os.path.join(args.data_folder, "MOSAIC-SEN12-CC.json"),
                       image_folder=os.path.join(args.data_folder, "images"),
                       captions_per_image=args.captions_per_image, min_word_freq=args.min_word_freq,
                       output_folder=args.output, max_len=args.max_len)


if __name__ == "__main__":
    main()
