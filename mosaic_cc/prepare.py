"""Builds the word map and the encoded split files from the annotation file.

The procedure follows the Karpathy-style preparation used by LEVIR-CC:
the vocabulary is counted over all splits, words occurring more
than ``min_word_freq`` times are kept, captions longer than ``max_len`` tokens
are skipped, and ``captions_per_image`` captions are sampled per image pair
with a ``Random(123)`` generator.
"""

import json
from collections import Counter
from pathlib import Path
from random import Random
from typing import Dict, List, Tuple

SPLIT_NAMES = {"train": "TRAIN", "restval": "TRAIN", "val": "VAL", "test": "TEST",
               "TRAIN": "TRAIN", "RESTVAL": "TRAIN", "VAL": "VAL", "TEST": "TEST"}


def normalize_split(split_name: str) -> str:
    """Maps a split label of the annotation file to ``TRAIN``, ``VAL`` or ``TEST``."""
    normalized = SPLIT_NAMES.get(str(split_name).strip())
    if normalized is None:
        raise ValueError(f"Unsupported split value: {split_name}")
    return normalized


def check_image_dirs(image_root: Path, split: str, image_name: str) -> None:
    """Raises ``FileNotFoundError`` if any S1/S2 folder of an image pair is missing."""
    folders = [image_root / split / "A" / f"{image_name}_S1_before",
               image_root / split / "A" / f"{image_name}_S2_before",
               image_root / split / "B" / f"{image_name}_S1_after",
               image_root / split / "B" / f"{image_name}_S2_after"]
    missing = [str(path) for path in folders if not path.is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing S1/S2 folders for '{image_name}' in split '{split}': {missing}")


def build_word_map(word_freq: Counter, min_word_freq: int) -> Dict[str, int]:
    """Assigns ids to words seen more than ``min_word_freq`` times and adds the special tokens."""
    words = [word for word in word_freq.keys() if word_freq[word] > min_word_freq]
    word_map = {word: idx + 1 for idx, word in enumerate(words)}
    word_map["<unk>"] = len(word_map) + 1
    word_map["<start>"] = len(word_map) + 1
    word_map["<end>"] = len(word_map) + 1
    word_map["<pad>"] = 0
    return word_map


def encode_caption(tokens: List[str], word_map: Dict[str, int], max_len: int) -> Tuple[List[int], int]:
    """Encodes a caption as ``<start> tokens <end> <pad>...`` and returns it with its length."""
    encoded = [word_map["<start>"]]
    encoded.extend(word_map.get(token, word_map["<unk>"]) for token in tokens)
    encoded.append(word_map["<end>"])
    encoded.extend([word_map["<pad>"]] * (max_len - len(tokens)))
    return encoded, len(tokens) + 2


def _dump(path: Path, payload) -> None:
    """Writes ``payload`` as compact JSON."""
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


def create_input_files(dataset: str, karpathy_json_path: str, image_folder: str, captions_per_image: int,
                       min_word_freq: int, output_folder: str, max_len: int = 100) -> None:
    """Writes ``WORDMAP_*`` and ``{TRAIN,VAL,TEST}_{NAMES,CAPTIONS,CAPLENS}_*`` files.

    Args:
        dataset: Dataset name used as the prefix of the output base name.
        karpathy_json_path: Annotation file with ``images[].{filename, split, sentences[].tokens}``.
        image_folder: The ``images`` folder; every image pair must exist there.
        captions_per_image: Captions sampled per image pair.
        min_word_freq: Words must occur more than this many times to enter the vocabulary.
        output_folder: Folder that receives the files.
        max_len: Longest caption, in tokens, that is kept.
    """
    json_path = Path(karpathy_json_path)
    image_root = Path(image_folder)
    output_root = Path(output_folder)
    output_root.mkdir(parents=True, exist_ok=True)

    with json_path.open("r", encoding="utf-8") as f:
        images = json.load(f)["images"]

    split_entries = {"TRAIN": [], "VAL": [], "TEST": []}
    word_freq = Counter()
    for record in images:
        image_name = str(record["filename"]).replace(".tiff", "")
        captions = []
        for sentence in record.get("sentences", []):
            tokens = sentence.get("tokens", [])
            word_freq.update(tokens)
            if len(tokens) <= max_len:
                captions.append(tokens)
        if not captions:
            continue
        split = normalize_split(record["split"])
        filepath = record.get("filepath")
        if filepath is not None and normalize_split(filepath) != split:
            raise ValueError(f"Split/filepath mismatch for '{record['filename']}': "
                             f"split={record['split']}, filepath={filepath}")
        check_image_dirs(image_root, split, image_name)
        split_entries[split].append((image_name, captions))

    base_filename = f"{dataset}_{captions_per_image}_cap_per_img_{min_word_freq}_min_word_freq"
    word_map = build_word_map(word_freq, min_word_freq)
    _dump(output_root / f"WORDMAP_{base_filename}.json", word_map)

    rng = Random(123)
    for split in ("TRAIN", "VAL", "TEST"):
        image_names, encoded_captions, caption_lengths = [], [], []
        for image_name, captions in split_entries[split]:
            if len(captions) < captions_per_image:
                sampled = captions + [rng.choice(captions) for _ in range(captions_per_image - len(captions))]
            else:
                sampled = rng.sample(captions, k=captions_per_image)
            image_names.append(image_name)
            for tokens in sampled:
                encoded, length = encode_caption(tokens, word_map, max_len)
                encoded_captions.append(encoded)
                caption_lengths.append(length)
        _dump(output_root / f"{split}_NAMES_{base_filename}.json", image_names)
        _dump(output_root / f"{split}_CAPTIONS_{base_filename}.json", encoded_captions)
        _dump(output_root / f"{split}_CAPLENS_{base_filename}.json", caption_lengths)
        print(f"[create_input_files] {split}: {len(image_names)} images, {len(encoded_captions)} captions")
