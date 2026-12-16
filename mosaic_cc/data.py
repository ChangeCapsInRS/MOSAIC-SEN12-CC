"""Dataset loading for MOSAIC-SEN12-CC.

The images and the annotation file are read from the dataset folder; the
word map and the encoded split files written by ``tools/create_input_files.py``
are read from a separate prepared folder::

    <data_folder>/MOSAIC-SEN12-CC.json
    <data_folder>/images/{SPLIT}/A/<id>_S2_before/<id>_S2_before_<band>.tiff
    <data_folder>/images/{SPLIT}/A/<id>_S1_before/<id>_S1_before_<band>.tiff
    <data_folder>/images/{SPLIT}/B/<id>_S2_after/<id>_S2_after_<band>.tiff
    <data_folder>/images/{SPLIT}/B/<id>_S1_after/<id>_S1_after_<band>.tiff
    <prepared_folder>/WORDMAP_{data_name}.json
    <prepared_folder>/{SPLIT}_NAMES_{data_name}.json
    <prepared_folder>/{SPLIT}_CAPTIONS_{data_name}.json
    <prepared_folder>/{SPLIT}_CAPLENS_{data_name}.json
"""

import json
import os
from typing import Dict, List, Optional, Sequence

import cv2
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset

MS_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B11", "B12", "B8A"]
SAR_BANDS = ["VH", "VV"]
SPECIAL_TOKENS = ("<start>", "<end>", "<pad>")

#: Phrases that mark a no-change caption, written as decoded word strings with a trailing space.
NO_CHANGE_CAPTIONS = [
    "the scene is the same as before ",
    "there is no difference ",
    "two scenes seem identical ",
    "no change has occurred ",
    "almost nothing has changed ",
]


def load_json(path: str):
    """Reads a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_word_map(prepared_folder: str, data_name: str) -> Dict[str, int]:
    """Loads ``WORDMAP_{data_name}.json`` from ``prepared_folder``."""
    return load_json(os.path.join(prepared_folder, f"WORDMAP_{data_name}.json"))


class CaptionDataset(Dataset):
    """Bitemporal Sentinel-2 / Sentinel-1 image pairs with encoded captions.

    Every sample is one caption of one image pair. An image pair is kept only
    if all MS and SAR band files exist for both dates, whatever the modality,
    so the three modalities see the same samples.

    Sentinel-2 digital numbers are divided by 2**14. Sentinel-1 backscatter in
    dB is clipped to [-50, 5] and mapped linearly to [0, 1].

    Args:
        data_folder: Dataset folder with ``images/``.
        prepared_folder: Folder with the split files written by
            ``tools/create_input_files.py``.
        data_name: Base name shared by the split files.
        split: ``TRAIN``, ``VAL`` or ``TEST``.
        modality: ``ms_sar`` (12 bands), ``ms`` (10 bands) or ``sar`` (2 bands).

    Items:
        For ``TRAIN``: ``(images, caption, caplen)``. For ``VAL`` and ``TEST``:
        ``(images, caption, caplen, all_captions)``. ``images`` has shape
        ``(2, channels, 480, 480)`` with the pre-event image first.
    """

    def __init__(self, data_folder: str, prepared_folder: str, data_name: str, split: str,
                 modality: str = "ms_sar"):
        if split not in {"TRAIN", "VAL", "TEST"}:
            raise ValueError(f"Unknown split: {split}")
        if modality not in {"ms_sar", "ms", "sar"}:
            raise ValueError(f"Unknown modality: {modality}")
        self.data_folder = data_folder
        self.prepared_folder = prepared_folder
        self.data_name = data_name
        self.split = split
        self.load_ms = modality in ("ms_sar", "ms")
        self.load_sar = modality in ("ms_sar", "sar")

        all_image_names = load_json(os.path.join(prepared_folder, f"{split}_NAMES_{data_name}.json"))
        all_captions = load_json(os.path.join(prepared_folder, f"{split}_CAPTIONS_{data_name}.json"))
        all_caplens = load_json(os.path.join(prepared_folder, f"{split}_CAPLENS_{data_name}.json"))
        if len(all_captions) % len(all_image_names) != 0:
            raise ValueError("The number of captions is not a multiple of the number of images.")
        self.cpi = len(all_captions) // len(all_image_names)

        self.img_root = os.path.join(data_folder, "images", split)
        self.invalid_report: Dict[str, List[str]] = {}
        valid_indices = []
        for idx, name in enumerate(all_image_names):
            missing = [path for path in self._band_paths(name, MS_BANDS + SAR_BANDS) if not os.path.isfile(path)]
            if missing:
                self.invalid_report[name] = [os.path.relpath(p, self.img_root) for p in missing]
            else:
                valid_indices.append(idx)

        self.image_names = [all_image_names[i] for i in valid_indices]
        self.captions = []
        self.caplens = []
        for idx in valid_indices:
            self.captions.extend(all_captions[idx * self.cpi:(idx + 1) * self.cpi])
            self.caplens.extend(all_caplens[idx * self.cpi:(idx + 1) * self.cpi])
        self.dataset_size = len(self.captions)

        print(f"[CaptionDataset] {split} | images={len(all_image_names)} valid={len(self.image_names)} "
              f"invalid={len(self.invalid_report)} captions_per_image={self.cpi} samples={self.dataset_size}")

    def _band_paths(self, name: str, bands: Sequence[str]) -> List[str]:
        """Returns the before and after file paths of ``bands`` for one image pair."""
        paths = []
        for band in bands:
            sensor = "S2" if band in MS_BANDS else "S1"
            for side, when in (("A", "before"), ("B", "after")):
                folder = f"{name}_{sensor}_{when}"
                paths.append(os.path.join(self.img_root, side, folder, f"{folder}_{band}.tiff"))
        return paths

    def _read_stack(self, name: str, sensor: str, when: str, bands: Sequence[str]) -> List[torch.Tensor]:
        """Reads the bands of one sensor and date as a list of ``(1, H, W)`` tensors."""
        side = "A" if when == "before" else "B"
        out = []
        for band in bands:
            path = os.path.join(self.img_root, side, f"{name}_{sensor}_{when}", f"{name}_{sensor}_{when}_{band}.tiff")
            image = cv2.imread(path, cv2.IMREAD_ANYDEPTH)
            if image is None:
                raise RuntimeError(f"Unreadable file: {path}")
            out.append(TF.to_tensor(image))
        return out

    def _load_pair(self, name: str) -> torch.Tensor:
        """Loads and normalises the pre- and post-event images of one pair."""
        images = []
        for when in ("before", "after"):
            channels = []
            if self.load_ms:
                ms = torch.cat(self._read_stack(name, "S2", when, MS_BANDS), 0).float()
                channels.append(ms / (2 ** 14))
            if self.load_sar:
                sar = torch.cat(self._read_stack(name, "S1", when, SAR_BANDS), 0).float()
                sar = torch.clamp(sar, min=-50, max=5)
                channels.append((sar + 50) / 55)
            images.append(torch.cat(channels, 0))
        return torch.stack(images, 0)

    def __len__(self) -> int:
        """Number of (image pair, caption) samples."""
        return self.dataset_size

    def __getitem__(self, i: int):
        """Returns sample ``i``; see the class docstring for the item layout."""
        img_pos = i // self.cpi
        images = self._load_pair(self.image_names[img_pos])
        caption = torch.LongTensor(self.captions[i])
        caplen = torch.LongTensor([self.caplens[i]])
        if self.split == "TRAIN":
            return images, caption, caplen
        base = img_pos * self.cpi
        all_captions = torch.LongTensor(self.captions[base:base + self.cpi])
        return images, caption, caplen, all_captions


class ReferenceRecoder:
    """Re-encodes reference captions from the dataset word map into a model word map.

    The released checkpoints use the 647-token word map of the original
    pipeline, while the split files are encoded with the 643-token release
    word map. Words that are ``<unk>`` in the release encoding are restored
    from the raw tokens in the annotation file (a raw caption of the same
    length that agrees on every other position), so the references match the
    ones the checkpoints were evaluated with.

    Args:
        dataset_word_map: Word map of the split files.
        model_word_map: Word map of the model.
        annotations_path: Path to ``MOSAIC-SEN12-CC.json``; if ``None``,
            ``<unk>`` tokens are kept.
    """

    def __init__(self, dataset_word_map: Dict[str, int], model_word_map: Dict[str, int],
                 annotations_path: Optional[str] = None):
        self.dataset_inv = {v: k for k, v in dataset_word_map.items()}
        self.dataset_special = {dataset_word_map[t] for t in ("<start>", "<end>", "<pad>")}
        self.model_word_map = model_word_map
        self.raw_captions: Dict[str, List[List[str]]] = {}
        if annotations_path:
            for record in load_json(annotations_path)["images"]:
                name = str(record["filename"]).replace(".tiff", "")
                self.raw_captions[name] = [s["tokens"] for s in record.get("sentences", [])]

    def _restore(self, name: str, words: List[str]) -> List[str]:
        """Replaces ``<unk>`` tokens with the matching raw caption tokens when possible."""
        if "<unk>" not in words:
            return words
        for raw in self.raw_captions.get(name, []):
            if len(raw) == len(words) and all(w == "<unk>" or w == r for w, r in zip(words, raw)):
                return list(raw)
        return words

    def __call__(self, name: str, references: List[List[int]]) -> List[List[int]]:
        """Re-encodes the references of one image.

        Args:
            name: Image identifier.
            references: Captions encoded with the dataset word map; ``<start>``,
                ``<end>`` and ``<pad>`` are removed.

        Returns:
            The references encoded with the model word map.
        """
        unk = self.model_word_map["<unk>"]
        out = []
        for ref in references:
            words = self._restore(name, [self.dataset_inv[t] for t in ref if t not in self.dataset_special])
            out.append([self.model_word_map.get(w, unk) for w in words])
        return out

    def recode_padded(self, name: str, caption: List[int]) -> List[int]:
        """Re-encodes one padded training caption, keeping its length and layout.

        Args:
            name: Image identifier.
            caption: ``<start>``, words, ``<end>`` and ``<pad>`` tokens in the
                dataset word map.

        Returns:
            The same caption in the model word map, padded to the same length.
        """
        words = self(name, [caption])[0]
        m = self.model_word_map
        encoded = [m["<start>"]] + words + [m["<end>"]]
        return encoded + [m["<pad>"]] * (len(caption) - len(encoded))
