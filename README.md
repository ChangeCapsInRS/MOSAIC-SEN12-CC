<h1 align="center"><a href="https://doi.org/10.1109/LGRS.2026.3687910">Change Captioning Meets SAR Imagery: A Multimodal Dataset and Bitemporal Modeling Framework</a></h1>

<p align="center">
  <a href="https://avesis.yildiz.edu.tr/17316">Enes Ozelbas</a> ·
  <a href="https://avesis.yildiz.edu.tr/amasyali">M. Fatih Amasyali</a> ·
  <a href="https://avesis.yildiz.edu.tr/ackaraca">Ali Can Karaca</a>
</p>

<p align="center">
  <a href="https://avesis.yildiz.edu.tr/arastirma-grubu/mosaic">MOSAIC Research Lab</a>
</p>

<p align="center">
  <b>Published in IEEE Geoscience and Remote Sensing Letters (GRSL), vol. 23, 2026, Art. no. 4008105</b><br>
  📄 DOI: <a href="https://doi.org/10.1109/LGRS.2026.3687910">10.1109/LGRS.2026.3687910</a>
</p>

<p align="center">
  <a href="https://doi.org/10.1109/LGRS.2026.3687910"><img src="https://img.shields.io/badge/DOI-10.1109%2FLGRS.2026.3687910-blue" alt="DOI"></a>
</p>

<p align="center">⭐ If you find this repository useful, please consider giving it a star.</p>

<p align="center">
  <img src="figures/overview.png" alt="Overview of the proposed DiME-TGF framework" width="100%"><br>
  <sub>Overview of DiME-TGF. Figure from the <a href="https://doi.org/10.1109/LGRS.2026.3687910">paper</a>, © 2026 IEEE.</sub>
</p>

**MOSAIC-SEN12-CC** is, to our knowledge, the first remote sensing change captioning (CC) dataset with
co-registered **Sentinel-2 multispectral (MS)** and **Sentinel-1 SAR** imagery. It extends
[MOSAIC-SEN2-CC](https://github.com/ChangeCapsInRS/MOSAIC-SEN2-CC) with SAR, so that SAR-based and multimodal
change captioning can be studied.

The proposed model, **DiME-TGF**, takes the joint 12-band MS + SAR input through a ResNet-101 pretrained on
BigEarthNet and replaces direct feature differencing between the pre- and post-event images:

- **Direction–Magnitude Encoding (DiME)** splits the temporal difference into a direction and a magnitude and
  recombines them with a learned gate into change tokens.
- **Temporal Gated Fusion (TGF)** forms a token-wise gated temporal memory for the caption decoder.

---

## Release contents

| Part | Where | Contents |
|---|---|---|
| 💻 Code | this repository | training, inference, evaluation, ablations, LLM-as-a-Judge |
| 🗂️ Dataset | Zenodo: [MOSAIC-SEN12-CC](https://zenodo.org/records/25238716) (DOI: 10.5281/zenodo.25238716) | `MOSAIC-SEN12-CC.json` and `images.zip` |
| Model | Hugging Face: [enesozelbas/DiME-TGF](https://huggingface.co/enesozelbas/DiME-TGF) | DiME-TGF weights and the training state for resuming |

```text
MOSAIC-SEN12-CC/
├── train/            # training, fine-tuning and resuming
├── test/             # inference and evaluation
├── experiments/      # ablation and single-sensor models
├── mosaic_cc/        # data loading, models, decoding, metrics
├── tools/            # data preparation and downloads
├── eval_func/        # captioning metrics
└── laaj/             # LLM-as-a-Judge
```

**Dataset (Zenodo):**

```text
MOSAIC-SEN12-CC/
├── MOSAIC-SEN12-CC.json           # annotations and split of every pair
└── images/
    ├── TRAIN/
    │   ├── A/                     # pre-event
    │   │   ├── <id>_S2_before/<id>_S2_before_{B02,...,B8A}.tiff
    │   │   └── <id>_S1_before/<id>_S1_before_{VH,VV}.tiff
    │   └── B/                     # post-event
    │       ├── <id>_S2_after/...
    │       └── <id>_S1_after/...
    ├── VAL/{A,B}/...
    └── TEST/{A,B}/...
```

---

## 🛰️ MOSAIC-SEN12-CC dataset

<p align="center">
  <img src="figures/dataset_overview.jpg" alt="Example pairs of each category with Sentinel-2 and Sentinel-1 images and five captions" width="100%"><br>
  <sub>One example per category with its five captions. MS images are shown as true-color RGB composites (B04, B03, B02) and SAR images as VV backscatter.</sub>
</p>

| | |
|---|---|
| Bitemporal pairs | **5,119** |
| Captions | 5 human-written captions per pair (25,595 in total) |
| Sentinel-2 MS | 10 bands: B02, B03, B04, B05, B06, B07, B08, B11, B12, B8A; `uint16`, 480 × 480 px at 10 m |
| Sentinel-1 SAR | 2 bands: VH, VV; backscatter in dB as `float64`, 480 × 480 px |
| Source products | Google Earth Engine `COPERNICUS/S2_SR` and `COPERNICUS/S1_GRD` |
| Splits (stratified 8:1:1) | TRAIN 4,094 · VAL 516 · TEST 509 pairs |
| Size | about 75 GB: TRAIN images 59.8 GB, VAL 7.6 GB, TEST 7.4 GB |

| Code | Category | Pairs | TRAIN / VAL / TEST |
|---|---|---:|---|
| WF | Wildfire | 684 | 547 / 69 / 68 |
| FL | Flood | 700 | 560 / 70 / 70 |
| GF | Green field | 700 | 561 / 70 / 69 |
| WET | Wetland | 700 | 560 / 70 / 70 |
| AG | Agricultural | 396 | 316 / 41 / 39 |
| UR | Urban | 438 | 349 / 46 / 43 |
| GL | Glacier | 316 | 254 / 31 / 31 |
| NO | No change | 1,185 | 947 / 119 / 119 |

Each record of `MOSAIC-SEN12-CC.json` (`images[]`) holds the sample id (for example `WF_37`), split, category, change
flag and five captions (`sentences[]` with `raw` and `tokens`). Captions are released as annotated and are not
lowercased.

> 🌍 The geographic coordinates and acquisition dates of the images are not used in this work. They will be
> released soon as part of the dataset.

---

## Getting started

### 1. Environment

```bash
git clone https://github.com/ChangeCapsInRS/MOSAIC-SEN12-CC.git
cd MOSAIC-SEN12-CC
conda create -n mosaic12 python=3.12
conda activate mosaic12
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python tools/fetch_bleu_scorer.py
```

The first `pip` command installs a CUDA build of PyTorch; see [pytorch.org](https://pytorch.org/get-started/locally/)
for other versions. The last command downloads the BLEU scorer, which is not redistributed here.

METEOR and SPICE need **Java 8 or later** and the jars that ship with
[pycocoevalcap](https://github.com/salaniz/pycocoevalcap):

```text
eval_func/
├── meteor/   meteor-1.5.jar, data/paraphrase-en.gz
└── spice/    spice-1.0.jar, lib/  (Stanford CoreNLP 3.6.0 jars)
```

### 2. Dataset

Once the dataset is available on Zenodo (DOI 10.5281/zenodo.25238716), download `images.zip` and
`MOSAIC-SEN12-CC.json` into the repository root, then:

```bash
unzip images.zip                      # creates MOSAIC-SEN12-CC/images/
mv MOSAIC-SEN12-CC.json MOSAIC-SEN12-CC/
```

### 3. Word map and split files

```bash
python tools/create_input_files.py --data_folder ./MOSAIC-SEN12-CC --output ./prepared
```

This writes the word map and the encoded split files to `./prepared/`. The defaults are the settings of the paper.

### 4. Inference with the released model

Download the weights and their word map from Hugging Face into `checkpoints/`:

```bash
hf download enesozelbas/DiME-TGF dime_tgf_seed1_v1.0.safetensors \
  WORDMAP_MOSAIC-SEN12-CC_5_cap_per_img_5_min_word_freq.json --local-dir checkpoints
python test/eval.py --checkpoint checkpoints/dime_tgf_seed1_v1.0.safetensors \
  --word_map checkpoints/WORDMAP_MOSAIC-SEN12-CC_5_cap_per_img_5_min_word_freq.json --split TEST
```

Metrics and captions are written to `eval_outputs/`; add `--no_metrics` to only generate captions.

> ⚠️ **Note:** The released model works only with its own word map from Hugging Face. It differs from the one that
> `tools/create_input_files.py` writes to `./prepared/`, although both files have the same name.

### 5. Training from scratch

```bash
python tools/download_backbones.py --output_dir BigEarthnetModels
python train/train.py --data_folder ./MOSAIC-SEN12-CC --prepared_folder ./prepared
```

The first command downloads the BigEarthNet-pretrained
[ResNet-101](https://huggingface.co/BIFOLD-BigEarthNetv2-0/resnet101-all-v0.1.1). The defaults are the paper settings:

- Adam, batch size 16, learning rate 5×10⁻⁵, dropout 0.5, seed 1.
- Up to 200 epochs with early stopping after 10 epochs without improvement; the learning rates are reduced after
  every 3 such epochs.
- The best model on VAL (S\*m, beam size 5) is evaluated on TEST.

Checkpoints, logs and TEST results are written to `runs/<date>_<n>/`. To train with the word map of
the released model, add `--word_map checkpoints/WORDMAP_MOSAIC-SEN12-CC_5_cap_per_img_5_min_word_freq.json`.

### 6. Fine-tuning and resuming

`--resume` continues from `last_checkpoint.pth` of a run or from the released training state:

```bash
hf download enesozelbas/DiME-TGF dime_tgf_seed1_v1.0_resume.safetensors \
  WORDMAP_MOSAIC-SEN12-CC_5_cap_per_img_5_min_word_freq.json --local-dir checkpoints
python train/train.py --resume checkpoints/dime_tgf_seed1_v1.0_resume.safetensors \
  --word_map checkpoints/WORDMAP_MOSAIC-SEN12-CC_5_cap_per_img_5_min_word_freq.json
```

Training continues from the best epoch of the released model, but does not repeat the original run step for step. To
fine-tune with fresh optimizers, pass `dime_tgf_seed1_v1.0.safetensors` to `--resume` instead.

### 7. Ablation and single-sensor models

| `--variant` | Row in the results table | Input |
|---|---|---|
| `de_mbf` | SAR & MS Joint Encoder (DE + MBF) | MS + SAR |
| `de_tgf` | DE + TGF | MS + SAR |
| `dime_mbf` | DiME + MBF | MS + SAR |
| `ms_only` | MS Only | MS |
| `sar_only` | SAR Only | SAR |

```bash
python tools/download_backbones.py --output_dir BigEarthnetModels --modality ms_sar ms sar
python experiments/run.py train --variant de_tgf --data_folder ./MOSAIC-SEN12-CC --prepared_folder ./prepared
python experiments/run.py eval --checkpoint runs/<run>/best_checkpoint.pth --split TEST
```

No checkpoints of these models are released.

### 8. Evaluation metrics

BLEU-1–4, METEOR, ROUGE-L, CIDEr-D, SPICE and S\*m = mean(BLEU-4, METEOR, ROUGE-L, CIDEr-D, SPICE).

### 9. LLM-as-a-Judge (LaaJ)

```bash
python laaj/judge.py --predictions eval_outputs/predictions_TEST.json --output_dir laaj_outputs/run1
python laaj/aggregate.py laaj_outputs/run1/llmjudge_per_sample_TEST.json laaj_outputs/run2/... laaj_outputs/run3/...
```

`Qwen/Qwen2.5-3B-Instruct` compares each caption with its five references using the rubric in
`laaj/prompts/specialized.txt`. The reported value is the mean overall score (0–100) over the TEST pairs and the 3
training runs.

---

## 📊 Results (TEST, 509 pairs, mean of 3 runs)

| Configuration | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | SPICE | S\*m | LaaJ |
|---|---|---|---|---|---|---|---|---|---|---|
| MS Only | 83.10 | 73.84 | 65.88 | 58.58 | 37.51 | 73.27 | 147.13 | **30.27** | 69.35 | 70.29 |
| SAR Only | 77.33 | 67.81 | 59.64 | 52.10 | 33.36 | 68.03 | 128.59 | 23.48 | 61.11 | 61.40 |
| SAR & MS Joint Encoder (DE + MBF) | **83.51** | **74.46** | 66.67 | 59.57 | 38.08 | 73.06 | 144.69 | 28.93 | 68.87 | 67.68 |
| MModalCC | 80.53 | 71.02 | 63.22 | 56.11 | 36.41 | 72.55 | 140.65 | 28.49 | 66.84 | 66.78 |
| DE + TGF | 82.90 | 73.61 | 65.69 | 58.47 | 37.55 | 73.07 | 146.52 | 28.63 | 68.85 | 69.74 |
| DiME + MBF | 83.12 | 74.11 | 66.73 | 59.74 | 37.28 | 73.04 | 141.55 | 27.72 | 67.87 | 67.23 |
| **DiME-TGF (Ours)** | 83.18 | 74.31 | **66.99** | **60.36** | **38.32** | **73.90** | **149.61** | 27.80 | **70.00** | **71.34** |

All scores are computed on the final released TEST split (509 pairs) with the checkpoints used in the paper.

[MModalCC](https://github.com/ChangeCapsInRS/SecondCC) is an adapted baseline and is not part of this code. The
[released model](https://huggingface.co/enesozelbas/DiME-TGF) is the paper run with the highest S\*m on TEST:

| Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | SPICE | S\*m |
|---|---|---|---|---|---|---|---|---|---|
| `dime_tgf_seed1_v1.0` | 83.81 | 74.71 | 67.22 | 60.38 | 38.61 | 74.46 | 149.69 | 28.06 | 70.24 |

---

## License

- **Dataset** (captions, annotations, image patches): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Code and model weights:** MIT, see [LICENSE](LICENSE), which also reproduces the MIT notice of
  a-PyTorch-Tutorial-to-Image-Captioning. `eval_func/` keeps the license of the COCO caption toolkit
  ([eval_func/LICENSE_coco-caption](eval_func/LICENSE_coco-caption)).
- The BLEU scorer fetched by `tools/fetch_bleu_scorer.py`, the METEOR, SPICE and Stanford CoreNLP jars and the
  BigEarthNet backbones are not redistributed here and follow their own licenses.

**Copernicus attribution.** Contains modified Copernicus Sentinel data, processed by the MOSAIC Research Lab, Yildiz
Technical University, accessed via Google Earth Engine. Use of Sentinel data is governed by the
[Copernicus Sentinel data terms](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice).

## Acknowledgements

This work is a product of the [MOSAIC Research Lab](https://avesis.yildiz.edu.tr/arastirma-grubu/mosaic) at Yildiz Technical University.
It was supported by TÜBİTAK under Grant No. 122E666 within the 3501 Career Development Program.

We thank the authors of [BigEarthNet](https://bigearth.net/) for the dataset and the
[pretrained backbones](https://huggingface.co/BIFOLD-BigEarthNetv2-0), and the authors of
[RSICCformer](https://github.com/Chen-Yang-Liu/RSICC), whose work provides the DE and MBF modules of the comparison
models. The code also builds on
[a-PyTorch-Tutorial-to-Image-Captioning](https://github.com/sgrvinod/a-PyTorch-Tutorial-to-Image-Captioning), the
[COCO caption toolkit](https://github.com/tylin/coco-caption) and
[pycocoevalcap](https://github.com/salaniz/pycocoevalcap).

## Citation

```bibtex
@article{ozelbas2026sen12cc,
  author  = {Ozelbas, Enes and Amasyali, M. Fatih and Karaca, Ali Can},
  title   = {Change Captioning Meets {SAR} Imagery: A Multimodal Dataset and Bitemporal Modeling Framework},
  journal = {IEEE Geoscience and Remote Sensing Letters},
  volume  = {23},
  pages   = {4008105},
  year    = {2026},
  doi     = {10.1109/LGRS.2026.3687910}
}
```

Please also cite MOSAIC-SEN2-CC:

```bibtex
@article{tuzlupinar2025mosaic,
  author  = {Tuzlupinar, B. and Ozelbas, Enes and Amasyali, M. Fatih and Karaca, Ali Can},
  title   = {Introducing {MOSAIC-SEN2-CC}: A Multispectral Dataset and Adaptation Framework for Remote Sensing Change Captioning},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  volume  = {18},
  pages   = {25410--25426},
  year    = {2025},
  doi     = {10.1109/JSTARS.2025.3615113}
}
```
