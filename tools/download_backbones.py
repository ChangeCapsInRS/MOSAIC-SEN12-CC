"""Downloads the BigEarthNet v2.0 ResNet-101 backbones needed to train from scratch.

The backbones are published by BIFOLD / TU Berlin under the MIT license and
are not redistributed with this code. Each repository is fetched at the
revision that was checked against the weights used in the paper; the files are
placed in ``<output_dir>/<repository name>/``, where ``train/train.py`` looks for
them (``--backbone_path`` or ``MOSAIC_BACKBONE_DIR`` override the location).

Example:
    python tools/download_backbones.py --output_dir BigEarthnetModels --modality ms_sar
"""

import argparse
import hashlib
import os

#: Repository, pinned revision and SHA-256 of ``model.safetensors`` per modality.
BACKBONES = {
    "ms_sar": ("BIFOLD-BigEarthNetv2-0/resnet101-all-v0.1.1", "f86b18794d1dafee80acf558c4eed2c85e87d6b0",
               "b1dd7f5d58c5729de8feb864e8774b1606f84272b6627afd610da5bcbc0a0c17"),
    "ms": ("BIFOLD-BigEarthNetv2-0/resnet101-s2-v0.1.1", "c1ececbd3f44413930ae236aa4b86cc3176582bf",
           "3e9760aa6b2937f8fc476cd4b700903c594a4d8d647b2293db7911e02dbb093c"),
    "sar": ("BIFOLD-BigEarthNetv2-0/resnet101-s1-v0.1.1", "0435c65afc0a535ec143b24e7fa94a7b2ce03c13",
            "5ce823ba88c5930171522f74a109b10cbb115b6afbc01f5e2d265d208f848b60"),
}


def sha256(path: str) -> str:
    """Returns the hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    """Downloads and checks the requested backbones."""
    from huggingface_hub import hf_hub_download

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output_dir", default="BigEarthnetModels", help="folder that receives the backbones")
    parser.add_argument("--modality", nargs="+", default=["ms_sar"], choices=list(BACKBONES),
                        help="modalities whose backbones are downloaded (default: ms_sar, used by DiME-TGF; ms "
                             "and sar are used by the MS Only and SAR Only variants of experiments/run.py)")
    args = parser.parse_args()
    for modality in args.modality:
        repo, revision, expected = BACKBONES[modality]
        local_dir = os.path.join(args.output_dir, repo.split("/")[-1])
        for filename in ("model.safetensors", "config.json"):
            hf_hub_download(repo, filename, revision=revision, local_dir=local_dir)
        weights = os.path.join(local_dir, "model.safetensors")
        if sha256(weights) != expected:
            raise RuntimeError(f"SHA-256 mismatch for {weights}")
        print(f"{modality}: {repo}@{revision[:8]} -> {weights}")


if __name__ == "__main__":
    main()
