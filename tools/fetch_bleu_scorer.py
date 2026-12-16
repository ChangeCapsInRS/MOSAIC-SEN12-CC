"""Downloads ``bleu_scorer.py`` of the COCO caption evaluation toolkit into ``eval_func/bleu/``.

The file carries David Chiang's original notice ("Do not redistribute without
permission from the author"), so it is not shipped with this repository. This
tool fetches it from pycocoevalcap at a fixed commit and checks its SHA-256.
Run it once before evaluating or training.

Example:
    python tools/fetch_bleu_scorer.py
"""

import hashlib
import os
import urllib.request

COMMIT = "a24f74c408c918f1f4ec34e9514bc8a76ce41ffd"
URL = f"https://raw.githubusercontent.com/salaniz/pycocoevalcap/{COMMIT}/bleu/bleu_scorer.py"
SHA256 = "413ccfef71b88c5f11d25d05fdcf08625a1559338ffbb7c2787e800116eaecdd"
TARGET = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval_func", "bleu",
                      "bleu_scorer.py")


def main() -> None:
    """Downloads the file, checks its digest and writes it next to ``bleu.py``."""
    with urllib.request.urlopen(URL, timeout=60) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"SHA-256 mismatch for {URL}: {digest}")
    with open(TARGET, "wb") as f:
        f.write(data)
    print(f"Wrote {TARGET}")


if __name__ == "__main__":
    main()
