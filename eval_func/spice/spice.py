"""SPICE 1.0 wrapper for captions encoded as word ids.

Adapted from coco-caption. Requires Java 8 or later and ``spice-1.0.jar``
with its ``lib/`` folder next to this file. Temporary files are written to
``tmp/`` in this folder.
"""

import json
import os
import subprocess
import tempfile

import numpy as np

SPICE_JAR = "spice-1.0.jar"
TEMP_DIR = "tmp"


class Spice:
    """Computes SPICE after converting word ids back to words.

    Args:
        word_map: Word map that encodes the captions passed to ``compute_score``.
    """

    def __init__(self, word_map):
        self.word_map = word_map

    @staticmethod
    def float_convert(obj):
        """Converts a SPICE score to float, mapping missing values to NaN."""
        try:
            return float(obj)
        except (TypeError, ValueError):
            return np.nan

    def convert2words(self, hypotheses, references):
        """Turns id strings into word strings.

        Args:
            hypotheses: Per-image single-element lists with an id string.
            references: Per-image lists of id strings.

        Returns:
            ``(hypotheses, references)`` with words instead of ids.
        """
        inverse = {}
        for word, idx in self.word_map.items():
            inverse.setdefault(idx, word)

        def convert_sentence(sentence):
            """Maps a space-separated id string to words."""
            return " ".join(inverse[int(idx)] for idx in sentence.split())

        converted_hypo = [[convert_sentence(item[0])] for item in hypotheses]
        converted_ref = [[convert_sentence(s) for s in item] for item in references]
        return converted_hypo, converted_ref

    def compute_score(self, gts, res):
        """Scores hypotheses against references.

        Args:
            gts: Per-image lists of reference id strings.
            res: Per-image single-element lists with the hypothesis id string.

        Returns:
            ``(mean_f_score, per_image_scores)``.
        """
        converted_hypo, converted_ref = self.convert2words(res, gts)
        input_data = []
        for image_id, (hypo, ref) in enumerate(zip(converted_hypo, converted_ref)):
            assert type(hypo) is list and len(hypo) == 1
            assert type(ref) is list and len(ref) >= 1
            input_data.append({"image_id": str(image_id), "test": hypo[0], "refs": ref})

        cwd = os.path.dirname(os.path.abspath(__file__))
        temp_dir = os.path.join(cwd, TEMP_DIR)
        os.makedirs(temp_dir, exist_ok=True)
        in_file = tempfile.NamedTemporaryFile(delete=False, dir=temp_dir)
        in_file.write(json.dumps(input_data, indent=2).encode("utf-8"))
        in_file.close()
        out_file = tempfile.NamedTemporaryFile(delete=False, dir=temp_dir)
        out_file.close()

        spice_cmd = ["java", "-jar", "-Xmx8G", SPICE_JAR, in_file.name, "-out", out_file.name, "-subset", "-silent"]
        subprocess.check_call(spice_cmd, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

        with open(out_file.name) as data_file:
            results = json.load(data_file)
        os.remove(in_file.name)
        os.remove(out_file.name)

        spice_scores = [self.float_convert(item["scores"]["All"]["f"]) for item in results]
        per_image = [{category: {k: self.float_convert(v) for k, v in score_tuple.items()}
                      for category, score_tuple in item["scores"].items()} for item in results]
        return np.mean(np.array(spice_scores)), per_image

    def method(self):
        """Returns the metric name."""
        return "SPICE"
