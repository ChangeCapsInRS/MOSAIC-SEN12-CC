"""ROUGE-L metric (Lin and Hovy, 2004).

Adapted from coco-caption (Ramakrishna Vedantam, 2015).
"""

import numpy as np


def my_lcs(string, sub):
    """Returns the length of the longest common subsequence of two token lists."""
    if len(string) < len(sub):
        sub, string = string, sub
    lengths = [[0 for _ in range(0, len(sub) + 1)] for _ in range(0, len(string) + 1)]
    for j in range(1, len(sub) + 1):
        for i in range(1, len(string) + 1):
            if string[i - 1] == sub[j - 1]:
                lengths[i][j] = lengths[i - 1][j - 1] + 1
            else:
                lengths[i][j] = max(lengths[i - 1][j], lengths[i][j - 1])
    return lengths[len(string)][len(sub)]


class Rouge:
    """Computes the LCS-based F-measure ROUGE-L with ``beta = 1.2``."""

    def __init__(self):
        self.beta = 1.2

    def calc_score(self, candidate, refs):
        """Scores one candidate against its references.

        Args:
            candidate: Single-element list with the candidate string.
            refs: List of reference strings.

        Returns:
            The ROUGE-L score of the candidate.
        """
        assert len(candidate) == 1
        assert len(refs) > 0
        prec = []
        rec = []
        token_c = candidate[0].split(" ")
        for reference in refs:
            token_r = reference.split(" ")
            lcs = my_lcs(token_r, token_c)
            prec.append(lcs / float(len(token_c)))
            rec.append(lcs / float(len(token_r)))
        prec_max = max(prec)
        rec_max = max(rec)
        if prec_max != 0 and rec_max != 0:
            return ((1 + self.beta ** 2) * prec_max * rec_max) / float(rec_max + self.beta ** 2 * prec_max)
        return 0.0

    def compute_score(self, references, hypotheses):
        """Scores hypotheses against references.

        Args:
            references: Per-image lists of reference strings.
            hypotheses: Per-image single-element lists with the hypothesis string.

        Returns:
            ``(mean_score, per_image_scores)``.
        """
        score = []
        for hypo, ref in zip(hypotheses, references):
            score.append(self.calc_score(hypo, ref))
            assert type(hypo) is list and len(hypo) == 1
            assert type(ref) is list and len(ref) > 0
        return np.mean(np.array(score)), np.array(score)

    def method(self):
        """Returns the metric name."""
        return "Rouge"
