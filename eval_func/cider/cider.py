"""CIDEr-D wrapper.

Adapted from coco-caption (Ramakrishna Vedantam and Tsung-Yi Lin, 2015); see
Vedantam, Zitnick and Parikh, "CIDEr: Consensus-based Image Description
Evaluation", CVPR 2015.
"""

from .cider_scorer import CiderScorer


class Cider:
    """Computes CIDEr-D over 1- to n-grams with a Gaussian length penalty.

    Args:
        n: Highest n-gram order.
        sigma: Standard deviation of the length penalty.
    """

    def __init__(self, n=4, sigma=6.0):
        self._n = n
        self._sigma = sigma

    def compute_score(self, gts, res):
        """Scores hypotheses against references.

        Args:
            gts: Per-image lists of reference strings.
            res: Per-image single-element lists with the hypothesis string.

        Returns:
            ``(corpus_score, per_image_scores)``.
        """
        cider_scorer = CiderScorer(n=self._n, sigma=self._sigma)
        for hypo, ref in zip(res, gts):
            assert type(hypo) is list and len(hypo) == 1
            assert type(ref) is list and len(ref) > 0
            cider_scorer += (hypo[0], ref)
        return cider_scorer.compute_score()

    def method(self):
        """Returns the metric name."""
        return "CIDEr"
