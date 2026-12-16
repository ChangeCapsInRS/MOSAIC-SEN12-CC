"""Corpus BLEU-1..4 wrapper.

Adapted from coco-caption (Hao Fang and Tsung-Yi Lin, 2015).
"""

try:
    from .bleu_scorer import BleuScorer
except ImportError as error:
    raise ImportError("eval_func/bleu/bleu_scorer.py is missing; download it with "
                      "`python tools/fetch_bleu_scorer.py`.") from error


class Bleu:
    """Computes BLEU-1 to BLEU-n with the "closest" reference length.

    Args:
        n: Highest n-gram order.
    """

    def __init__(self, n=4):
        self._n = n

    def compute_score(self, gts, res):
        """Scores hypotheses against references.

        Args:
            gts: Per-image lists of reference strings.
            res: Per-image single-element lists with the hypothesis string.

        Returns:
            ``(scores, per_image_scores)`` where ``scores`` has one value per n-gram order.
        """
        bleu_scorer = BleuScorer(n=self._n)
        for hypo, ref in zip(res, gts):
            assert type(hypo) is list and len(hypo) == 1
            assert type(ref) is list and len(ref) >= 1
            bleu_scorer += (hypo[0], ref)
        return bleu_scorer.compute_score(option="closest", verbose=1)

    def method(self):
        """Returns the metric name."""
        return "Bleu"
