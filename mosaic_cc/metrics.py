"""Captioning metrics on encoded captions.

Hypotheses and references are scored as strings of word ids, exactly as in
the paper. SPICE converts the ids back to words with the word map, because
its scene-graph parser needs text.
"""

from typing import Dict, Sequence

from eval_func.bleu.bleu import Bleu
from eval_func.cider.cider import Cider
from eval_func.meteor.meteor import Meteor
from eval_func.rouge.rouge import Rouge
from eval_func.spice.spice import Spice

METRIC_NAMES = ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4", "METEOR", "ROUGE_L", "CIDEr", "SPICE"]


def get_eval_score(references: Sequence[Sequence[Sequence[int]]], hypotheses: Sequence[Sequence[int]],
                   word_map: Dict[str, int], verbose: bool = True) -> Dict[str, float]:
    """Computes BLEU-1..4, METEOR, ROUGE-L, CIDEr-D and SPICE.

    Args:
        references: For each image, a list of reference captions as id lists.
        hypotheses: For each image, the generated caption as an id list.
        word_map: Word map used to encode the captions.
        verbose: Whether to print each metric as it is computed.

    Returns:
        A mapping from metric name to corpus-level score in [0, 1]
        (CIDEr-D in [0, 10]).
    """
    scorers = [
        (Bleu(4), ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4"]),
        (Meteor(), "METEOR"),
        (Rouge(), "ROUGE_L"),
        (Cider(), "CIDEr"),
        (Spice(word_map), "SPICE"),
    ]
    hypo = [[" ".join(str(x) for x in h)] for h in hypotheses]
    ref = [[" ".join(str(x) for x in r) for r in refs] for refs in references]

    scores: Dict[str, float] = {}
    for scorer, names in scorers:
        score, _ = scorer.compute_score(ref, hypo)
        if isinstance(names, list):
            scores.update((name, float(value)) for name, value in zip(names, score))
        else:
            scores[names] = float(score)
        if verbose:
            print(f"{names} {score}")
    return scores


def s_star_m(scores: Dict[str, float]) -> float:
    """Returns S*m, the mean of BLEU-4, METEOR, ROUGE-L, CIDEr-D and SPICE."""
    return (scores["Bleu_4"] + scores["METEOR"] + scores["ROUGE_L"] + scores["CIDEr"] + scores["SPICE"]) / 5.0
