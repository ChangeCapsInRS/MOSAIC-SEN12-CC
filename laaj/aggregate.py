"""Averages LaaJ scores over several training runs.

Each argument is a ``llmjudge_per_sample_<SPLIT>.json`` file written by
``judge.py`` for one run. The script prints the mean ``judge_overall_0_100``
of every run, per category and overall, and the mean over runs, which is the
LaaJ value reported in the paper.

Example:
    python laaj/aggregate.py laaj_outputs/run1/llmjudge_per_sample_TEST.json \\
        laaj_outputs/run2/llmjudge_per_sample_TEST.json laaj_outputs/run3/llmjudge_per_sample_TEST.json
"""

import argparse
import json
from statistics import mean, pstdev
from typing import Dict, List

CATEGORIES = ["FL", "WF", "WET", "AG", "UR", "GL", "GF", "NO"]


def run_scores(path: str) -> Dict[str, float]:
    """Returns the mean overall score of one run, in total and per category."""
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    scores = [float(r.get("judge_overall_0_100", 0) or 0) for r in rows]
    result = {"overall": mean(scores), "n": len(scores)}
    for cat in CATEGORIES:
        values = [float(r.get("judge_overall_0_100", 0) or 0) for r in rows
                  if str(r.get("category") or "").upper() == cat]
        if values:
            result[cat] = mean(values)
    return result


def main() -> None:
    """Prints per-run and averaged LaaJ scores and optionally writes them as JSON."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("per_sample", nargs="+", help="llmjudge_per_sample_<SPLIT>.json of each run")
    parser.add_argument("--output", default=None, help="optional JSON file for the summary")
    args = parser.parse_args()

    runs: List[Dict[str, float]] = [run_scores(p) for p in args.per_sample]
    for path, r in zip(args.per_sample, runs):
        print(f"{r['overall']:.2f}  (n={r['n']})  {path}")
    keys = ["overall"] + [c for c in CATEGORIES if all(c in r for r in runs)]
    summary = {k: {"mean": mean(r[k] for r in runs), "std": pstdev([r[k] for r in runs])} for k in keys}
    print(f"LaaJ over {len(runs)} runs: {summary['overall']['mean']:.2f} (std {summary['overall']['std']:.2f})")
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump({"runs": dict(zip(args.per_sample, runs)), "summary": summary}, f, indent=2)


if __name__ == "__main__":
    main()
