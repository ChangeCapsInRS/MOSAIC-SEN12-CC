"""METEOR 1.5 wrapper.

Adapted from coco-caption (Xinlei Chen, 2015). Requires Java and
``meteor-1.5.jar`` with its ``data/`` folder next to this file.
"""

import os
import subprocess
import threading

METEOR_JAR = "meteor-1.5.jar"


class Meteor:
    """Scores captions with a persistent METEOR 1.5 process."""

    def __init__(self):
        self.env = os.environ
        self.env["LC_ALL"] = "en_US.UTF_8"
        self.meteor_cmd = ["java", "-jar", "-Xmx2G", "-Duser.language=en", "-Duser.country=US", METEOR_JAR,
                           "-", "-", "-stdio", "-l", "en", "-norm"]
        self.meteor_p = subprocess.Popen(self.meteor_cmd, cwd=os.path.dirname(os.path.abspath(__file__)),
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                         env=self.env, universal_newlines=True, bufsize=1)
        self.lock = threading.Lock()

    def compute_score(self, gts, res):
        """Scores hypotheses against references.

        Args:
            gts: Per-image lists of reference strings.
            res: Per-image single-element lists with the hypothesis string.

        Returns:
            ``(corpus_score, per_image_scores)``.
        """
        scores = []
        eval_line = "EVAL"
        with self.lock:
            for i in range(len(res)):
                assert len(res[i]) == 1
                stat = self._stat(res[i][0], gts[i])
                eval_line += " ||| {}".format(stat)
            self.meteor_p.stdin.write(eval_line + "\n")
            for _ in range(len(res)):
                scores.append(float(self.meteor_p.stdout.readline().strip()))
            final_score = float(self.meteor_p.stdout.readline().strip())
        return final_score, scores

    def method(self):
        """Returns the metric name."""
        return "METEOR"

    def _stat(self, hypothesis_str, reference_list):
        """Returns the sufficient statistics METEOR computes for one segment."""
        hypothesis_str = hypothesis_str.replace("|||", "").replace("  ", " ")
        score_line = " ||| ".join(("SCORE", " ||| ".join(reference_list), hypothesis_str))
        self.meteor_p.stdin.write(score_line + "\n")
        return self.meteor_p.stdout.readline().strip()

    def __del__(self):
        """Stops the METEOR process."""
        with self.lock:
            self.meteor_p.stdin.close()
            self.meteor_p.kill()
            self.meteor_p.wait()
