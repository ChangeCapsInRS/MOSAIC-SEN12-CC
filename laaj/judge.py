"""LLM-as-a-Judge (LaaJ) scoring of generated change captions.

A local instruction-tuned LLM compares each generated caption with its five
references using the rubric in ``prompts/specialized.txt`` and returns
``change_coverage``, ``semantic_alignment`` and ``overall_score`` on a 0-5
scale. Scores are clipped to [0, 5], rescaled by 20 to 0-100, and outputs that
cannot be parsed count as 0. The LaaJ value reported in the paper is the mean
``judge_overall_0_100`` over the test split.

Input is a ``predictions_<SPLIT>.json`` file written by ``test/eval.py`` (a list of
records with ``hypothesis``, ``ref_1`` ... ``ref_5``, ``image_name`` and
``category``).

Example:
    python laaj/judge.py --predictions eval_outputs/predictions_TEST.json --output_dir laaj_outputs/dime_tgf
"""

import argparse
import ast
import csv
import gc
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, StoppingCriteria, StoppingCriteriaList

PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "specialized.txt"
STOP_STR = "<END_JSON>"
CATEGORIES = ["FL", "WF", "WET", "AG", "UR", "GL", "GF", "NO"]


def build_user_prompt(refs: List[str], hyp: str) -> str:
    """Formats the five references and the hypothesis as the user message."""
    r = refs + ["", "", "", "", ""]
    return ("<REFS>\n"
            f"1: {r[0]}\n2: {r[1]}\n3: {r[2]}\n4: {r[3]}\n5: {r[4]}\n"
            "</REFS>\n\n"
            f"<HYP>\n{hyp}\n</HYP>\n"
            "\nGenerate JSON response:")


def clean_caption(s: str) -> str:
    """Removes ``<unk>`` tokens and collapses whitespace."""
    return " ".join((s or "").replace("<unk>", "").strip().split())


def clip_0_5(value: Any) -> float:
    """Converts a judge score to a float in [0, 5] rounded to two decimals; invalid values become 0."""
    try:
        x = float(value)
    except (TypeError, ValueError, OverflowError):
        x = 0.0
    if math.isnan(x) or math.isinf(x):
        x = 0.0
    return float(round(max(0.0, min(5.0, x)), 2))


def to_0_100(x5: float) -> int:
    """Rescales a 0-5 score to an integer in [0, 100]."""
    if math.isnan(x5) or math.isinf(x5):
        return 0
    return max(0, min(100, int(round(float(x5) * 20.0))))


def _try_load_json(s: str) -> Optional[Dict[str, Any]]:
    """Parses a JSON object leniently (smart quotes, trailing commas, Python literals)."""
    s = (s or "").strip()
    if not s:
        return None
    s2 = s.replace("“", '"').replace("”", '"').replace("’", "'")
    s2 = re.sub(r",\s*([}\]])", r"\1", s2)
    try:
        obj = json.loads(s2)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        pass
    try:
        obj = ast.literal_eval(s2)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def extract_first_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Returns the first JSON object in ``text``, from a code block or by brace matching."""
    if not text:
        return None
    for pattern in (r"```json\s*(\{.*?\})\s*```", r"```\s*(\{.*?\})\s*```"):
        m = re.search(pattern, text, flags=re.S)
        if m:
            obj = _try_load_json(m.group(1))
            if obj is not None:
                return obj
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return _try_load_json(text[start:i + 1])
    return None


def parse_judge_output(raw_text: str) -> Tuple[float, float, float, str, bool]:
    """Extracts the scores and reasoning from one judge response.

    Returns:
        ``(change_coverage, semantic_alignment, overall, reasoning, parse_failed)``
        with scores on the 0-5 scale.
    """
    obj = extract_first_json_object(raw_text.split(STOP_STR)[0].strip())
    if obj and isinstance(obj.get("scores", {}), dict):
        sc = obj.get("scores", {})
        init = str(obj.get("initial_thought", "")).strip()
        crit = str(obj.get("self_correction", "")).strip()
        final = str(obj.get("final_reasoning", "")).strip() or str(obj.get("reasoning", "")).strip()
        return (clip_0_5(sc.get("change_coverage", 0)), clip_0_5(sc.get("semantic_alignment", 0)),
                clip_0_5(sc.get("overall_score", 0)), f"[INIT]: {init}\n[CRIT]: {crit}\n[FINAL]: {final}", False)
    return 0.0, 0.0, 0.0, "", True


class StopOnSubsequence(StoppingCriteria):
    """Stops generation once every sequence in the batch has emitted the stop token ids."""

    def __init__(self, stop_ids: List[int]):
        super().__init__()
        self.stop_ids_list = list(stop_ids)
        self.stop_ids_tensor: Optional[torch.Tensor] = None
        self.done: Optional[torch.Tensor] = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        """Returns ``True`` when all sequences are finished."""
        if input_ids is None or input_ids.numel() == 0 or not self.stop_ids_list:
            return False
        if input_ids.shape[1] < len(self.stop_ids_list):
            return False
        bsz, device = input_ids.shape[0], input_ids.device
        if self.stop_ids_tensor is None or self.stop_ids_tensor.device != device:
            self.stop_ids_tensor = torch.tensor(self.stop_ids_list, device=device, dtype=input_ids.dtype)
        if self.done is None or self.done.numel() != bsz or self.done.device != device:
            self.done = torch.zeros((bsz,), device=device, dtype=torch.bool)
        self.done |= (input_ids[:, -len(self.stop_ids_list):] == self.stop_ids_tensor).all(dim=1)
        return bool(self.done.all().item())


class BatchedJudge:
    """Greedy, batched generation with a Hugging Face causal LM.

    Args:
        model_id: Hugging Face model id.
        use_4bit: Load the model in 4-bit NF4 (requires ``bitsandbytes``).
    """

    def __init__(self, model_id: str, use_4bit: bool = False):
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            device_map = "auto"
        else:
            dtype = torch.float32
            device_map = "cpu"

        self.tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        self.tok.padding_side = "left"
        self.tok.truncation_side = "left"
        if self.tok.pad_token_id is None and self.tok.eos_token_id is not None:
            self.tok.pad_token = self.tok.eos_token

        kwargs: Dict[str, Any] = {"device_map": device_map, "low_cpu_mem_usage": True, "attn_implementation": "sdpa"}
        if use_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                               bnb_4bit_compute_dtype=dtype)
        else:
            kwargs["torch_dtype"] = dtype
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        self.model.eval()

        eos_id = self.tok.eos_token_id
        pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else eos_id
        self.gen_cfg = GenerationConfig(do_sample=False, num_beams=1, eos_token_id=eos_id, pad_token_id=pad_id)

    def render_chat(self, system: str, user: str) -> str:
        """Applies the model chat template to a system and a user message."""
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def generate(self, users: List[str], system_prompt: str, max_new_tokens: int,
                 use_stopping: bool = True) -> List[str]:
        """Generates one response per user message.

        On CUDA out-of-memory the batch is split in halves recursively; a
        single message that still does not fit yields an empty response.
        """
        try:
            prompts = [self.render_chat(system_prompt, u) for u in users]
            enc = self.tok(prompts, return_tensors="pt", padding=True, truncation=False)
            device = next(self.model.parameters()).device
            enc = {k: v.to(device) for k, v in enc.items()}
            seq_len = enc["input_ids"].shape[1]
            gen_kwargs: Dict[str, Any] = dict(**enc, generation_config=self.gen_cfg,
                                              max_new_tokens=int(max_new_tokens), use_cache=True)
            if use_stopping:
                stop_ids = self.tok.encode(STOP_STR, add_special_tokens=False)
                if stop_ids:
                    gen_kwargs["stopping_criteria"] = StoppingCriteriaList([StopOnSubsequence(stop_ids)])
            out_ids = self.model.generate(**gen_kwargs)
            return [self.tok.decode(out_ids[i, seq_len:], skip_special_tokens=True).strip()
                    for i in range(out_ids.shape[0])]
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(users) == 1:
                return [""]
            mid = len(users) // 2
            return (self.generate(users[:mid], system_prompt, max_new_tokens, use_stopping)
                    + self.generate(users[mid:], system_prompt, max_new_tokens, use_stopping))


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes the mean overall score, in total and per category."""
    by_cat: Dict[str, List[int]] = {c: [] for c in CATEGORIES + ["UNKNOWN"]}
    scores = []
    for r in rows:
        sc = max(0, min(100, int(r.get("judge_overall_0_100", 0) or 0)))
        scores.append(sc)
        cat = str(r.get("category") or "").strip().upper()
        by_cat[cat if cat in by_cat else "UNKNOWN"].append(sc)
    mean = lambda xs: float(sum(xs) / max(1, len(xs)))  # noqa: E731
    return {"counts": {"overall": len(scores)},
            "counts_by_category": {c: len(v) for c, v in by_cat.items()},
            "judge_mean_overall_0_100": mean(scores),
            "judge_mean_overall_0_100_by_category": {c: mean(v) for c, v in by_cat.items()}}


def parse_args() -> argparse.Namespace:
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", required=True, help="predictions_<SPLIT>.json written by eval.py")
    parser.add_argument("--output_dir", required=True, help="folder for the judge outputs")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct", help="Hugging Face judge model")
    parser.add_argument("--prompt", default=str(PROMPT_PATH), help="system prompt file")
    parser.add_argument("--batch_size", type=int, default=32, help="prompts per generation batch")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="generation length limit")
    parser.add_argument("--no_sort", action="store_true", help="do not sort prompts by length before batching")
    parser.add_argument("--no_stopping", action="store_true", help=f"do not stop generation at {STOP_STR}")
    parser.add_argument("--use_4bit", action="store_true", help="load the judge in 4-bit precision")
    parser.add_argument("--max_samples", type=int, default=-1, help="judge only the first N records")
    parser.add_argument("--keep_raw_text", action="store_true", help="store the raw judge responses")
    return parser.parse_args()


def main() -> None:
    """Judges every record and writes per-sample and summary files."""
    args = parse_args()
    rows: List[Dict[str, Any]] = json.load(open(args.predictions, encoding="utf-8"))
    if args.max_samples > 0:
        rows = rows[:args.max_samples]
    system_prompt = Path(args.prompt).read_text(encoding="utf-8")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    split = Path(args.predictions).stem.replace("predictions_", "") or "TEST"

    meta = {"timestamp": time.strftime("%Y%m%d_%H%M%S"), "predictions": os.path.basename(args.predictions),
            "judge_model": args.model, "batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens,
            "sort_by_prompt_len": not args.no_sort, "use_stopping": not args.no_stopping,
            "system_prompt": system_prompt,
            "user_prompt_template": build_user_prompt([f"[REF_{i}]" for i in range(1, 6)], "[HYPOTHESIS_TEXT]")}
    with open(out_dir / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    judge = BatchedJudge(args.model, use_4bit=args.use_4bit)
    items = []
    for i, r in enumerate(rows):
        refs = [clean_caption(r.get(f"ref_{k}", "")) for k in range(1, 6)]
        items.append({"idx": i, "user": build_user_prompt(refs, clean_caption(r.get("hypothesis", "")))})
    if not args.no_sort:
        for it in items:
            prompt = judge.render_chat(system_prompt, it["user"])
            it["len"] = len(judge.tok(prompt, add_special_tokens=False)["input_ids"])
        items.sort(key=lambda it: it["len"])

    outputs: List[Optional[Dict[str, Any]]] = [None] * len(rows)
    for start in tqdm(range(0, len(items), args.batch_size), desc="LaaJ"):
        batch = items[start:start + args.batch_size]
        texts = judge.generate([it["user"] for it in batch], system_prompt, args.max_new_tokens,
                               use_stopping=not args.no_stopping)
        for raw, it in zip(texts, batch):
            cc, sa, ov, reasoning, failed = parse_judge_output(raw)
            out = dict(rows[it["idx"]])
            out.update({"judge_reasoning": reasoning,
                        "judge_change_coverage_0_5": cc, "judge_semantic_alignment_0_5": sa, "judge_overall_0_5": ov,
                        "judge_change_coverage_0_100": to_0_100(cc), "judge_semantic_alignment_0_100": to_0_100(sa),
                        "judge_overall_0_100": to_0_100(ov),
                        "judge_facts": {"_parse_failed": failed, **({"raw_text": raw} if args.keep_raw_text else {})}})
            outputs[it["idx"]] = out
    results = [o if o is not None else {**rows[i], "judge_overall_0_100": 0, "judge_facts": {"_parse_failed": True}}
               for i, o in enumerate(outputs)]

    with open(out_dir / f"llmjudge_per_sample_{split}.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    keys = list(dict.fromkeys(k for r in results for k in r))
    with open(out_dir / f"llmjudge_per_sample_{split}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in results:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                             for k, v in r.items()})
    summary = summarize(results)
    with open(out_dir / f"llmjudge_grouped_{split}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Mean judge_overall_0_100 = {summary['judge_mean_overall_0_100']:.4f}")

    del judge
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
