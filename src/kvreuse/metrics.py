"""LongBench-style QA scoring (normalize_answer / qa_f1_score) and exact match."""

import re
import string
from collections import Counter


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(pred_tokens, gt_tokens) -> float:
    common = Counter(pred_tokens) & Counter(gt_tokens)
    same = sum(common.values())
    if same == 0:
        return 0.0
    p = same / len(pred_tokens)
    r = same / len(gt_tokens)
    return 2 * p * r / (p + r)


def qa_f1(pred: str, gt: str) -> float:
    return f1_score(normalize_answer(pred).split(), normalize_answer(gt).split())


def best_f1(pred: str, answers) -> float:
    return max(qa_f1(pred, a) for a in answers)


def best_em(pred: str, answers) -> float:
    return float(max(normalize_answer(pred) == normalize_answer(a) for a in answers))


def _label_re(labels):
    return re.compile(r"\b(" + "|".join(re.escape(w) for w in labels) + r")\b")


def parse_trec(pred: str, labels) -> dict:
    """Parse a TREC answer from the FIRST non-empty line only.

    * ``strict``: after stripping an optional leading ``Type:`` and surrounding
      punctuation, the line is exactly one label word.
    * ``lenient``: the line names exactly one distinct label (word-boundary match:
      'identity' is not 'entity'); a line naming two or more distinct labels is wrong.
    * ``well_formed``: the strict form held.
    Returns {"strict": label|'', "lenient": label|'', "well_formed": bool, "line": str}.
    Rambling past the first line is never read (B2 decoding also stops at a newline).
    """
    labels = [w.lower() for w in labels]
    lines = [l.strip() for l in pred.lower().split("\n") if l.strip()]
    line = lines[0] if lines else ""
    body = re.sub(r"^type\s*:\s*", "", line).strip(" \t.,;:!\"'*`()[]")
    strict = body if body in labels else ""
    found = set(_label_re(labels).findall(line))
    lenient = found.pop() if len(found) == 1 else ""
    return {"strict": strict, "lenient": lenient, "well_formed": bool(strict), "line": line}
