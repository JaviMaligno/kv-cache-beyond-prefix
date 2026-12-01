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


def parse_trec(pred: str, labels) -> str:
    """First label word that appears in the output (case-insensitive), else ''."""
    low = pred.lower()
    hits = [(low.find(w), w) for w in labels if low.find(w) >= 0]
    return min(hits)[1] if hits else ""
