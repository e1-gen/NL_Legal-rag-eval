"""Generation and answer quality metrics."""
from __future__ import annotations

import re
import string


def normalize_answer(text: str) -> str:
    """Lower text and trim citation tags, punctuation, articles and extra whitespace."""
    # Strip citation tags like [doc:xyz]
    text = re.sub(r"\[(?:doc|chunk|docid|citation)[:\s]*[^\]]+\]", " ", text, flags=re.IGNORECASE)
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match_score(prediction: str, ground_truth: str) -> float:
    """Check if normalized prediction matches ground truth exactly."""
    return 1.0 if normalize_answer(prediction) == normalize_answer(ground_truth) else 0.0


def token_f1_score(prediction: str, ground_truth: str) -> float:
    """Calculate token overlap F1 score."""
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()

    if not pred_tokens or not gt_tokens:
        return 1.0 if pred_tokens == gt_tokens else 0.0

    common: dict[str, int] = {}
    for t in pred_tokens:
        common[t] = common.get(t, 0) + 1

    shared_count = 0
    gt_counts: dict[str, int] = {}
    for t in gt_tokens:
        gt_counts[t] = gt_counts.get(t, 0) + 1

    for t, cnt in common.items():
        if t in gt_counts:
            shared_count += min(cnt, gt_counts[t])

    if shared_count == 0:
        return 0.0

    precision = shared_count / len(pred_tokens)
    recall = shared_count / len(gt_tokens)
    return 2.0 * (precision * recall) / (precision + recall)


def citation_precision_recall(cited_in_answer: list[str], ground_truth_citations: list[str]) -> tuple[float, float]:
    """Calculate precision and recall of citations present in the answer text."""
    if not cited_in_answer or not ground_truth_citations:
        return 0.0, 0.0

    cited_set = set(cited_in_answer)
    gt_set = set(ground_truth_citations)
    hits = len(cited_set.intersection(gt_set))
    prec = hits / len(cited_set)
    rec = hits / len(gt_set)
    return prec, rec


def token_groundedness_ratio(answer: str, context: str) -> float:
    """Fraction of significant answer tokens present in the source context (0.0 for an empty answer)."""
    ans_tokens = [t for t in normalize_answer(answer).split() if len(t) > 2]
    ctx_tokens = set(normalize_answer(context).split())

    if not ans_tokens:
        return 0.0

    supported = sum(1 for t in ans_tokens if t in ctx_tokens)
    return supported / len(ans_tokens)
