"""Small dependency-free AUC and low-FPR helpers."""

from __future__ import annotations


def roc_auc(labels: list[bool], scores: list[float]) -> float | None:
    """Return ROC AUC where larger scores indicate membership."""

    positives = [(score, label) for label, score in zip(labels, scores) if label]
    negatives = [(score, label) for label, score in zip(labels, scores) if not label]
    if not positives or not negatives:
        return None
    wins = 0.0
    total = 0
    for pos_score, _ in positives:
        for neg_score, _ in negatives:
            total += 1
            if pos_score > neg_score:
                wins += 1.0
            elif pos_score == neg_score:
                wins += 0.5
    return wins / total


def tpr_at_fpr(labels: list[bool], scores: list[float], *, max_fpr: float = 0.01) -> float | None:
    positives = sum(1 for label in labels if label)
    negatives = sum(1 for label in labels if not label)
    if positives == 0 or negatives == 0:
        return None
    thresholds = sorted(set(scores), reverse=True)
    best_tpr = 0.0
    for threshold in thresholds:
        tp = sum(1 for label, score in zip(labels, scores) if label and score >= threshold)
        fp = sum(1 for label, score in zip(labels, scores) if not label and score >= threshold)
        fpr = fp / negatives
        if fpr <= max_fpr:
            best_tpr = max(best_tpr, tp / positives)
    return best_tpr
