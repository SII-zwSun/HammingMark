"""Empirical ROC metrics with ties treated as indivisible score groups."""

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def detection_metrics(watermark_scores, unwatermark_scores, target_fpr=0.01):
    positive = np.asarray(watermark_scores, dtype=float)
    negative = np.asarray(unwatermark_scores, dtype=float)
    if positive.ndim != 1 or negative.ndim != 1 or not positive.size or not negative.size:
        raise ValueError("Both positive and negative score lists must be nonempty")
    if not np.all(np.isfinite(positive)) or not np.all(np.isfinite(negative)):
        raise ValueError("Detection scores must be finite")
    if not 0 <= target_fpr <= 1:
        raise ValueError("target_fpr must be between 0 and 1")
    labels = np.r_[np.ones(positive.size), np.zeros(negative.size)]
    scores = np.r_[positive, negative]
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    eligible = np.flatnonzero(fpr <= target_fpr)
    best_tpr = np.max(tpr[eligible])
    # Prefer the smallest FPR if several thresholds have the same TPR.
    index = int(eligible[np.flatnonzero(tpr[eligible] == best_tpr)[0]])
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "tpr_at_target_fpr": float(tpr[index]),
        "target_fpr": float(target_fpr),
        "empirical_fpr": float(fpr[index]),
        "threshold": float(thresholds[index]) if np.isfinite(thresholds[index]) else None,
        "threshold_rule": "score >= threshold; null threshold means reject all",
        "num_watermarked": int(positive.size),
        "num_unwatermarked": int(negative.size),
        "negative_fpr_resolution": float(1 / negative.size),
    }
