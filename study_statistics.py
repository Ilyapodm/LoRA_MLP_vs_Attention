"""Predeclared paired statistics and explicitly descriptive classification metrics."""
import math
import numpy as np


def exact_mcnemar(left, right):
    left, right = np.asarray(left), np.asarray(right)
    if left.dtype != np.bool_ or right.dtype != np.bool_ or left.ndim != 1 or left.shape != right.shape or not left.size:
        raise ValueError('McNemar needs paired boolean correctness vectors')
    both_correct = int((left & right).sum())
    left_only = int((left & ~right).sum())
    right_only = int((~left & right).sum())
    both_wrong = int((~left & ~right).sum())
    n, k = left_only+right_only, min(left_only, right_only)
    # Exact integer binomial tail at p=.5, no chi-square approximation or mid-p.
    term = total = 1
    for i in range(1, k+1):
        term = term*(n-i+1)//i
        total += term
    p = min(1.0, (2*total)/(1 << n)) if n else 1.0
    return {'both_correct': both_correct, 'left_only_correct': left_only,
            'right_only_correct': right_only, 'both_wrong': both_wrong,
            'p_exact': p, 'difference_pp': 100*(left_only-right_only)/left.size}


def holm_adjust(pvalues):
    pvalues = np.asarray(pvalues, dtype=np.float64)
    if pvalues.ndim != 1 or not pvalues.size or not np.isfinite(pvalues).all() or ((pvalues < 0) | (pvalues > 1)).any():
        raise ValueError('Expected finite p-values in [0,1]')
    order = np.argsort(pvalues, kind='stable')
    adjusted = np.empty_like(pvalues)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(pvalues[order]*np.arange(len(order), 0, -1)))
    return adjusted.tolist()


def stratified_bootstrap(differences, labels, replicates, seed, batch_size=32):
    """K x N per-image differences already averaged across seeds; shared indices."""
    differences, labels = np.asarray(differences, dtype=np.float64), np.asarray(labels)
    if (differences.ndim != 2 or labels.ndim != 1 or differences.shape[1] != labels.size or
            not labels.size or not np.isfinite(differences).all() or
            replicates <= 0 or batch_size <= 0):
        raise ValueError('Invalid paired bootstrap input')
    classes = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    # Shape B x N is independent of batching, so RNG draw order stays reproducible.
    order = np.concatenate(classes)
    starts = np.concatenate(([0], np.cumsum([len(c) for c in classes])[:-1]))
    lows = np.repeat(starts, [len(c) for c in classes])
    highs = np.repeat(starts+[len(c) for c in classes], [len(c) for c in classes])
    rng = np.random.default_rng(seed)
    draws = np.empty((replicates, differences.shape[0]), dtype=np.float64)
    for start in range(0, replicates, batch_size):
        size = min(batch_size, replicates-start)
        indices = order[rng.integers(lows, highs, size=(size, len(labels)))]
        draws[start:start+size] = differences[:, indices].mean(axis=2).T*100
    return draws


def classification_metrics(labels, predictions, class_count):
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    if (labels.shape != predictions.shape or labels.ndim != 1 or not labels.size or
            labels.dtype.kind not in 'iu' or predictions.dtype.kind not in 'iu' or
            min(labels.min(), predictions.min()) < 0 or max(labels.max(), predictions.max()) >= class_count):
        raise ValueError('Invalid class vectors')
    confusion = np.bincount(labels*class_count+predictions,
                            minlength=class_count**2).reshape(class_count, class_count)
    support, predicted = confusion.sum(axis=1), confusion.sum(axis=0)
    tp = np.diag(confusion)
    precision = np.divide(tp, predicted, out=np.zeros(class_count), where=predicted != 0)
    recall = np.divide(tp, support, out=np.zeros(class_count), where=support != 0)
    f1 = np.divide(2*tp, support+predicted, out=np.zeros(class_count), where=support+predicted != 0)
    return {'accuracy': float(tp.sum()/labels.size), 'macro_precision': float(precision.mean()),
            'macro_recall': float(recall.mean()), 'macro_f1': float(f1.mean()),
            'weighted_f1': float(np.dot(f1, support)/labels.size),
            'per_class': [{'class_id': c, 'support': int(support[c]),
                           'predicted_count': int(predicted[c]), 'correct': int(tp[c]),
                           'precision': float(precision[c]), 'recall': float(recall[c]),
                           'f1': float(f1[c])} for c in range(class_count)]}, confusion
