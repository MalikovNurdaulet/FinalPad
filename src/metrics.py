import numpy as np
import pandas as pd

from src.config import BUDGET_SHARE


def budget_size(n, share=BUDGET_SHARE):
    if not 0 < share < 1:
        raise ValueError("Invalid budget share")

    k = int(n * share)

    if not 0 < k < n:
        raise ValueError("Invalid budget or too few customers")

    return k


def top_k_mask(scores, customer_ids, share=BUDGET_SHARE):
    """Select top scores; break ties by customer_id."""

    scores = np.asarray(scores, dtype=float)
    ids = pd.Index(customer_ids)

    if (
        scores.ndim != 1
        or len(scores) != len(ids)
        or not np.isfinite(scores).all()
        or ids.hasnans
        or not ids.is_unique
    ):
        raise ValueError("Invalid scores or customer IDs")

    k = budget_size(len(scores), share)

    order = np.lexsort(
        (ids.astype(str).to_numpy(), -scores)
    )

    selected = np.zeros(len(scores), dtype=bool)
    selected[order[:k]] = True

    return selected


def budget_metrics(y_true, selected, share=BUDGET_SHARE):
    y = np.asarray(y_true)
    selected = np.asarray(selected)

    if (
        y.ndim != 1
        or selected.shape != y.shape
        or not np.isin(y, [0, 1]).all()
        or not np.isin(selected, [0, 1]).all()
    ):
        raise ValueError("Invalid targets or selection")

    selected = selected.astype(bool)

    n = len(y)
    k = budget_size(n, share)

    if selected.sum() != k:
        raise ValueError("Selection does not match budget")

    positives = int(y.sum())

    if positives == 0:
        raise ValueError("Recall and lift require positive cases")

    tp = int(y[selected].sum())
    fp = k - tp
    fn = positives - tp
    tn = n - positives - fp

    precision = tp / k
    prevalence = positives / n

    return {
        "customers": n,
        "selected": k,
        "budget_used": k / n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "prevalence": prevalence,
        "precision_at_k": precision,
        "recall_at_k": tp / positives,
        "lift_at_k": precision / prevalence,
    }