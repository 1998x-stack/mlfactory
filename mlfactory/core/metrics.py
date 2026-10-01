from __future__ import annotations

import numpy as np


# -------- regression / classification (existing) --------

def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    return float(np.mean((y_true - y_pred) ** 2))

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))

def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / (ss_tot + 1e-12))

def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int); y_pred = np.asarray(y_pred).astype(int)
    return float(np.mean(y_true == y_pred))

def f1_macro(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int); y_pred = np.asarray(y_pred).astype(int)
    labels = np.unique(y_true)
    f1s = []
    for c in labels:
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        f1s.append(2 * precision * recall / (precision + recall + 1e-12))
    return float(np.mean(f1s))


# -------- clustering helpers --------

def inertia_from_labels(X: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> float:
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels, dtype=int)
    ss = 0.0
    for k in range(centers.shape[0]):
        mask = labels == k
        if not np.any(mask):
            continue
        dif = X[mask] - centers[k]
        ss += float((dif * dif).sum())
    return ss


def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """Compute Silhouette score in [−1, 1]. Naive O(n^2) implementation (Euclidean)."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n = X.shape[0]
    if n <= 1:
        return 0.0

    # pairwise distances squared -> sqrt when needed
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
    D = np.sqrt(d2 + 1e-12)

    uniq = np.unique(labels)
    a = np.zeros(n, dtype=float)
    b = np.full(n, np.inf)

    for k in uniq:
        mask_k = labels == k
        not_k = ~mask_k
        if mask_k.sum() <= 1:
            a[mask_k] = 0.0
        else:
            # mean intra-cluster distance (exclude self)
            Ak = D[np.ix_(mask_k, mask_k)]
            np.fill_diagonal(Ak, np.nan)
            a[mask_k] = np.nanmean(Ak, axis=1)

        if np.any(not_k):
            # mean distance to other clusters, take min over clusters
            for kk in uniq:
                if kk == k:
                    continue
                mask_kk = labels == kk
                Bkk = D[np.ix_(mask_k, mask_kk)]
                mean_to_kk = Bkk.mean(axis=1) if Bkk.size > 0 else np.full(mask_k.sum(), np.inf)
                b[mask_k] = np.minimum(b[mask_k], mean_to_kk)

    s = (b - a) / (np.maximum(a, b) + 1e-12)
    # filter any NaNs (isolated points)
    s = s[~np.isnan(s)]
    if s.size == 0:
        return 0.0
    return float(np.mean(s))


def nmi_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Normalized Mutual Information (NMI) using arithmetic-mean normalization:
       NMI = 2 * I(Y; Ŷ) / (H(Y) + H(Ŷ)).

    Invariant to permutation of labels.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = y_true.shape[0]
    if n == 0:
        return 0.0

    # contingency table
    classes_true = {c: i for i, c in enumerate(np.unique(y_true))}
    classes_pred = {c: j for j, c in enumerate(np.unique(y_pred))}
    C = np.zeros((len(classes_true), len(classes_pred)), dtype=float)
    for t, p in zip(y_true, y_pred):
        C[classes_true[t], classes_pred[p]] += 1.0

    P = C / np.sum(C)
    pt = P.sum(axis=1, keepdims=True)
    pp = P.sum(axis=0, keepdims=True)

    # mutual information
    with np.errstate(divide="ignore", invalid="ignore"):
        log_term = np.log((P + 1e-12) / (pt @ pp) + 1e-12)
        I = np.nansum(P * log_term)

    # entropies
    Ht = -np.nansum(pt * np.log(pt + 1e-12))
    Hp = -np.nansum(pp * np.log(pp + 1e-12))

    return float((2.0 * I) / (Ht + Hp + 1e-12))
