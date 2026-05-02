"""Token usage diagnostics for synthetic / word-embedding experiments (training subset)."""

from __future__ import annotations

import os
import pickle
from typing import Dict, List

import numpy as np

TOKEN_DIAG_KEYS = [
    "unique_tokens",
    "coverage_frac",
    "entropy_nat",
    "entropy_norm",
    "effective_tokens",
    "max_share",
    "top3_share",
    "min_share",
    "bottom3_share",
    "mean_sentence_length",
    "mean_sentence_unique_tokens",
    "mean_sentence_unique_frac",
    "mean_sentence_entropy_norm",
    "mean_sentence_effective_tokens",
    "repeated_token_sentence_frac",
    "kl_to_uniform",
    "l2_to_uniform",
    "num_training_pairs",
]


def compute_token_diag_stats(
    sentences: List[List[int]],
    alloc: np.ndarray,
    n_budget: int,
    num_tokens: int,
) -> Dict[str, float]:
    """Token-count stats over logged (context, next) pairs for the first ``n_budget`` sentences in ``alloc``."""
    counts = np.zeros(int(num_tokens), dtype=np.int64)
    n_pairs = 0
    nb = int(n_budget)
    sentence_lengths = []
    sentence_unique_tokens = []
    sentence_unique_fracs = []
    sentence_entropy_norms = []
    sentence_effective_tokens = []
    repeated_token_flags = []
    for t in range(nb):
        sentence_tokens = sentences[int(alloc[t])]
        sent_arr = np.asarray(sentence_tokens, dtype=np.int64)
        sent_len = int(sent_arr.size)
        if sent_len > 0:
            sent_counts = np.bincount(sent_arr, minlength=int(num_tokens)).astype(np.float64)
            sent_p = sent_counts[sent_counts > 0] / float(sent_len)
            sent_entropy = float(-np.sum(sent_p * np.log(np.clip(sent_p, 1e-15, 1.0))))
            norm_base = float(np.log(min(sent_len, int(num_tokens)))) if sent_len > 1 else 1.0
            sent_unique = int(np.count_nonzero(sent_counts))
            sentence_lengths.append(float(sent_len))
            sentence_unique_tokens.append(float(sent_unique))
            sentence_unique_fracs.append(float(sent_unique / sent_len))
            sentence_entropy_norms.append(float(sent_entropy / norm_base) if sent_len > 1 else 0.0)
            sentence_effective_tokens.append(float(np.exp(sent_entropy)))
            repeated_token_flags.append(float(sent_unique < sent_len))
        for j in range(len(sentence_tokens) - 1):
            counts[int(sentence_tokens[j])] += 1
            counts[int(sentence_tokens[j + 1])] += 1
            n_pairs += 1
    total = float(counts.sum())
    uniq = int(np.count_nonzero(counts))
    coverage = float(uniq / num_tokens) if num_tokens > 0 else 0.0
    if total <= 0.0:
        return {k: 0.0 for k in TOKEN_DIAG_KEYS}
    p = counts.astype(np.float64) / total
    eps = 1e-15
    p_safe = np.clip(p, eps, 1.0)
    entropy = float(-np.sum(p * np.log(p_safe)))
    logL = float(np.log(num_tokens)) if num_tokens > 1 else 1.0
    entropy_norm = float(entropy / logL) if num_tokens > 1 else 0.0
    u = np.full(num_tokens, 1.0 / num_tokens, dtype=np.float64)
    kl = float(np.sum(p * (np.log(p_safe) - np.log(u + eps))))
    l2 = float(np.linalg.norm(p - u))
    sorted_p = np.sort(p)[::-1]
    max_share = float(sorted_p[0])
    if num_tokens >= 3:
        top3 = float(sorted_p[:3].sum())
    else:
        top3 = float(sorted_p.sum())
    sorted_p_asc = np.sort(p)
    min_share = float(sorted_p_asc[0])
    if num_tokens >= 3:
        bottom3 = float(sorted_p_asc[:3].sum())
    else:
        bottom3 = float(sorted_p_asc.sum())
    return {
        "unique_tokens": float(uniq),
        "coverage_frac": coverage,
        "entropy_nat": entropy,
        "entropy_norm": entropy_norm,
        "effective_tokens": float(np.exp(entropy)),
        "max_share": max_share,
        "top3_share": top3,
        "min_share": min_share,
        "bottom3_share": bottom3,
        "mean_sentence_length": float(np.mean(sentence_lengths)) if sentence_lengths else 0.0,
        "mean_sentence_unique_tokens": float(np.mean(sentence_unique_tokens)) if sentence_unique_tokens else 0.0,
        "mean_sentence_unique_frac": float(np.mean(sentence_unique_fracs)) if sentence_unique_fracs else 0.0,
        "mean_sentence_entropy_norm": float(np.mean(sentence_entropy_norms)) if sentence_entropy_norms else 0.0,
        "mean_sentence_effective_tokens": float(np.mean(sentence_effective_tokens)) if sentence_effective_tokens else 0.0,
        "repeated_token_sentence_frac": float(np.mean(repeated_token_flags)) if repeated_token_flags else 0.0,
        "kl_to_uniform": kl,
        "l2_to_uniform": l2,
        "num_training_pairs": float(n_pairs),
    }


def init_token_diagnostics(methods: List[str], runs: int, n_list: np.ndarray):
    d = int(n_list.size)
    return {m: {k: np.zeros((runs, d)) for k in TOKEN_DIAG_KEYS} for m in methods}


def token_diagnostics_path(results_pkl_path: str) -> str:
    root, ext = os.path.splitext(results_pkl_path)
    if not ext:
        ext = ".pkl"
    return f"{root}_token_diagnostics{ext}"


def save_token_diagnostics(token_diag, path: str) -> None:
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(token_diag, f)


def init_selection_diagnostics(
    methods: List[str],
    runs: int,
    num_sentences: int,
    alloc_n: int,
) -> Dict:
    return {
        "coords_2d": np.zeros((runs, num_sentences, 2), dtype=np.float32),
        "alloc": {
            m: np.zeros((runs, alloc_n), dtype=np.int64)
            for m in methods
        },
    }


def pca_sentence_coords(X_sentences: np.ndarray) -> np.ndarray:
    """2D PCA coordinates for sentence-level feature vectors."""
    from sklearn.decomposition import PCA

    coords = PCA(n_components=2).fit_transform(X_sentences)
    return coords.astype(np.float32)


def selection_diagnostics_path(results_pkl_path: str) -> str:
    root, ext = os.path.splitext(results_pkl_path)
    if not ext:
        ext = ".pkl"
    return f"{root}_selection_diagnostics{ext}"


def save_selection_diagnostics(selection_diag, path: str) -> None:
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(selection_diag, f)
