import os
import argparse
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml
from tqdm import tqdm

import gensim.downloader as api
import random

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from experiment_token_diag import (
    TOKEN_DIAG_KEYS,
    compute_token_diag_stats,
    init_selection_diagnostics,
    init_token_diagnostics,
    pca_sentence_coords,
    save_selection_diagnostics,
    save_token_diagnostics,
    selection_diagnostics_path,
    token_diagnostics_path,
)

from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
from sklearn.metrics import log_loss

# Train-side empirical full-pool metrics (disabled; train metrics not logged in current experiment).
# _COMPUTE_EMPIRICAL_FULL_POOL_METRICS = False

# ----------------- Utility Functions -----------------

def generate_lsh_functions(R: int, B_dim: int, seed: int):
    """Generate R locality-sensitive hash functions using random projections.
    NOTE: seed is accepted to match original signature; original code did not actually use it.
    """
    random_vectors = [np.random.randn(B_dim) for _ in range(R)]

    def hash_function(x, random_vector):
        return (np.dot(x, random_vector) >= 0).astype(int)

    return [lambda x, rv=rv: hash_function(x, rv) for rv in random_vectors]


def binary_to_decimal(binary_array: np.ndarray) -> int:
    """Convert a binary array to an integer."""
    return int(np.dot(binary_array, 2 ** np.arange(binary_array.size)[::-1]).item())


def inverse_propensity_sampling(D: np.ndarray, k: int, kernel_function, B: int, R: int, seed: int) -> np.ndarray:
    """Inverse Propensity Sampling via KDE with LSH."""
    N = len(D)
    D = np.array(D)

    S = np.zeros((R, B), dtype=int)
    hash_functions = generate_lsh_functions(R, len(D[0]), seed)

    for n in range(N):
        for r in range(R):
            h = hash_functions[r]
            hash_bits = h(D[n])
            hash_value = binary_to_decimal(hash_bits) % B
            S[r, hash_value] += 1

    scores = []
    for n in range(N):
        score = 0
        for r in range(R):
            h = hash_functions[r]
            hash_bits = h(D[n])
            hash_value = binary_to_decimal(hash_bits) % B
            score += S[r, hash_value]
        scores.append(score / R)

    total_score = sum(scores)
    probabilities = [score / total_score for score in scores]
    sampled_indices = np.random.choice(N, size=k, replace=False, p=probabilities)
    return sampled_indices


# ----------------- Data Selection Strategies -----------------

def select_uniform(num_sentences: int, n: int) -> np.ndarray:
    """Uniform random selection of sentences."""
    return np.random.permutation(num_sentences)[:n]


def select_od(V_token: np.ndarray, d: int, n: int, num_sentences: int) -> np.ndarray:
    """Greedy selection based on token covariance."""
    alloc = np.zeros(n, dtype=int)
    V = np.eye(d)
    active = np.ones(num_sentences)

    for t in range(n):
        V_next = V[np.newaxis, :, :] + active[:, np.newaxis, np.newaxis] * V_token
        _, scores = np.linalg.slogdet(V_next)
        next_idx = np.argmax(scores)
        alloc[t] = next_idx
        V += V_token[next_idx, :, :]
        active[next_idx] = 0
    return alloc


def select_sentence(V_sentence: np.ndarray, d: int, n: int, num_sentences: int) -> np.ndarray:
    """Greedy selection based on sentence covariance."""
    alloc = np.zeros(n, dtype=int)
    V = np.eye(d)
    active = np.ones(num_sentences)

    for t in range(n):
        V_next = V[np.newaxis, :, :] + active[:, np.newaxis, np.newaxis] * V_sentence
        _, scores = np.linalg.slogdet(V_next)
        next_idx = np.argmax(scores)
        alloc[t] = next_idx
        V += V_sentence[next_idx, :, :]
        active[next_idx] = 0
    return alloc


def select_average(V_avg: np.ndarray, d: int, n: int, num_sentences: int) -> np.ndarray:
    """Greedy selection based on average sentence covariance."""
    alloc = np.zeros(n, dtype=int)
    V = np.eye(d)
    active = np.ones(num_sentences)

    for t in range(n):
        V_next = V[np.newaxis, :, :] + active[:, np.newaxis, np.newaxis] * V_avg
        _, scores = np.linalg.slogdet(V_next)
        next_idx = np.argmax(scores)
        alloc[t] = next_idx
        V += V_avg[next_idx, :, :]
        active[next_idx] = 0
    return alloc


def select_cluster(
    X_sentences: np.ndarray,
    sentences: List[List[int]],
    X: np.ndarray,
    num_sentences: int,
    n: int,
    lamdba: float = 0.1,
    n_clusters: int = 10,
    random_state: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Cluster-based selection strategy.
    Returns: alloc, prob_clustering, cluster_labels
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    kmeans.fit(X_sentences)

    distances = cdist(X_sentences, kmeans.cluster_centers_, metric="euclidean")
    cluster_labels = kmeans.labels_

    unique, counts = np.unique(cluster_labels, return_counts=True)
    points_per_cluster = dict(zip(unique, counts))

    sum_distances_per_cluster = []
    for i in range(kmeans.n_clusters):
        cluster_distances = distances[cluster_labels == i, i]
        sum_distances_per_cluster.append(cluster_distances.sum())

    closest_indices = []
    X_log = []
    y_log = []
    for i in range(kmeans.n_clusters):
        cluster_indices = np.where(kmeans.labels_ == i)[0]
        cluster_distances = distances[cluster_indices, i]
        min_index = np.argmin(cluster_distances)
        closest_index = cluster_indices[min_index]
        closest_indices.append(closest_index)

        for j in range(len(sentences[closest_index]) - 1):
            Xt = X[sentences[closest_index][j], :]
            X_log.append(Xt)
            yt = sentences[closest_index][j + 1]
            y_log.append(yt)

    X_log = np.vstack(X_log)
    y_log = np.asarray(y_log)

    unique = np.unique(y_log)
    label_map = dict(zip(unique, np.arange(len(unique))))
    for i in range(len(y_log)):
        y_log[i] = label_map[y_log[i]]

    lr = LogisticRegression(solver="newton-cg")
    lr.fit(X_log, y_log)

    cluster_loss = []
    total_loss = 0
    for indx, i in enumerate(closest_indices):
        loss = 0
        for j in range(len(sentences[i]) - 1):
            Xt = X[sentences[i][j], :]
            yt = label_map[sentences[i][j + 1]]
            y_prob = lr.predict_proba([Xt])
            loss += -np.log(y_prob)[0][yt]
        cluster_loss.append(loss / len(sentences[i]))
        total_loss += points_per_cluster[indx] * cluster_loss[indx]

    prob_clustering = np.zeros(num_sentences)
    for i in range(num_sentences):
        c_i = cluster_labels[i]
        v_i = distances[i, c_i]
        prob_clustering[i] = (cluster_loss[c_i] + lamdba * v_i) / (sum_distances_per_cluster[c_i] + total_loss)

    prob_clustering = np.array(prob_clustering)
    p = prob_clustering / np.sum(prob_clustering)
    alloc = np.random.choice(np.arange(num_sentences), size=n, replace=False, p=p)
    return alloc, prob_clustering, cluster_labels


def select_kde(X_sentences: np.ndarray, n: int, seed: int, B: int, R: int) -> np.ndarray:
    """KDE-based selection strategy."""
    kernel_function = None
    return inverse_propensity_sampling(X_sentences, n, kernel_function, B, R, seed)


# ----------------- Data Logging and Model Fitting -----------------

def log_data(
    sentences: List[List[int]],
    alloc: np.ndarray,
    X: np.ndarray,
    logging_method: str,
    n: int,
    prob_clustering: Optional[np.ndarray] = None,
    cluster_labels: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    X_log = []
    y_log = []
    Weight_lr = []

    for t in range(n):
        sentence_tokens = sentences[alloc[t]]
        for j in range(len(sentence_tokens) - 1):
            Xt = X[sentence_tokens[j], :]
            X_log.append(Xt)
            yt = sentence_tokens[j + 1]
            y_log.append(yt)
            if logging_method == "Cluster":
                weight = 1.0 / n * 1.0 / (prob_clustering[cluster_labels[alloc[t]]])
                Weight_lr.append(weight)

    X_log = np.vstack(X_log)
    y_log = np.asarray(y_log)

    if logging_method == "Cluster":
        Weight_lr = np.asarray(Weight_lr)
        return X_log, y_log, Weight_lr
    return X_log, y_log, None


def _true_train_ce_and_kl_uniform(
    P: np.ndarray,
    lr: LogisticRegression,
    X: np.ndarray,
    num_tokens: int,
    eps: float = 1e-12,
) -> Tuple[float, float]:
    """Uniform mean over vocabulary contexts of H(P_i, q_i) and KL(P_i || q_i); rows of P are p*(·|i)."""
    classes = lr.classes_
    q_part = lr.predict_proba(X)
    q_hat = np.zeros((num_tokens, num_tokens))
    q_hat[:, classes] = q_part
    q_hat = np.clip(q_hat, eps, 1.0)
    q_hat /= q_hat.sum(axis=1, keepdims=True)
    log_q = np.log(q_hat)
    ce_rows = -np.sum(P * log_q, axis=1)
    p_safe = np.clip(P, eps, 1.0)
    p_safe /= p_safe.sum(axis=1, keepdims=True)
    hp_rows = -np.sum(p_safe * np.log(p_safe), axis=1)
    kl_rows = ce_rows - hp_rows
    return float(np.mean(ce_rows)), float(np.mean(kl_rows))


def log_data_all_sentences(
    sentences: List[List[int]], X: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """All (context, next-token) pairs from every sentence in the pool (indices 0..N-1)."""
    X_rows: List[np.ndarray] = []
    y_vals: List[int] = []
    for sentence_tokens in sentences:
        for j in range(len(sentence_tokens) - 1):
            X_rows.append(X[sentence_tokens[j], :])
            y_vals.append(sentence_tokens[j + 1])
    return np.vstack(X_rows), np.asarray(y_vals, dtype=np.int64)


def _empirical_train_ce_full_pool(
    lr: LogisticRegression,
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    num_tokens: int,
) -> float:
    """Empirical train CE: sklearn multiclass log-loss on all full-pool (context, next-token) pairs."""
    classes = lr.classes_
    y_pred_prob = lr.predict_proba(X_pool)
    y_pred_prob_full = np.zeros((X_pool.shape[0], num_tokens))
    y_pred_prob_full[:, classes] = y_pred_prob
    return log_loss(y_pool, y_pred_prob_full, labels=np.arange(num_tokens))


def _accuracy_from_padded_proba(y_true: np.ndarray, y_pred_prob_full: np.ndarray) -> float:
    """Micro accuracy: mean over rows of 1[argmax_j p(y=j|x) == y_true]."""
    y_hat = np.argmax(y_pred_prob_full, axis=1)
    return float(np.mean(y_true == y_hat))


def _train_acc_from_fitted_lr(
    lr: LogisticRegression,
    X_log: np.ndarray,
    y_log: np.ndarray,
    num_tokens: int,
) -> float:
    """Unweighted micro accuracy on the training rows (same argmax as CE, ignores sample weights)."""
    classes = lr.classes_
    y_pred_prob_train = lr.predict_proba(X_log)
    y_pred_prob_full = np.zeros((X_log.shape[0], num_tokens))
    y_pred_prob_full[:, classes] = y_pred_prob_train
    return _accuracy_from_padded_proba(y_log, y_pred_prob_full)


def _train_acc_on_full_pool(
    lr: LogisticRegression,
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    num_tokens: int,
) -> float:
    classes = lr.classes_
    y_pred_prob = lr.predict_proba(X_pool)
    y_pred_prob_full = np.zeros((X_pool.shape[0], num_tokens))
    y_pred_prob_full[:, classes] = y_pred_prob
    return _accuracy_from_padded_proba(y_pool, y_pred_prob_full)


def build_validation_arrays(
    P: np.ndarray,
    X: np.ndarray,
    num_tokens: int,
    num_val_sentences: int,
    geom_p_val: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    sentences_val: List[List[int]] = []
    y_parts: List[np.ndarray] = []
    for _ in range(num_val_sentences):
        sentence_length = np.random.geometric(geom_p_val) + 1
        sentence_tokens_val: List[int] = []
        j = 0
        while j < sentence_length:
            if j == 0:
                token = np.random.randint(num_tokens)
            else:
                token = np.random.choice(num_tokens, p=P[token, :])
            sentence_tokens_val.append(token)
            j += 1
        y_parts.append(np.array(sentence_tokens_val[1:], dtype=np.int64))
        sentences_val.append(sentence_tokens_val[:-1])

    ctx_idx = np.concatenate(sentences_val).astype(np.int64)
    x_val = X[ctx_idx]
    y_val = np.concatenate(y_parts)
    return x_val, y_val, ctx_idx


def _test_ce_kl_true(
    P: np.ndarray,
    q_hat_full: np.ndarray,
    context_token_idx: np.ndarray,
    eps: float = 1e-12,
) -> Tuple[float, float]:
    """True test CE / KL: p* = P[context_token, :] vs model rows q_hat_full."""
    ctx = context_token_idx.astype(np.int64, copy=False)
    p_rows = P[ctx].astype(float, copy=False)
    p_safe = np.clip(p_rows, eps, 1.0)
    p_safe /= p_safe.sum(axis=1, keepdims=True)
    q = np.clip(q_hat_full, eps, 1.0)
    q /= q.sum(axis=1, keepdims=True)
    log_q = np.log(q)
    ce_rows = -np.sum(p_safe * log_q, axis=1)
    hp_rows = -np.sum(p_safe * np.log(p_safe), axis=1)
    kl_rows = ce_rows - hp_rows
    return float(np.mean(ce_rows)), float(np.mean(kl_rows))


def fit_and_evaluate(
    X_log: np.ndarray,
    y_log: np.ndarray,
    X: np.ndarray,
    W_star: np.ndarray,
    P: np.ndarray,
    num_tokens: int,
    num_sentences: int,
    logging_method: str,
    geom_p_val: float,
    Weight_lr: Optional[np.ndarray] = None,
    val_xy: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    pool_xy: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[float, float, float, float, float]:
    if logging_method == "Cluster":
        lr = LogisticRegression(solver="newton-cg")
        lr.fit(X_log, y_log, sample_weight=Weight_lr)
    else:
        lr = LogisticRegression(solver="newton-cg")
        lr.fit(X_log, y_log)

    W_hat = lr.coef_
    classes = lr.classes_

    # Some runs/budgets may not observe all token classes.
    # Pad learned weights back to full vocabulary size so score tensors align.
    W_hat_full = np.zeros((num_tokens, W_hat.shape[1]))
    W_hat_full[classes] = W_hat

    # --- Train-side metrics (disabled) ---
    # train_ce_true, train_kl_true = _true_train_ce_and_kl_uniform(P, lr, X, num_tokens)
    # train_acc_subset = _train_acc_from_fitted_lr(lr, X_log, y_log, num_tokens)
    # if pool_xy is not None:
    #     X_pool, y_pool = pool_xy
    #     if _COMPUTE_EMPIRICAL_FULL_POOL_METRICS:
    #         train_ce_entire = _empirical_train_ce_full_pool(lr, X_pool, y_pool, num_tokens)
    #         train_acc_entire = _train_acc_on_full_pool(lr, X_pool, y_pool, num_tokens)
    #     else:
    #         train_ce_entire = float("nan")
    #         train_acc_entire = float("nan")
    # else:
    #     train_ce_entire = train_ce_true
    #     train_acc_entire = train_acc_subset

    scores = np.einsum("ij,kj->ik", X, W_star)
    scores -= scores.max(axis=-1)[:, np.newaxis]

    scores_hat = np.einsum("ij,kj->ik", X, W_hat_full)
    scores_hat -= scores_hat.max(axis=-1)[:, np.newaxis]

    score_diff = scores - scores_hat
    max_pred_error = np.linalg.norm(score_diff, axis=-1).max()
    mean_pred_error = np.linalg.norm(score_diff, axis=-1).mean()

    if val_xy is not None:
        x_val, y_val, val_context_idx = val_xy
    else:
        x_val, y_val, val_context_idx = build_validation_arrays(
            P, X, num_tokens, num_sentences, geom_p_val
        )

    # Keep this unused line as in your original
    _y_pred = lr.predict(x_val)
    y_pred_prob = lr.predict_proba(x_val)
    y_pred_prob_full = np.zeros((x_val.shape[0], num_tokens))
    y_pred_prob_full[:, classes] = y_pred_prob

    test_ce_empirical = log_loss(y_val, y_pred_prob_full, labels=np.arange(num_tokens))
    test_ce_true, test_kl_true = _test_ce_kl_true(P, y_pred_prob_full, val_context_idx)
    return (
        max_pred_error,
        mean_pred_error,
        test_ce_empirical,
        test_ce_true,
        test_kl_true,
    )


# ----------------- Helpers for Experiment -----------------

def build_transition_matrix(X: np.ndarray, W_star: np.ndarray) -> np.ndarray:
    scores = np.einsum("ij,kj->ik", X, W_star)
    scores -= scores.max(axis=-1)[:, np.newaxis]
    P = np.exp(scores)
    P /= P.sum(axis=-1)[:, np.newaxis]
    return P


def generate_sentences(P: np.ndarray, num_sentences: int, num_tokens: int, geom_p_train: float) -> List[List[int]]:
    sentences = []
    for _ in range(num_sentences):
        sentence_length = np.random.geometric(geom_p_train) + 1
        sentence_tokens = []
        j = 0
        while j < sentence_length:
            if j == 0:
                token = np.random.randint(num_tokens)
            else:
                token = np.random.choice(num_tokens, p=P[token, :])
            sentence_tokens.append(token)
            j += 1
        sentences.append(sentence_tokens)
    return sentences


def compute_covariances(sentences: List[List[int]], X: np.ndarray, d: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    num_sentences = len(sentences)

    V_token = np.zeros((num_sentences, d, d))
    for i in range(num_sentences):
        sentence_tokens = sentences[i][:-1]
        V_token[i, :, :] = X[sentence_tokens, :].T.dot(X[sentence_tokens, :])

    V_sentence = np.zeros((num_sentences, d, d))
    for i in range(num_sentences):
        sentence_tokens = sentences[i]
        V_sentence[i, :, :] = np.outer(X[sentence_tokens, :].sum(axis=0), X[sentence_tokens, :].sum(axis=0))

    V_avg = np.zeros((num_sentences, d, d))
    for i in range(num_sentences):
        sentence_tokens = sentences[i]
        mean_vec = (X[sentence_tokens, :].sum(axis=0)) / len(sentence_tokens)
        V_avg[i, :, :] = np.outer(mean_vec, mean_vec)

    X_sentences = np.zeros((num_sentences, d))
    for i in range(num_sentences):
        sentence_tokens = sentences[i]
        X_sentences[i] = X[sentence_tokens, :].sum(axis=0)

    return V_token, V_sentence, V_avg, X_sentences


def make_n_list(cfg: Dict, num_sentences: int) -> np.ndarray:
    """
    Build n_list (training budgets n_val).

    Supports ``n_list.segments`` (list of ``{start, stop, step}``) or a single
    ``start`` / ``stop`` / ``step`` triple. Otherwise uses a default arange.
    """
    ncfg = cfg.get("n_list")
    if ncfg is not None and "segments" in ncfg:
        parts: List[np.ndarray] = []
        for seg in ncfg["segments"]:
            parts.append(
                np.arange(int(seg["start"]), int(seg["stop"]), int(seg["step"]), dtype=np.int64)
            )
        out = np.unique(np.concatenate(parts))
        return np.sort(out)

    if ncfg is not None and all(k in ncfg for k in ("start", "stop", "step")):
        start = int(ncfg["start"])
        stop = int(ncfg["stop"])
        step = int(ncfg["step"])
        return np.arange(start, stop, step)

    return np.arange(num_sentences // 10, 2 * num_sentences // 4 + 100, 500)


def init_results(methods: List[str], runs: int, n_list: np.ndarray) -> Dict:
    metrics = [
        "Max prediction error (score L2)",
        "Mean prediction error (score L2)",
        "Test CE (empirical)",
        "Test CE (True)",
        "Test KL (True)",
    ]
    results = {}
    for m in methods:
        results[m] = {metric: np.zeros((runs, n_list.size)) for metric in metrics}
    return results


def load_config(path: str) -> Dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_results(results: Dict, path: str):
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(results, f)


def output_path_for_sigma(out_path: str, sigma: float) -> str:
    root, ext = os.path.splitext(out_path)
    if not ext:
        ext = ".pkl"
    return f"{root}_sigma_{sigma:g}{ext}"


# ----------------- Word2Vec embedding construction -----------------

def build_word_embeddings(d: int, num_tokens: int, sigma: float = 1.0, model=None):
    """Project 300-d word2vec vectors to ``d`` dims with a Gaussian matrix.

    ``sigma`` scales the **projection** Gaussian (same role as embedding noise in the
    spectrum notebook). Pass a pre-loaded ``model`` to avoid reloading weights on
    every call (e.g. sweeps).
    """
    proj = sigma * np.random.normal(size=(d, 300))

    if model is None:
        model = api.load("word2vec-google-news-300")

    vocab = list(model.key_to_index.keys())
    random_words = random.sample(vocab, num_tokens)

    word_vectors = {word: model[word] for word in random_words}

    X = np.zeros((num_tokens, d))
    for i, (word, vector) in enumerate(word_vectors.items()):
        # Original printed; we omit prints for cleanliness (no effect on RNG)
        X[i] = np.matmul(proj, vector)
    return X


# ----------------- Main -----------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)

    # FIXED SEED (requested)
    seed = int(cfg["seed"])
    np.random.seed(seed)
    random.seed(seed)

    d = int(cfg["d"])
    num_tokens = int(cfg["num_tokens"])
    num_sentences = int(cfg["num_sentences"])
    runs = int(cfg["runs"])

    sigma_list_raw = cfg.get("sigma_list")
    if sigma_list_raw is not None:
        sigma_list = [float(s) for s in sigma_list_raw]
    else:
        sigma_list = [float(cfg.get("sigma", 1.0))]

    geom_p_train = float(cfg["geom_p_train"])
    geom_p_val = float(cfg["geom_p_val"])
    v_raw = cfg.get("validation_num_sentences")
    validation_num_sentences = int(num_sentences if v_raw is None else v_raw)

    alloc_n_raw = cfg.get("alloc_n")
    if alloc_n_raw is None:
        alloc_n = num_sentences
    else:
        alloc_n = int(alloc_n_raw)
    if alloc_n < num_sentences:
        raise ValueError(
            f"alloc_n ({alloc_n}) must be >= num_sentences ({num_sentences}) "
            "for full-pool allocation and entire-training-set CE."
        )

    methods = list(cfg["methods"])

    kde_B = int(cfg["kde"]["B"])
    kde_R = int(cfg["kde"]["R"])
    kde_seed = int(cfg["kde"]["seed"])

    cluster_lambda = float(cfg["cluster"]["lambda"])
    cluster_n_clusters = int(cfg["cluster"]["n_clusters"])
    cluster_random_state = int(cfg["cluster"]["random_state"])

    out_path = cfg["output_path"]

    # Projected word2vec table Z; used embeddings are X = sigma * Z for each sigma.
    Z = build_word_embeddings(d=d, num_tokens=num_tokens)

    n_list = make_n_list(cfg, num_sentences)
    if n_list.max() > num_sentences:
        raise ValueError(
            f"n_list max ({n_list.max()}) exceeds num_sentences / N ({num_sentences})."
        )
    if n_list.max() > alloc_n:
        raise ValueError(
            f"n_list max ({n_list.max()}) exceeds alloc_n ({alloc_n}); set alloc_n >= max budget."
        )

    written_paths: List[str] = []

    for sigma in tqdm(sigma_list, desc="sigma"):
        results = init_results(methods, runs, n_list)
        token_diag = init_token_diagnostics(methods, runs, n_list)
        selection_diag = init_selection_diagnostics(
            methods, runs, num_sentences, alloc_n
        )
        X = sigma * Z

        for run in tqdm(range(runs), desc=f"runs σ={sigma}", leave=False):
            theta_star = np.random.randn(d)  # keep same line (unused)
            _ = theta_star

            W_star = np.random.randn(num_tokens, d)
            P = build_transition_matrix(X, W_star)

            sentences = generate_sentences(P, num_sentences, num_tokens, geom_p_train)
            pool_xy = log_data_all_sentences(sentences, X)

            V_token, V_sentence, V_avg, X_sentences = compute_covariances(sentences, X, d)
            selection_diag["coords_2d"][run] = pca_sentence_coords(X_sentences)

            val_xy = build_validation_arrays(
                P, X, num_tokens, validation_num_sentences, geom_p_val
            )

            for logging_method in methods:
                n = alloc_n  # exactly your hardcoded n = 5000

                if logging_method == "OD":
                    alloc = select_od(V_token, d, n, num_sentences)
                    prob_clustering = cluster_labels = None
                elif logging_method == "Sentence":
                    alloc = select_sentence(V_sentence, d, n, num_sentences)
                    prob_clustering = cluster_labels = None
                elif logging_method == "Average":
                    alloc = select_average(V_avg, d, n, num_sentences)
                    prob_clustering = cluster_labels = None
                elif logging_method == "Cluster":
                    alloc, prob_clustering, cluster_labels = select_cluster(
                        X_sentences, sentences, X, num_sentences, n,
                        lamdba=cluster_lambda, n_clusters=cluster_n_clusters, random_state=cluster_random_state
                    )
                elif logging_method == "kde":
                    alloc = select_kde(X_sentences, n, seed=kde_seed, B=kde_B, R=kde_R)
                    prob_clustering = cluster_labels = None
                elif logging_method == "Uniform":
                    alloc = select_uniform(num_sentences, n)
                    prob_clustering = cluster_labels = None
                else:
                    raise ValueError(f"Unknown method: {logging_method}")
                selection_diag["alloc"][logging_method][run] = alloc

                for n_list_num, n_val in enumerate(n_list):
                    if logging_method == "Cluster":
                        X_log, y_log, Weight_lr = log_data(
                            sentences, alloc, X, logging_method, int(n_val), prob_clustering, cluster_labels
                        )
                    else:
                        X_log, y_log, _tmp = log_data(sentences, alloc, X, logging_method, int(n_val))
                        Weight_lr = None

                    (
                        max_pred_error,
                        mean_pred_error,
                        test_ce_empirical,
                        test_ce_true,
                        test_kl_true,
                    ) = fit_and_evaluate(
                        X_log,
                        y_log,
                        X,
                        W_star,
                        P,
                        num_tokens,
                        num_sentences,
                        logging_method,
                        geom_p_val=geom_p_val,
                        Weight_lr=Weight_lr,
                        val_xy=val_xy,
                        pool_xy=pool_xy,
                    )

                    results[logging_method]["Max prediction error (score L2)"][run][n_list_num] = max_pred_error
                    results[logging_method]["Mean prediction error (score L2)"][run][n_list_num] = mean_pred_error
                    results[logging_method]["Test CE (empirical)"][run][n_list_num] = test_ce_empirical
                    results[logging_method]["Test CE (True)"][run][n_list_num] = test_ce_true
                    results[logging_method]["Test KL (True)"][run][n_list_num] = test_kl_true

                    stats = compute_token_diag_stats(
                        sentences, alloc, int(n_val), num_tokens
                    )
                    for k in TOKEN_DIAG_KEYS:
                        token_diag[logging_method][k][run, n_list_num] = stats[k]

        sigma_path = output_path_for_sigma(out_path, sigma)
        save_results(results, sigma_path)
        td_path = token_diagnostics_path(sigma_path)
        save_token_diagnostics(token_diag, td_path)
        sd_path = selection_diagnostics_path(sigma_path)
        save_selection_diagnostics(selection_diag, sd_path)
        written_paths.append(sigma_path)
        print(f"Saved token diagnostics to {td_path}")
        print(f"Saved selection diagnostics to {sd_path}")

    for p in written_paths:
        print(f"Saved results to {p}")


if __name__ == "__main__":
    main()
