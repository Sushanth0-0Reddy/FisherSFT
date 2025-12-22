import os
import argparse
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
from sklearn.metrics import log_loss
import yaml


# ----------------- Utility Functions -----------------

def generate_lsh_functions(R: int, B_dim: int):
    """Generate R locality-sensitive hash functions using random projections."""
    random_vectors = [np.random.randn(B_dim) for _ in range(R)]

    def hash_function(x, random_vector):
        return (np.dot(x, random_vector) >= 0).astype(int)

    return [lambda x, rv=rv: hash_function(x, rv) for rv in random_vectors]


def binary_to_decimal(binary_array: np.ndarray) -> int:
    """Convert a binary array to an integer."""
    return int(np.dot(binary_array, 2 ** np.arange(binary_array.size)[::-1]))


def inverse_propensity_sampling(D: np.ndarray, k: int, kernel_function, B: int, R: int) -> np.ndarray:
    """Inverse Propensity Sampling via KDE with LSH."""
    N = len(D)
    D = np.array(D)

    S = np.zeros((R, B), dtype=int)
    hash_functions = generate_lsh_functions(R, len(D[0]))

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
    n_clusters: int = 20,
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


def select_kde(X_sentences: np.ndarray, n: int, B: int, R: int) -> np.ndarray:
    """KDE-based selection strategy."""
    kernel_function = None
    return inverse_propensity_sampling(X_sentences, n, kernel_function, B, R)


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
) -> Tuple[float, float, float]:
    if logging_method == "Cluster":
        lr = LogisticRegression(solver="newton-cg")
        lr.fit(X_log, y_log, sample_weight=Weight_lr)
    else:
        lr = LogisticRegression(solver="newton-cg")
        lr.fit(X_log, y_log)

    W_hat = lr.coef_
    classes = lr.classes_

    # Pad learned weights to all tokens so shapes align (num_tokens x d)
    W_hat_full = np.zeros((num_tokens, W_hat.shape[1]))
    W_hat_full[classes] = W_hat

    scores = np.einsum("ij,kj->ik", X, W_star)
    scores -= scores.max(axis=-1)[:, np.newaxis]

    scores_hat = np.einsum("ij,kj->ik", X, W_hat_full)
    scores_hat -= scores_hat.max(axis=-1)[:, np.newaxis]

    score_diff = scores - scores_hat
    max_pred_error = np.linalg.norm(score_diff, axis=-1).max()
    mean_pred_error = np.linalg.norm(score_diff, axis=-1).mean()

    # Validation set (same structure as original)
    sentences_val = []
    y_val = []
    for _ in range(num_sentences):
        sentence_length = np.random.geometric(geom_p_val) + 1
        sentence_tokens_val = []
        j = 0
        while j < sentence_length:
            if j == 0:
                token = np.random.randint(num_tokens)
            else:
                token = np.random.choice(num_tokens, p=P[token, :])
            sentence_tokens_val.append(token)
            j += 1
        y_val.append(sentence_tokens_val[1:])
        sentences_val.append(sentence_tokens_val[:-1])

    x_val = X[np.concatenate(sentences_val)]
    y_val = np.concatenate(y_val)

    # Keep this unused line exactly as in the original
    _y_pred = lr.predict(x_val)

    # Pad predict_proba probabilities to all tokens
    y_pred_prob = lr.predict_proba(x_val)
    y_pred_prob_full = np.zeros((x_val.shape[0], num_tokens))
    y_pred_prob_full[:, classes] = y_pred_prob

    ce_loss = log_loss(y_val, y_pred_prob_full, labels=np.arange(num_tokens))
    return max_pred_error, mean_pred_error, ce_loss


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
    Build n_list.
    If cfg contains an 'n_list' section with start/stop/step, use that.
    Otherwise, fall back to the original:
      np.arange(num_sentences // 100, 2 * num_sentences // 10 + 100, 100)
    """
    ncfg = cfg.get("n_list")
    if ncfg is not None and all(k in ncfg for k in ("start", "stop", "step")):
        start = int(ncfg["start"])
        stop = int(ncfg["stop"])
        step = int(ncfg["step"])
        return np.arange(start, stop, step)

    return np.arange(num_sentences // 100, 2 * num_sentences // 10 + 100, 100)


def init_results(methods: List[str], runs: int, n_list: np.ndarray) -> Dict:
    metrics = ["Maximum prediction error", "Mean prediction error", "Cross Entropy Loss on Test Set"]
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config) or {}

    # Support both the new "flat" config and the older nested "data"/"output" layout.
    def _get(key, *, section=None, default=None):
        if key in cfg:
            return cfg[key]
        if section is not None and section in cfg and key in cfg[section]:
            return cfg[section][key]
        return default

    # FIXED SEED (requested) – fall back to random if not provided
    seed_val = _get("seed", default=None)
    if seed_val is not None:
        np.random.seed(int(seed_val))

    d = int(_get("d", section="data"))
    num_tokens = int(_get("num_tokens", section="data"))
    num_sentences = int(_get("num_sentences", section="data"))
    runs = int(_get("runs", default=20))

    sigma = float(_get("sigma", default=0.5))  # keep exact variable (unused)
    _ = sigma

    geom_p_train = float(_get("geom_p_train", section="data", default=0.5))
    geom_p_val = float(_get("geom_p_val", section="evaluation", default=0.5))

    alloc_n = int(_get("alloc_n", default=2000))

    methods_cfg = _get("methods", default=None)
    if methods_cfg is None:
        methods = ["Uniform", "OD", "Sentence", "Average", "kde", "Cluster"]
    else:
        methods = list(methods_cfg)

    kde_B = int(_get("B", section="kde", default=100))
    kde_R = int(_get("R", section="kde", default=20))

    cluster_lambda = float(_get("lambda", section="cluster", default=0.1))
    cluster_n_clusters = int(_get("n_clusters", section="cluster", default=20))
    cluster_random_state = int(_get("random_state", section="cluster", default=0))

    out_path = _get("output_path", section="output", default="./results/results_synthetic.pkl")

    # Exactly as original ordering:
    X = np.random.randn(num_tokens, d) / np.sqrt(d)
    _W_star_init = np.random.randn(num_tokens, d)  # original had this before the loop (unused later)
    _ = _W_star_init

    n_list = make_n_list(cfg, num_sentences)
    results = init_results(methods, runs, n_list)

    for run in tqdm(range(runs), desc="runs"):
        theta_star = np.random.randn(d)  # keep same line (unused)
        _ = theta_star

        W_star = np.random.randn(num_tokens, d)
        P = build_transition_matrix(X, W_star)

        sentences = generate_sentences(P, num_sentences, num_tokens, geom_p_train)

        V_token, V_sentence, V_avg, X_sentences = compute_covariances(sentences, X, d)

        for logging_method in methods:
            n = alloc_n  # exactly your hardcoded n=2000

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
                alloc = select_kde(X_sentences, n, B=kde_B, R=kde_R)
                prob_clustering = cluster_labels = None
            elif logging_method == "Uniform":
                alloc = select_uniform(num_sentences, n)
                prob_clustering = cluster_labels = None
            else:
                raise ValueError(f"Unknown method: {logging_method}")

            for n_list_num, n_val in enumerate(n_list):
                if logging_method == "Cluster":
                    X_log, y_log, Weight_lr = log_data(
                        sentences, alloc, X, logging_method, int(n_val), prob_clustering, cluster_labels
                    )
                else:
                    X_log, y_log, _tmp = log_data(sentences, alloc, X, logging_method, int(n_val))
                    Weight_lr = None

                max_pred_error, mean_pred_error, ce_loss = fit_and_evaluate(
                    X_log, y_log, X, W_star, P,
                    num_tokens, num_sentences, logging_method,
                    geom_p_val=geom_p_val,
                    Weight_lr=Weight_lr
                )

                results[logging_method]["Maximum prediction error"][run][n_list_num] = max_pred_error
                results[logging_method]["Mean prediction error"][run][n_list_num] = mean_pred_error
                results[logging_method]["Cross Entropy Loss on Test Set"][run][n_list_num] = ce_loss

    save_results(results, out_path)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
