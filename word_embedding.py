import gensim.downloader as api
import numpy as np
import random
import joblib
from joblib import Parallel, delayed
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from sklearn.linear_model import LogisticRegression
import time
from scipy.spatial.distance import cdist
from sklearn.metrics import log_loss, accuracy_score
from tqdm import tqdm
import pickle
from sklearn.cluster import KMeans
from sklearn.utils import murmurhash3_32

# ----------------- Utility Functions -----------------

def generate_lsh_functions(R, B, seed):
    """Generate R locality-sensitive hash functions for Euclidean distance using random projections."""
    random_vectors = [np.random.randn(B) for _ in range(R)]
    def hash_function(x, random_vector):
        return (np.dot(x, random_vector) >= 0).astype(int)
    return [lambda x, rv=rv: hash_function(x, rv) for rv in random_vectors]

def binary_to_decimal(binary_array):
    """Convert a binary array to an integer."""
    return int(np.dot(binary_array, 2 ** np.arange(binary_array.size)[::-1]))

def inverse_propensity_sampling(D, k, kernel_function, B, R, seed):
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

def select_uniform(num_sentences, n):
    """Uniform random selection of sentences."""
    return np.random.permutation(num_sentences)[:n]

def select_od(V_token, d, n, num_sentences):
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

def select_sentence(V_sentence, d, n, num_sentences):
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

def select_average(V_avg, d, n, num_sentences):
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

def select_cluster(X_sentences, sentences, X, num_sentences, n, lamdba=0.1, n_clusters=10):
    """
    Cluster-based selection strategy.
    Returns: alloc, prob_clustering, cluster_labels
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=0)
        kmeans.fit(X_sentences)
        distances = cdist(X_sentences, kmeans.cluster_centers_, metric='euclidean')
        cluster_labels = kmeans.labels_
        unique, counts = np.unique(cluster_labels, return_counts=True)
        points_per_cluster = dict(zip(unique, counts))
        sum_distances_per_cluster = []
        for i in range(kmeans.n_clusters):
            cluster_distances = distances[cluster_labels == i, i]
            sum_distances_per_cluster.append(cluster_distances.sum())
        # Find the closest point to each cluster center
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

def select_kde(X_sentences, n, seed=42):
    """KDE-based selection strategy."""
    kernel_function = None
    B = 10
    R = 5
    return inverse_propensity_sampling(X_sentences, n, kernel_function, B, R, seed)

# ----------------- Data Logging and Model Fitting -----------------

def log_data(sentences, alloc, X, logging, n, prob_clustering=None, cluster_labels=None):
    """
    Log features and responses for selected sentences.
    Returns: X_log, y_log, Weight_lr (if Cluster)
    """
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
              if logging == "Cluster":
                weight = 1. / n * 1. / (prob_clustering[cluster_labels[alloc[t]]])
                Weight_lr.append(weight)
          X_log = np.vstack(X_log)
          y_log = np.asarray(y_log)
          if logging == "Cluster":
            Weight_lr = np.asarray(Weight_lr)
        return X_log, y_log, Weight_lr
    else:
        return X_log, y_log, None

def fit_and_evaluate(X_log, y_log, X, W_star, P, sentences, num_tokens, num_sentences, logging, Weight_lr=None):
    """
    Fit logistic regression and evaluate prediction errors and cross-entropy loss.
    Returns: max_pred_error, mean_pred_error, ce_loss
    """
    if logging == "Cluster":
            lr = LogisticRegression(solver="newton-cg")
        lr.fit(X_log, y_log, sample_weight=Weight_lr)
          else:
            lr = LogisticRegression(solver="newton-cg")
            lr.fit(X_log, y_log)
          W_hat = lr.coef_
          scores = np.einsum("ij,kj->ik", X, W_star)
          scores -= scores.max(axis=-1)[:, np.newaxis]
          scores_hat = np.einsum("ij,kj->ik", X, W_hat)
          scores_hat -= scores_hat.max(axis=-1)[:, np.newaxis]
    score_diff = scores - scores_hat
    max_pred_error = np.linalg.norm(score_diff, axis=-1).max()
    mean_pred_error = np.linalg.norm(score_diff, axis=-1).mean()
    # Validation set
          sentences_val = []
          y_val = []
          for i in range(num_sentences):
            sentence_length = np.random.geometric(0.5) + 1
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
          y_pred = lr.predict(x_val)
          y_pred_prob = lr.predict_proba(x_val)
    ce_loss = log_loss(y_val, y_pred_prob)
    return max_pred_error, mean_pred_error, ce_loss

# ----------------- Main Experiment Loop -----------------

if __name__ == "__main__":
    d = 10  # number of features
    num_tokens = 10
    num_sentences = 20000
    sigma = 0.5  # reward noise

    # Project word2vec vectors to d dimensions
    proj = np.random.normal(size=(d, 300))
    print('hi')
    model = api.load("word2vec-google-news-300")
    print('bye')
    vocab = list(model.key_to_index.keys())
    random_words = random.sample(vocab, num_tokens)
    word_vectors = {word: model[word] for word in random_words}
    X = np.zeros((num_tokens, d))
    for i, (word, vector) in enumerate(word_vectors.items()):
        print(f"Word: {word}")
        print(f"Vector: {vector.shape}\n")
        X[i] = np.matmul(proj, vector)
    print(X)

    n_list = np.arange(num_sentences // 10, 2 * num_sentences // 4 + 100, 500)
    runs = 10
    results = {
        "OD": {"Maximum prediction error": np.zeros((runs, n_list.size)), "Mean prediction error": np.zeros((runs, n_list.size)), "Cross Entropy Loss on Test Set": np.zeros((runs, n_list.size))},
        "Uniform": {"Maximum prediction error": np.zeros((runs, n_list.size)), "Mean prediction error": np.zeros((runs, n_list.size)), "Cross Entropy Loss on Test Set": np.zeros((runs, n_list.size))},
        "Sentence": {"Maximum prediction error": np.zeros((runs, n_list.size)), "Mean prediction error": np.zeros((runs, n_list.size)), "Cross Entropy Loss on Test Set": np.zeros((runs, n_list.size))},
        "Average": {"Maximum prediction error": np.zeros((runs, n_list.size)), "Mean prediction error": np.zeros((runs, n_list.size)), "Cross Entropy Loss on Test Set": np.zeros((runs, n_list.size))},
        "Cluster": {"Maximum prediction error": np.zeros((runs, n_list.size)), "Mean prediction error": np.zeros((runs, n_list.size)), "Cross Entropy Loss on Test Set": np.zeros((runs, n_list.size))},
        "kde": {"Maximum prediction error": np.zeros((runs, n_list.size)), "Mean prediction error": np.zeros((runs, n_list.size)), "Cross Entropy Loss on Test Set": np.zeros((runs, n_list.size))}
    }

    for run in tqdm(range(runs)):
        theta_star = np.random.randn(d)
        W_star = np.random.randn(num_tokens, d)
        scores = np.einsum("ij,kj->ik", X, W_star)
        scores -= scores.max(axis=-1)[:, np.newaxis]
        P = np.exp(scores)
        P /= P.sum(axis=-1)[:, np.newaxis]
        # Generate sentences
        sentences = []
        for i in range(num_sentences):
            sentence_length = np.random.geometric(0.8) + 1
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
        # Covariances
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
            V_avg[i, :, :] = np.outer((X[sentence_tokens, :].sum(axis=0)) / len(sentence_tokens), (X[sentence_tokens, :].sum(axis=0)) / len(sentence_tokens))
        X_sentences = np.zeros((num_sentences, d))
        for i in range(num_sentences):
            sentence_tokens = sentences[i]
            X_sentences[i] = X[sentence_tokens, :].sum(axis=0)
        for logging in ["Uniform", "OD", "Sentence", "Average", "kde", "Cluster"]:
            n = 5000
            if logging == "OD":
                alloc = select_od(V_token, d, n, num_sentences)
                prob_clustering = cluster_labels = None
            elif logging == "Sentence":
                alloc = select_sentence(V_sentence, d, n, num_sentences)
                prob_clustering = cluster_labels = None
            elif logging == "Average":
                alloc = select_average(V_avg, d, n, num_sentences)
                prob_clustering = cluster_labels = None
            elif logging == "Cluster":
                alloc, prob_clustering, cluster_labels = select_cluster(X_sentences, sentences, X, num_sentences, n)
            elif logging == "kde":
                alloc = select_kde(X_sentences, n)
                prob_clustering = cluster_labels = None
            elif logging == "Uniform":
                alloc = select_uniform(num_sentences, n)
                prob_clustering = cluster_labels = None
            for n_list_num, n_val in enumerate(n_list):
                if logging == "Cluster":
                    X_log, y_log, Weight_lr = log_data(sentences, alloc, X, logging, n_val, prob_clustering, cluster_labels)
                else:
                    X_log, y_log, _ = log_data(sentences, alloc, X, logging, n_val)
                    Weight_lr = None
                max_pred_error, mean_pred_error, ce_loss = fit_and_evaluate(
                    X_log, y_log, X, W_star, P, sentences, num_tokens, num_sentences, logging, Weight_lr
                )
                results[logging]['Maximum prediction error'][run][n_list_num] = max_pred_error
                results[logging]['Mean prediction error'][run][n_list_num] = mean_pred_error
          results[logging]['Cross Entropy Loss on Test Set'][run][n_list_num] = ce_loss
with open('./results/results_word_10.pkl', 'wb') as f:
        pickle.dump(results, f)