import argparse
from typing import Dict, List, Tuple

import numpy as np
import torch

import word_embedding as base


USE_TORCH = False
TORCH_DEVICE = torch.device("cpu")
TORCH_DTYPE = torch.float32


def _resolve_device(device_pref: str) -> torch.device:
    pref = (device_pref or "auto").lower()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if pref == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device("cpu")


_base_load_config = base.load_config
_base_build_word_embeddings = base.build_word_embeddings


def _patched_load_config(path: str) -> Dict:
    global USE_TORCH, TORCH_DEVICE, TORCH_DTYPE
    cfg = _base_load_config(path)
    gpu_cfg = cfg.get("gpu", {}) if isinstance(cfg, dict) else {}
    enabled = bool(gpu_cfg.get("enabled", True))
    device_pref = str(gpu_cfg.get("device", "auto"))
    dtype_pref = str(gpu_cfg.get("dtype", "float32")).lower()

    TORCH_DEVICE = _resolve_device(device_pref)
    USE_TORCH = enabled

    if dtype_pref == "float64":
        TORCH_DTYPE = torch.float64
    else:
        TORCH_DTYPE = torch.float32

    print(f"[word_embedding_gpu] enabled={USE_TORCH} device={TORCH_DEVICE} dtype={TORCH_DTYPE}")
    return cfg


def _to_tensor(x: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(x, device=TORCH_DEVICE, dtype=TORCH_DTYPE)


def _to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def build_transition_matrix_gpu(X: np.ndarray, W_star: np.ndarray) -> np.ndarray:
    if not USE_TORCH:
        return base.build_transition_matrix(X, W_star)
    Xt = _to_tensor(X)
    Wt = _to_tensor(W_star)
    scores = Xt @ Wt.T
    scores = scores - scores.max(dim=-1, keepdim=True).values
    probs = torch.softmax(scores, dim=-1)
    return _to_numpy(probs)


def compute_covariances_gpu(
    sentences: List[List[int]], X: np.ndarray, d: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not USE_TORCH:
        return base.compute_covariances(sentences, X, d)

    num_sentences = len(sentences)
    Xt = _to_tensor(X)

    V_token = torch.zeros((num_sentences, d, d), device=TORCH_DEVICE, dtype=TORCH_DTYPE)
    V_sentence = torch.zeros((num_sentences, d, d), device=TORCH_DEVICE, dtype=TORCH_DTYPE)
    V_avg = torch.zeros((num_sentences, d, d), device=TORCH_DEVICE, dtype=TORCH_DTYPE)
    X_sentences = torch.zeros((num_sentences, d), device=TORCH_DEVICE, dtype=TORCH_DTYPE)

    for i, sentence in enumerate(sentences):
        idx_full = torch.as_tensor(sentence, device=TORCH_DEVICE, dtype=torch.long)
        sent_x = Xt[idx_full]
        sent_sum = sent_x.sum(dim=0)
        sent_mean = sent_sum / float(len(sentence))
        V_sentence[i] = torch.outer(sent_sum, sent_sum)
        V_avg[i] = torch.outer(sent_mean, sent_mean)
        X_sentences[i] = sent_sum

        if len(sentence) > 1:
            idx_tok = torch.as_tensor(sentence[:-1], device=TORCH_DEVICE, dtype=torch.long)
            tok_x = Xt[idx_tok]
            V_token[i] = tok_x.T @ tok_x

    return _to_numpy(V_token), _to_numpy(V_sentence), _to_numpy(V_avg), _to_numpy(X_sentences)


def _select_greedy(V_arr: np.ndarray, d: int, n: int, num_sentences: int) -> np.ndarray:
    if not USE_TORCH:
        return base.select_od(V_arr, d, n, num_sentences)

    V_all = _to_tensor(V_arr)
    V = torch.eye(d, device=TORCH_DEVICE, dtype=TORCH_DTYPE)
    active = torch.ones(num_sentences, device=TORCH_DEVICE, dtype=TORCH_DTYPE)
    alloc = torch.zeros(n, device=TORCH_DEVICE, dtype=torch.long)

    neg_inf = torch.tensor(float("-inf"), device=TORCH_DEVICE, dtype=TORCH_DTYPE)
    for t in range(n):
        V_next = V.unsqueeze(0) + active.view(-1, 1, 1) * V_all
        sign, logabsdet = torch.linalg.slogdet(V_next)
        scores = torch.where(sign > 0, logabsdet, neg_inf)
        next_idx = int(torch.argmax(scores).item())
        alloc[t] = next_idx
        V = V + V_all[next_idx]
        active[next_idx] = 0.0

    return _to_numpy(alloc).astype(int)


def select_od_gpu(V_token: np.ndarray, d: int, n: int, num_sentences: int) -> np.ndarray:
    return _select_greedy(V_token, d, n, num_sentences)


def select_sentence_gpu(V_sentence: np.ndarray, d: int, n: int, num_sentences: int) -> np.ndarray:
    return _select_greedy(V_sentence, d, n, num_sentences)


def select_average_gpu(V_avg: np.ndarray, d: int, n: int, num_sentences: int) -> np.ndarray:
    return _select_greedy(V_avg, d, n, num_sentences)


def build_word_embeddings_gpu(d: int, num_tokens: int, sigma: float = 1.0, model=None) -> np.ndarray:
    # Keep exact sampling/model load behavior from the original function.
    X = _base_build_word_embeddings(d=d, num_tokens=num_tokens, sigma=sigma, model=model)
    if not USE_TORCH:
        return X

    # Move embedding projection output through the selected device/dtype.
    Xt = _to_tensor(X)
    return _to_numpy(Xt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args, _ = parser.parse_known_args()
    _patched_load_config(args.config)

    base.load_config = _patched_load_config
    base.build_transition_matrix = build_transition_matrix_gpu
    base.compute_covariances = compute_covariances_gpu
    base.select_od = select_od_gpu
    base.select_sentence = select_sentence_gpu
    base.select_average = select_average_gpu
    base.build_word_embeddings = build_word_embeddings_gpu
    base.main()


if __name__ == "__main__":
    main()
