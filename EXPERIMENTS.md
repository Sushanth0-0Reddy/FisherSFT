# FisherSFT — Experiment Guide

This document describes the three experiments in the FisherSFT paper (arXiv:2505.14826), maps each to its source files and configuration, and provides instructions for reproduction.

All experiments evaluate the same core idea: selecting the most informative subset of training sentences by greedily maximizing the log-determinant of a Fisher information proxy. The experiments differ in the source of token embeddings (synthetic, word2vec, or GPT-2 pre-logit layers) and in the evaluation protocol (prediction error vs. LLM-based text quality judgment).

---

## Overview

| Experiment | Paper Section | Embeddings | Evaluation Metrics | GPU Required |
|---|---|---|---|---|
| Synthetic | 5.1 | Random normal vectors | Max/Mean prediction error; train CE (subset & full N); test CE | No |
| Word Embedding | 5.2 | word2vec projected to low-d | Same metrics as synthetic | No |
| GPT-2 Fine-tuning | 5.3 | GPT-2 pre-logit layer | LLM judge (GPT-4o) | Recommended |

---

## Experiment 1: Synthetic

**Paper reference:** Section 5.1, Figure 1

### Description

Each token is associated with a vector sampled from a standard normal distribution. An autoregressive softmax model with known ground-truth parameters generates sentences. Because the true parameter matrix is known, maximum and mean prediction errors can be computed exactly.

### Parameters (default config)

| Parameter | Value |
|---|---|
| Embedding dimension `d` | 10 |
| Vocabulary size `L` | 20 |
| Number of sentences `N` | 10,000 |
| Sentence length distribution | Geometric(p=0.5) + 1 |
| Allocation budget `alloc_n` | `N` (same as candidate pool; required for full-pool selection) |
| Training subset sizes `n` | From `n_list` in config (e.g. segments: fine grid then coarser steps up to `N`) |
| Independent runs | 20 in default `synthetic/config.yaml` |

### Selection methods compared

Uniform, OD (FisherSFT), Sentence, Average, kde (DensitySampling), Cluster

### File map

```
synthetic/
├── config.yaml          # Experiment configuration
└── synthetic.py         # End-to-end script: data generation, selection, fitting, evaluation
```

### Outputs

```
results_X_sigma_sweep/results_synthetic.pkl    # Dict[method -> Dict[metric -> ndarray(runs, len(n_list))]]
```

### How to run

```bash
python synthetic/synthetic.py --config synthetic/config.yaml
```

**Speed (wall time)** scales roughly with: `runs` × `len(methods)` × `len(n_list)` × (cost of selection + repeated fits). To go faster while iterating:

- Use **`synthetic/config_fast.yaml`** (smaller `N`, fewer runs/methods, coarser `n_list`, smaller **`validation_num_sentences`**).
- Use **`synthetic/config_quick.yaml`** for a medium tradeoff.
- Reduce **`runs`** (wider error bars) or **`n_list`** density / max budget.
- **`validation_num_sentences`** (optional): number of held-out sequences used for **test CE** per run. Default equals `num_sentences`. The code **draws this validation set once per run** and reuses it for every method and budget (much faster than regenerating it for every fit).

### Metrics recorded

- `Maximum prediction error` — worst-case L2 error across all sentences
- `Mean prediction error` — average L2 error across all sentences
- `Cross Entropy Loss on Train Set` — sklearn multiclass log-loss on the training pairs at budget `n`
- `Cross Entropy Loss on Train Set (full N)` — train CE after a separate fit on all `N` sentences (repeated across `n_list` columns for plotting)
- `Cross Entropy Loss on Test Set` — log-loss on a held-out synthetic validation stream (same generative law as training)

---

## Experiment 2: Pre-trained Word Embeddings

**Paper reference:** Section 5.2, Figure 2

### Description

Uses pre-trained word2vec embeddings (Google News, 300 dimensions) projected down to `d=10` via a random Gaussian projection matrix. A random subset of `L` words from the word2vec vocabulary serves as the token set. The autoregressive generation and evaluation procedure is identical to the synthetic experiment, but the token vectors now carry realistic distributional structure from natural language.

### Parameters (default config)

| Parameter | Value |
|---|---|
| Embedding dimension `d` | 10 |
| Vocabulary size `L` (`num_tokens`) | 20 (see `word_embedding/config.yaml`) |
| Number of sentences `N` | 20,000 |
| Sentence length distribution | Geometric(p=0.8) + 1 |
| Allocation budget `alloc_n` | `N` (must be ≥ `num_sentences` for full-pool + full-N train CE) |
| Training subset sizes `n` | From `n_list` in `word_embedding/config.yaml` |
| Independent runs | 20 in default config (adjust as needed) |

### Selection methods compared

Uniform, OD (FisherSFT), Sentence, Average, kde (DensitySampling), Cluster

### File map

```
word_embedding/
├── config.yaml            # Experiment configuration
└── word_embedding.py      # End-to-end script: word2vec download, projection, selection, fitting, evaluation
```

### External dependency

The script downloads `word2vec-google-news-300` (~1.6 GB) via `gensim.downloader`. The file is cached in `~/gensim-data/` after the first download.

### Outputs

```
results_X_sigma_sweep/results_word_10.pkl   # Same structure as synthetic results
```

### How to run

```bash
python word_embedding/word_embedding.py --config word_embedding/config.yaml
```

For a faster CPU-friendly run (as used in the tutorial notebook):

```bash
cp word_embedding/config.yaml word_embedding/config_cpu.yaml
# Ensure alloc_n matches num_sentences (required for full-N train CE)
python word_embedding/word_embedding.py --config word_embedding/config_cpu.yaml
```

### Metrics recorded

Same as the synthetic experiment (including train CE subset, train CE full N, and test CE); see Experiment 1 metrics list.

---

## Experiment 3: GPT-2 Fine-tuning on Shakespeare

**Paper reference:** Section 5.3, Figure 3, Table 1

### Description

This experiment applies FisherSFT to actual LLM fine-tuning. A subset of 10,000 sentence windows is drawn from the Tiny Shakespeare corpus. GPT-2's pre-logit layer embeddings are used to compute token covariances, and the greedy log-determinant allocation selects the most informative sentences. GPT-2 is then fine-tuned on the selected subset and compared against uniform selection. Because the ground-truth model parameters are unknown, evaluation is performed by a GPT-4o judge that rates the fluency of generated text.

This experiment is a multi-step pipeline with four stages.

### Stage 1 — Data preparation

Tokenizes the Tiny Shakespeare corpus using tiktoken's GPT-2 BPE encoding and writes binary files for training and validation.

**File map:**

```
LM/data/shakespeare/
├── input.txt       # Raw Tiny Shakespeare text (downloaded automatically if missing)
├── prepare.py      # Downloads input.txt, tokenizes, writes train.bin and val.bin
├── train.bin       # Generated: training tokens (uint16 memmap)
└── val.bin         # Generated: validation tokens (uint16 memmap)
```

**Command:**

```bash
cd LM
python data/shakespeare/prepare.py
```

### Stage 2 — Allocation (FisherSFT sentence selection)

Loads GPT-2, runs a forward pass on all 10,000 sentence windows to extract pre-logit embeddings, computes per-sentence token covariance matrices, and runs greedy log-determinant maximization to select the top `n` sentences.

**File map:**

```
LM/
├── allocation.py              # Forward pass + greedy allocation
└── allocation_config.yaml     # Configuration
```

**Key configuration:**

| Parameter | Value |
|---|---|
| Model | `gpt2` (HuggingFace) |
| Dataset size `N` | 10,000 |
| Block size | 1,024 tokens |
| Embedding dimension `d` | 768 |
| Sentences to select `n` | 5,000 |
| Device | CUDA (auto-falls back to CPU) |

**Command:**

```bash
python allocation.py
```

**Output:**

```
alloc_10000_5000-shakespeare-different-lengths.pkl   # Ordered array of selected sentence indices
```

### Stage 3 — Fine-tuning GPT-2

Loads the allocation from Stage 2 and fine-tunes GPT-2 under three conditions: (1) OD allocation (FisherSFT), (2) uniform random selection, and (3) full dataset. For OD and uniform, training is repeated at each budget in the `runs` list. Checkpoints are saved at the best validation loss.

**File map:**

```
LM/
├── train.py              # Fine-tuning loop for OD, uniform, and full
└── train_config.yaml     # Configuration
```

**Key configuration:**

| Parameter | Value |
|---|---|
| Model | `gpt2` |
| Training budgets `n` | 50, 100, 200, 300, 400, 500, 1000, 2000, 3000, 4000, 5000 |
| Epochs | 1 |
| Learning rate | 3e-4 |
| Evaluation interval | Every 10 steps |

**Command:**

```bash
python train.py
```

**Output:**

```
out-shakespeare/GPT-sentence/
├── ckpt-OD-{n}.pt       # Checkpoint for FisherSFT allocation at budget n
├── ckpt-unif-{n}.pt     # Checkpoint for uniform selection at budget n
└── ckpt-full.pt         # Checkpoint trained on all data
```

### Stage 4 — Text generation

Loads fine-tuned checkpoints and generates text from a set of prompt phrases. The generated samples can then be evaluated by an external LLM judge.

**File map:**

```
LM/
├── generate_sentence.py      # Text generation from checkpoints
└── generate_config.yaml      # Prompts, sampling parameters, checkpoint paths
```

**Key configuration:**

| Parameter | Value |
|---|---|
| Prompts | 10 phrases (e.g., "There's got to be a motive") |
| Max new tokens | 500 |
| Temperature | 1.0 |
| Top-k | 100 |
| Budget sizes | 50, 100, 200, 500, 1000, 2000, 5000 |

**Command:**

```bash
python generate_sentence.py
```

**Output:**

```
text-shakespeare/GPT-sentence/
└── samples_generated_{n}_100.txt   # Generated text for each budget n
```

### Evaluation protocol (external, not in repo)

The paper uses GPT-4o as a judge. For each budget `n`, text generated by FisherSFT and a baseline method is presented side-by-side (in randomized order) with the prompt:

> You are a judge of Shakespeare text. Respond 2 if the text inside \<tag2\> is more fluent Shakespeare text than the text inside \<tag1\>. Respond 1 otherwise.

The win rate of FisherSFT over each baseline is reported in Table 1 of the paper.

---

## Shared code structure

All three experiments follow a common pattern:

1. **Embed** — Construct or extract token embedding vectors
2. **Select** — Choose `n` sentences using each method (Uniform, OD, Sentence, Average, kde, Cluster)
3. **Fit** — Train a model on the selected subset
4. **Evaluate** — Measure prediction error or text quality

The synthetic and word-embedding experiments share identical selection and evaluation logic (multinomial logistic regression with known ground truth). The GPT-2 experiment replaces the logistic regression with actual LLM fine-tuning and substitutes numerical error metrics with LLM-based qualitative evaluation.

---

## Spectrum diagnostics notebook (`C_t_spectrum_steps.ipynb`)

Optional exploratory notebook (synthetic and word2vec) that builds \(C_t=\mathrm{diag}(p_t)-p_tp_t^\top\) at each logged context and summarizes eigenvalues of the positive part. It defines **`log_vol_ratio`** \(=\log V_t\) as in the notebook intro, and

\[
R_t=\frac{\sum_{k=1}^{L-1}\log\lambda^+_{t,k}}{(L-1)\,\log\lambda^+_{t,\min}},
\]

stored as **`R_t`** (signed) and **`R_t_mag`** \(=|R_t|\), with **`log_lam_min_pos`** \(=\log\lambda^+_{t,\min}\) in the denominator (not \(\lambda^+_{t,\min}\) itself).

---

## Tutorial notebook

The file `fisherSFT_tutorial.ipynb` implements a scaled-down version of Experiment 2 (word embeddings) with reduced parameters (`num_sentences=5000`, `runs=3`, `alloc_n=2000`) suitable for CPU execution. It produces a single plot: Cross Entropy Loss on Test Set vs. number of training samples, comparing all six selection methods.
