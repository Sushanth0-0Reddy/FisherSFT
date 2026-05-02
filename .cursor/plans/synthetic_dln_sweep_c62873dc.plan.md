---
name: Synthetic dLN Sweep
overview: Set up controlled sweeps over d, L, and N for the synthetic experiment, then aggregate runs to quantify how final loss changes while keeping budget effects comparable.
todos:
  - id: define-grid
    content: Define controlled d/L/N sweep grid and fixed comparison budget.
    status: completed
  - id: prepare-configs
    content: Create per-sweep YAML configs derived from synthetic/config.yaml with unique output paths.
    status: completed
  - id: run-sweeps
    content: Execute synthetic.py for all sweep points with consistent methods and runs.
    status: in_progress
  - id: aggregate-metrics
    content: Extract final CE loss (or AUC) per method and compute mean/std across runs.
    status: completed
  - id: plot-summary
    content: Add final-loss-vs-d/L/N plots to synthetic_plots.ipynb and compare OD vs baselines.
    status: completed
---

# Plan: Analyze Synthetic Final Loss vs d, L, N

## Goal

Measure how `Cross Entropy Loss on Test Set` (and optionally max/mean prediction error) changes with `d`, `num_tokens` (L), and `num_sentences` (N), while reusing the existing synthetic pipeline in [`/Users/sushanth/Github/FisherSFT/synthetic/synthetic.py`](/Users/sushanth/Github/FisherSFT/synthetic/synthetic.py).

## Sweep design

- Start from baseline config in [`/Users/sushanth/Github/FisherSFT/synthetic/config.yaml`](/Users/sushanth/Github/FisherSFT/synthetic/config.yaml).
- Use one-factor-at-a-time sweeps first (hold two variables fixed, vary one):
- **d sweep:** `d in {5, 10, 20, 40}` with `L=20`, `N=10000`
- **L sweep:** `num_tokens in {10, 20, 40}` with `d=10`, `N=10000`
- **N sweep:** `num_sentences in {3000, 10000, 30000}` with `d=10`, `L=20`
- Keep method set stable for comparability (recommended: `Uniform`, `OD`, `Sentence`; optionally full six methods if runtime allows).

## Keep budget axis comparable

- Since you already analyzed effect of `n`, summarize each run by a **final-loss-at-fixed-budget** statistic:
- Option A (recommended): loss at the largest common `n` across all settings.
- Option B: area-under-curve over `n_list` (AUC) for robustness.
- Ensure `alloc_n >= max(n_list)` for every sweep config.

## Execution outputs

- Create separate output files per sweep point (e.g., `results/sweeps/synthetic/d_10.pkl`) to avoid overwrite.
- Use the existing result tensor shape from `synthetic.py` (`runs x len(n_list)` per method/metric), then aggregate in plotting notebook.

## Analysis notebook additions

- In [`/Users/sushanth/Github/FisherSFT/synthetic_plots.ipynb`](/Users/sushanth/Github/FisherSFT/synthetic_plots.ipynb), add:
- loader for multiple result files,
- extraction of final CE loss per method,
- mean ± std across runs,
- three summary plots:
- final loss vs d,
- final loss vs L,
- final loss vs N.
- Optional: plot OD minus Uniform delta to emphasize sample-efficiency gain sensitivity.

## Interpretation checks

- Verify expected directionality:
- Increasing d or L should generally make the problem harder (higher loss at fixed budget).
- Increasing N can help OD more than Uniform (richer candidate pool for selection).
- Report uncertainty with run-level std (same convention you already use for error bands).
- Have a samller number of runs 5