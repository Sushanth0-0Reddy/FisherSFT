## FisherSFT – Setup and Run Guide

### 1. Create and activate the conda env

From the project root (this folder):

```bash
conda env create -f environment.yml
conda activate fishersft
```

### 2. Install CUDA-enabled PyTorch in the env

The `environment.yml` specifies `pytorch`, but the exact CUDA build depends on the cluster.
After activating `fishersft`, install a GPU-enabled PyTorch that matches your site’s CUDA version.
For example (adjust version if your cluster docs say otherwise):

```bash
conda install -c pytorch -c nvidia pytorch pytorch-cuda=11.8
```

Verify CUDA works (on a GPU node):

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

It should print `True`.

### 3. Run the LM pipeline (Shakespeare)

All commands below are run from the `LM` directory:

```bash
cd LM
```

1. **Prepare data**

   ```bash
   python data/shakespeare/prepare.py
   ```

   - Downloads tiny Shakespeare.
   - Creates `data/shakespeare/train.bin` and `data/shakespeare/val.bin`.

2. **Run allocation**

   ```bash
   python allocation.py
   ```

   - Uses `allocation_config.yaml`.
   - Reads `data/shakespeare/train.bin`.
   - Writes `alloc_10000_5000-shakespeare-different-lengths.pkl`.

3. **Train models**

   ```bash
   python train.py
   ```

   - Uses `train_config.yaml`.
   - Loads `alloc_10000_5000-shakespeare-different-lengths.pkl`.
   - Reads `data/shakespeare/{train,val}.bin`.
   - Saves checkpoints into `out-shakespeare/GPT-sentence/`.

4. **Generate samples**

   ```bash
   python generate_sentence.py
   ```

   - Uses `generate_config.yaml`.
   - Loads checkpoints from `out-shakespeare/GPT-sentence/`.
   - Writes text files into `text-shakespeare/GPT-sentence/`.

### 4. Other experiments

All use the same `fishersft` conda env.

#### Synthetic

From repo root:
```bash
cd synthetic
python synthetic.py --config config.yaml
```
Writes `results/results_synthetic.pkl`.

#### Word embeddings

From repo root:
```bash
python word_embedding/word_embedding.py --config word_embedding/config.yaml
```
Downloads GoogleNews word2vec via gensim; can be large/slow. Writes `results/results_word_10.pkl`.


