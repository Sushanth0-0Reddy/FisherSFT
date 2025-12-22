import os
import time
import yaml
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import subprocess
import sys

def load_config(config_path="allocation_config.yaml"):
    """Load YAML config file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def prepare_data(config, tokenizer):
    """Prepare training data and attention masks."""
    data_dir = os.path.join(config['data_dir'], config['dataset'])
    data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
    token_lengths = np.random.randint(1, config['block_size'], size=(config['dataset_size']))
    ix = torch.randint(len(data) - config['block_size'], (config['dataset_size'],))
    x_train = torch.stack([
        torch.from_numpy(
            np.concatenate([
                data[i:i+token_lengths[num]],
                tokenizer.eos_token_id * np.ones(config['block_size'] - token_lengths[num])
            ]).astype(np.int64)
        ) for num, i in enumerate(ix)
    ])
    return x_train, token_lengths


def ensure_dataset_prepared(config):
    """
    Ensure train.bin / val.bin exist for the configured dataset.
    For dataset == 'shakespeare', this runs LM/data/shakespeare/prepare.py if needed.
    """
    # data_dir is relative ("data/shakespeare") when running from LM/
    data_dir = os.path.join(config['data_dir'], config['dataset'])
    os.makedirs(data_dir, exist_ok=True)
    train_bin = os.path.join(data_dir, 'train.bin')
    val_bin = os.path.join(data_dir, 'val.bin')

    if os.path.exists(train_bin) and os.path.exists(val_bin):
        return

    if config['dataset'] == "shakespeare":
        # LM/data/shakespeare/prepare.py
        script_path = os.path.join(
            os.path.dirname(__file__),
            "data",
            "shakespeare",
            "prepare.py",
        )
        print(f"[allocation] train/val binaries not found, running {script_path}")
        subprocess.run([sys.executable, script_path], check=True)
    else:
        raise FileNotFoundError(
            f"train.bin / val.bin not found in {data_dir} and no automatic "
            f"preparation is defined for dataset='{config['dataset']}'."
        )

class Data(Dataset):
    """Pairwise dataset for train reward model."""
    def __init__(self, x_train, token_lengths, block_size):
        self.train_data = []
        for num, x in enumerate(x_train):
            self.train_data.append({
                "input_ids": x,
                "attention_mask": np.concatenate([
                    np.ones(token_lengths[num]).astype(np.int64),
                    np.zeros(block_size - token_lengths[num]).astype(np.int64)
                ])
            })
    def __len__(self):
        return len(self.train_data)
    def __getitem__(self, idx):
        return self.train_data[idx]["input_ids"], self.train_data[idx]["attention_mask"]

def compute_token_covariances(model, dataloader, device):
    """Compute token covariances for all samples."""
    all_V = []
    for batch in tqdm(dataloader, desc="Computing token covariances"):
        with torch.no_grad():
            input_ids, attention_mask = batch
            input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
            last_hidden_state = model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            output = last_hidden_state * attention_mask[:, :, None]
            all_V.append(torch.einsum("lti,ltj->lij", output, output).detach().cpu().numpy())
    return np.concatenate(all_V, axis=0)

def greedy_allocation(V_token, n, d, num_sentences, chunk_size, topk, device):
    """Greedy allocation algorithm."""
    alloc = torch.zeros(n, dtype=torch.int32).to(device)
    V = torch.eye(d).to(device)
    active = torch.ones(num_sentences).to(device)
    logdet_list = []
    for start in range(0, num_sentences, chunk_size):
        end = min(start + chunk_size, num_sentences)
        active_chunk = active[start:end]
        V_token_tensor_chunk = torch.tensor(V_token[start:end, :, :]).to(device)
        V_next_chunk = V.unsqueeze(0) + active_chunk[:, None, None] * V_token_tensor_chunk
        _, logdet_chunk = torch.linalg.slogdet(V_next_chunk)
        logdet_list.append(logdet_chunk)
    scores = torch.cat(logdet_list)
    scores = scores - torch.linalg.slogdet(V)[1].item()
    next_item = torch.argmax(scores)
    alloc[0] = next_item
    V += torch.tensor(V_token[next_item, :, :]).to(device)
    active[next_item] = 0
    for t in tqdm(range(1, n), desc="Allocating"):
        sorted_list = torch.argsort(scores * active, descending=True)
        i = 0
        while True:
            start = i * topk
            end = min((i + 1) * topk, len(sorted_list))
            sublist = (sorted_list[start:end]).cpu().detach().numpy()
            V_token_tensor_chunk = torch.tensor(V_token[sublist, :, :]).to(device)
            V_next_chunk = V.unsqueeze(0) + active[sublist][:, None, None] * V_token_tensor_chunk
            _, logdet = torch.linalg.slogdet(V_next_chunk)
            scores[sublist] = logdet - torch.linalg.slogdet(V)[1].item()
            next_item = torch.argmax(scores * active).item()
            if next_item in sorted_list[0:end]:
                alloc[t] = next_item
                V += torch.tensor(V_token[next_item, :, :]).to(device)
                active[next_item] = 0
                torch.cuda.empty_cache()
                break
            if end == len(sorted_list):
                break
            i += 1
    return alloc.detach().cpu().numpy()

def main(config_path="allocation_config.yaml"):
    config = load_config(config_path)
    np.random.seed(0)
    torch.manual_seed(0)
    # Prefer CUDA if requested and available; otherwise fall back to CPU.
    requested_device = config.get('device', 'cpu')
    device = 'cuda' if ('cuda' in requested_device and torch.cuda.is_available()) else 'cpu'
    if device != requested_device:
        print(f"[allocation] Requested device '{requested_device}' not available; using '{device}' instead.")
    tokenizer = AutoTokenizer.from_pretrained(config['model_name'])
    # Make sure data/shakespeare/{train,val}.bin exist (for shakespeare) before memmap
    ensure_dataset_prepared(config)
    x_train, token_lengths = prepare_data(config, tokenizer)
    dataset = Data(x_train, token_lengths, config['block_size'])
    train_dataloader = DataLoader(dataset, batch_size=config['batch_size'])
    model = AutoModel.from_pretrained(config['model_name'])
    model.to(device)
    time_log = {}
    start_time = time.time()
    V_token = compute_token_covariances(model, train_dataloader, device)
    time_log['forwardPass'] = time.time() - start_time
    start_time = time.time()
    alloc = greedy_allocation(
        V_token, config['n'], config['d'], config['dataset_size'],
        config['chunk_size'], config['topk'], device
    )
    time_log['allocation'] = time.time() - start_time
    output_path = config['output_allocation'].format(
        dataset_size=config['dataset_size'], n=config['n']
    )
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump(alloc, f)
    print("Allocation saved to", output_path)
    print("Timing:", time_log)

if __name__ == "__main__":
    main()