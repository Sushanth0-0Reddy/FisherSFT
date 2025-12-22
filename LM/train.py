import os
import pickle
import yaml
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.nn import functional as F
from tqdm import tqdm
import time

def load_config(config_path="train_config.yaml"):
    """Load YAML config file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def try_load_allocation(alloc_path):
    """Try to load allocation file, else prompt user to run allocation.py."""
    try:
        with open(alloc_path, 'rb') as f:
            alloc = pickle.load(f)
        return alloc
    except FileNotFoundError:
        print(f"Allocation file '{alloc_path}' not found.")
        print("Please run allocation.py first to generate the allocation file.")
        exit(1)

def prepare_data(config, tokenizer):
    """Prepare training and validation data and attention masks."""
    data_dir = os.path.join('data', config['dataset'])
    # Training data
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
    y_train = torch.stack([
        torch.from_numpy(
            np.concatenate([
                data[i+1:i+1+token_lengths[num]],
                tokenizer.eos_token_id * np.ones(config['block_size'] - token_lengths[num])
            ]).astype(np.int64)
        ) for num, i in enumerate(ix)
    ])
    # Validation data
    data_val = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')
    token_lengths_val = np.random.randint(1, config['block_size'], size=(config['val_size']))
    ix_val = torch.randint(len(data_val) - config['block_size'], (config['val_size'],))
    x_val = torch.stack([
        torch.from_numpy(
            np.concatenate([
                data_val[i:i+token_lengths_val[num]],
                tokenizer.eos_token_id * np.ones(config['block_size'] - token_lengths_val[num])
            ]).astype(np.int64)
        ) for num, i in enumerate(ix_val)
    ])
    y_val = torch.stack([
        torch.from_numpy(
            np.concatenate([
                data_val[i+1:i+1+token_lengths_val[num]],
                tokenizer.eos_token_id * np.ones(config['block_size'] - token_lengths_val[num])
            ]).astype(np.int64)
        ) for num, i in enumerate(ix_val)
    ])
    # Attention masks
    attention_mask = np.zeros((config['dataset_size'], config['block_size']))
    for i in range(len(token_lengths)):
        attention_mask[i][:token_lengths[i]] = 1
    attention_mask_val = np.zeros((config['val_size'], config['block_size']))
    for i in range(len(token_lengths_val)):
        attention_mask_val[i][:token_lengths_val[i]] = 1
    return x_train, y_train, attention_mask, x_val, y_val, attention_mask_val

class CreateDataset(Dataset):
    """Pairwise dataset for train reward model."""
    def __init__(self, x, y, attention_mask):
        self.data = []
        for i in range(len(x)):
            self.data.append({
                "input_ids": x[i],
                "attention_mask": torch.tensor(attention_mask[i]),
                "outputs_ids": y[i]
            })
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx]["input_ids"], self.data[idx]["attention_mask"], self.data[idx]["outputs_ids"]

def eval_loss(val_size, model, x_val, y_val, attention_mask_val, tokenizer, device, batch_size):
    """Evaluate validation loss."""
    ix = torch.randint(len(x_val), (val_size,))
    dataset_val = CreateDataset(x_val[ix], y_val[ix], attention_mask_val[ix])
    val_dataloader = DataLoader(dataset_val, batch_size=batch_size)
    loss = 0
    for step, batch in enumerate(val_dataloader):
        model.eval()
        input_ids_batch, attention_mask_batch, output_ids_batch = batch
        input_ids_batch, attention_mask_batch, output_ids_batch = input_ids_batch.to(device), attention_mask_batch.to(device), output_ids_batch.to(device)
        logits = model(input_ids=input_ids_batch, attention_mask=attention_mask_batch).logits
        loss += F.cross_entropy(logits.view(-1, logits.size(-1)), output_ids_batch.view(-1), ignore_index=tokenizer.eos_token_id).item()
    return loss / val_size

def train_loop(x_train, y_train, attention_mask, alloc, config, tokenizer, x_val, y_val, attention_mask_val, device, out_dir, run_type="OD"):
    """Train model for a given allocation or uniform sampling."""
    model = AutoModelForCausalLM.from_pretrained(config['model_name'])
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    tokenizer.pad_token = tokenizer.eos_token
    runs = config['runs'] if run_type != "full" else [len(x_train)]
    time_log = {'training_time': []}
    for n in runs:
        start_time = time.time()
        best_val_loss = 1e9
        if run_type == "OD":
            x_train_sel = x_train[alloc[0:n]]
            y_train_sel = y_train[alloc[0:n]]
        elif run_type == "unif":
            L = len(x_train)
            sub_list_unif = [np.random.choice(L, size=1)[0] for _ in range(n)]
            x_train_sel = x_train[sub_list_unif]
            y_train_sel = y_train[sub_list_unif]
        else:  # full
            x_train_sel = x_train
            y_train_sel = y_train
        dataset = CreateDataset(x_train_sel, y_train_sel, attention_mask)
        train_dataloader = DataLoader(dataset, batch_size=config['batch_size'])
        for epoch in range(config['n_epochs']):
            for step, batch in enumerate(tqdm(train_dataloader)):
                model.train()
                optimizer.zero_grad()
                input_ids_batch, attention_mask_batch, output_ids_batch = batch
                input_ids_batch, attention_mask_batch, output_ids_batch = input_ids_batch.to(device), attention_mask_batch.to(device), output_ids_batch.to(device)
                logits = model(input_ids=input_ids_batch, attention_mask=attention_mask_batch).logits
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), output_ids_batch.view(-1), ignore_index=tokenizer.eos_token_id)
                loss.backward()
                optimizer.step()
                if step > 0 and step % config['eval_interval'] == 0:
                    val_loss = eval_loss(config['eval_size'], model, x_val, y_val, attention_mask_val, tokenizer, device, config['batch_size'])
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        checkpoint = {
                            'model': model.state_dict(),
                            'best_val_loss': best_val_loss,
                        }
                        ckpt_name = f"ckpt-{run_type}-{n}.pt" if run_type != "full" else "ckpt-full.pt"
                        torch.save(checkpoint, os.path.join(out_dir, ckpt_name))
        end_time = time.time()
        time_log['training_time'].append(end_time - start_time)
    return time_log

def main(config_path="train_config.yaml"):
    config = load_config(config_path)

    # Match the random sampling used in allocation.py so that alloc indices
    # refer to the exact same sentence windows.
    np.random.seed(0)
    torch.manual_seed(0)

    # Prefer CUDA if requested and available; otherwise fall back to CPU.
    requested_device = config.get('device', 'cpu')
    device = 'cuda' if ('cuda' in requested_device and torch.cuda.is_available()) else 'cpu'
    if device != requested_device:
        print(f"[train] Requested device '{requested_device}' not available; using '{device}' instead.")
    tokenizer = AutoTokenizer.from_pretrained(config['model_name'])
    alloc = try_load_allocation(config['allocation_file'])
    x_train, y_train, attention_mask, x_val, y_val, attention_mask_val = prepare_data(config, tokenizer)
    os.makedirs(config['out_dir'], exist_ok=True)
    # OD allocation training
    print("Training with OD allocation...")
    train_loop(x_train, y_train, attention_mask, alloc, config, tokenizer, x_val, y_val, attention_mask_val, device, config['out_dir'], run_type="OD")
    # Uniform allocation training
    print("Training with uniform allocation...")
    train_loop(x_train, y_train, attention_mask, alloc, config, tokenizer, x_val, y_val, attention_mask_val, device, config['out_dir'], run_type="unif")
    # Full data training
    print("Training with full data...")
    train_loop(x_train, y_train, attention_mask, alloc, config, tokenizer, x_val, y_val, attention_mask_val, device, config['out_dir'], run_type="full")

if __name__ == "__main__":
    main()
                