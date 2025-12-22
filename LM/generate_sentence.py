import os
import yaml
import torch
import tiktoken
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.nn import functional as F
from contextlib import nullcontext

def load_config(config_path="generate_config.yaml"):
    """Load YAML config file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def ensure_dir_exists(path):
    """Create directory if it does not exist."""
    os.makedirs(path, exist_ok=True)

def get_ckpt_path(sampled_from, n, out_dir, out_dir2):
    """Return the correct checkpoint path for a given sampling method."""
    if sampled_from == "Token-OD":
        return os.path.join(out_dir, f'ckpt-OD-token{n}.pt')
    elif sampled_from == "Sentence-OD":
        return os.path.join(out_dir2, f'ckpt-OD-{n}.pt')
    elif sampled_from == "kde":
        return os.path.join(out_dir, f'ckpt-kde{n}.pt')
    elif sampled_from == "token-od-5000":
        return os.path.join(out_dir, f'ckpt-OD-token-5000-{n}.pt')
    elif sampled_from == "askLLM":
        return os.path.join(out_dir, f'ckpt-askLLM-{n}.pt')
    elif sampled_from == "full":
        return os.path.join(out_dir, 'ckpt-full.pt')
    else:
        return os.path.join(out_dir, f'ckpt-unif-{n}.pt')

def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None):
    """
    Generate text from a model given a prompt.
    """
    block_size = 1024
    for _ in range(max_new_tokens):
        idx_cond = idx if idx.size(1) <= block_size else idx[:, -block_size:]
        logits = model(idx_cond).logits
        logits = logits[:, -1, :] / temperature
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx

def main(config_path="generate_config.yaml"):
    config = load_config(config_path)
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    torch.cuda.manual_seed(config['seed'])
    # Prefer CUDA if requested and available; otherwise fall back to CPU.
    requested_device = config.get('device', 'cpu')
    device = 'cuda' if ('cuda' in requested_device and torch.cuda.is_available()) else 'cpu'
    if device != requested_device:
        print(f"[generate] Requested device '{requested_device}' not available; using '{device}' instead.")
    device_type = 'cuda' if 'cuda' in device else 'cpu'
    dtype = config.get('dtype', 'float16')
    ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
    ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

    ensure_dir_exists(config['out_dir'])
    ensure_dir_exists(config['out_dir2'])
    text_dir = config['out_dir'].replace("out-", "text-")
    ensure_dir_exists(text_dir)

    enc = tiktoken.get_encoding("gpt2")
    encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
    decode = lambda l: enc.decode(l)

    for n in config['n_list']:
        out_file = os.path.join(text_dir, f"samples_generated_{n}_100.txt")
        with open(out_file, "w") as file:
            for text_no, text in tqdm(enumerate(config['start_text']), total=len(config['start_text'])):
                for sampled_from in config['sampled_from']:
                    torch.manual_seed(config['seed'])
                    torch.cuda.manual_seed(config['seed'])
                    ckpt_path = get_ckpt_path(sampled_from, n, config['out_dir'], config['out_dir2'])
                    if not os.path.exists(ckpt_path):
                        print(f"Checkpoint {ckpt_path} not found. Skipping.")
                        continue
                    model = AutoModelForCausalLM.from_pretrained('gpt2')
                    ckpt = torch.load(ckpt_path, map_location=device)
                    model.load_state_dict(ckpt['model'])
                    model.eval()
                    model.to(device)
                    start_ids = encode(text)
                    x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]
                    with torch.no_grad():
                        with ctx:
                            for k in range(config['num_samples']):
                                y = generate(
                                    model, x, config['max_new_tokens'],
                                    temperature=config['temperature'],
                                    top_k=config['top_k']
                                )
                                file.write(f"\n\nSample-{text_no+1}, {sampled_from}\n\n")
                                file.write(decode(y[0].tolist()))
        print(f"Samples for n={n} written to {out_file}")

if __name__ == "__main__":
    main()