"""
HellaSwag Zero-Shot Evaluation Protocol

Facilitates the empirical evaluation of the autoregressive language model on the 
HellaSwag commonsense reasoning benchmark, introduced by Zellers et al. (2019). 
Computes the perplexity of multiple-choice 
completions given a context sequence and selects the sequence with the maximum 
likelihood (minimum autoregressive loss).

The validation split comprises 10,042 discrete reasoning scenarios designed to 
test the model's predictive robustness against adversarial filtering.
"""

import os
import json
import requests
import tiktoken
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.nn import functional as F
from transformers import GPT2LMHeadModel

# -----------------------------------------------------------------------------
DATA_CACHE_DIR = os.path.join(os.path.dirname(__file__), "hellaswag")

def download_file(url: str, fname: str, chunk_size=1024):
    """
    Executes a chunked HTTP GET request to download external validation data.
    """
    resp = requests.get(url, stream=True)
    total = int(resp.headers.get("content-length", 0))
    with open(fname, "wb") as file, tqdm(
        desc=fname,
        total=total,
        unit="iB",
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for data in resp.iter_content(chunk_size=chunk_size):
            size = file.write(data)
            bar.update(size)

hellaswags = {
    "train": "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_train.jsonl",
    "val": "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_val.jsonl",
    "test": "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_test.jsonl",
}

enc = tiktoken.get_encoding("gpt2")

def download(split):
    """
    Resolves the dataset directory and downloads the corresponding split if absent.
    """
    os.makedirs(DATA_CACHE_DIR, exist_ok=True)
    data_url = hellaswags[split]
    data_filename = os.path.join(DATA_CACHE_DIR, f"hellaswag_{split}.jsonl")
    if not os.path.exists(data_filename):
        print(f"Downloading {data_url} to {data_filename}...")
        download_file(data_url, data_filename)

def render_example(example):
    """
    Transforms a raw JSON dictionary example into evaluation tensors:
    - tokens: Concatenated sequence of context and candidate completions (4xN).
    - mask: Binary masking tensor isolating the completion segment for loss computation.
    - label: Ground-truth index of the correct completion.
    """
    ctx = example["ctx"]
    label = example["label"]
    endings = example["endings"]

    data = {
        "label": label,
        "ctx_tokens": None,
        "ending_tokens": [],
    }

    # Tokenize the context and candidate completions
    ctx_tokens = enc.encode(ctx)
    data["ctx_tokens"] = ctx_tokens
    tok_rows = []
    mask_rows = []
    for end in endings:
        end_tokens = enc.encode(" " + end) 
        tok_rows.append(ctx_tokens + end_tokens)
        mask_rows.append([0]*len(ctx_tokens) + [1]*len(end_tokens))
        data["ending_tokens"].append(end_tokens)

    # Implement dynamic padding to accommodate variable sequence lengths during batch collation
    max_len = max(len(row) for row in tok_rows)
    tokens = torch.zeros((4, max_len), dtype=torch.long)
    mask = torch.zeros((4, max_len), dtype=torch.long)
    for i, (tok_row, mask_row) in enumerate(zip(tok_rows, mask_rows)):
        tokens[i, :len(tok_row)] = torch.tensor(tok_row)
        mask[i, :len(mask_row)] = torch.tensor(mask_row)

    return data, tokens, mask, label

def iterate_examples(split):
    """
    Generator function to yield parsed JSON objects from the benchmark corpus.
    """
    download(split)
    with open(os.path.join(DATA_CACHE_DIR, f"hellaswag_{split}.jsonl"), "r") as f:
        for line in f:
            example = json.loads(line)
            yield example

@torch.no_grad()
def evaluate(model_type, device):
    """
    Executes the empirical evaluation over the designated validation split.
    """
    torch.set_float32_matmul_precision('high') 
    model = GPT2LMHeadModel.from_pretrained(model_type)
    model.to(device)

    num_correct_norm = 0
    num_correct = 0
    num_total = 0
    for example in iterate_examples("val"):
        data, tokens, mask, label = render_example(example)
        tokens = tokens.to(device)
        mask = mask.to(device)

        # Compute forward pass logits
        logits = model(tokens).logits
        
        # Evaluate autoregressive loss cross-entropy sequentially
        shift_logits = (logits[..., :-1, :]).contiguous()
        shift_tokens = (tokens[..., 1:]).contiguous()
        flat_shift_logits = shift_logits.view(-1, shift_logits.size(-1))
        flat_shift_tokens = shift_tokens.view(-1)
        shift_losses = F.cross_entropy(flat_shift_logits, flat_shift_tokens, reduction='none')
        shift_losses = shift_losses.view(tokens.size(0), -1)
        
        # Aggregate the normalized loss precisely over the completion token span
        shift_mask = (mask[..., 1:]).contiguous() 
        masked_shift_losses = shift_losses * shift_mask
        sum_loss = masked_shift_losses.sum(dim=1)
        avg_loss = sum_loss / shift_mask.sum(dim=1)
        
        # Determine the candidate with the lowest negative log-likelihood
        pred = sum_loss.argmin().item()
        pred_norm = avg_loss.argmin().item()

        # Aggregate statistical outcomes
        num_total += 1
        num_correct += int(pred == label)
        num_correct_norm += int(pred_norm == label)
        print(f"Evaluated: {num_total} | Normalized Accuracy: {num_correct_norm}/{num_total} = {num_correct_norm/num_total:.4f}")

        # Diagnostic output for initial evaluation samples
        if num_total < 10:
            print("---")
            print(f"Context Sequences:\n {example['ctx']}")
            print(f"Candidate Endings:")
            for i, end in enumerate(example["endings"]):
                print(f"Index {i} (Computed Loss: {avg_loss[i].item():.4f}) {end}")
            print(f"Predicted Class: {pred_norm}, Target Ground-Truth: {label}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model_type", type=str, default="gpt2", help="Specifies the architectural variant to evaluate.")
    parser.add_argument("-d", "--device", type=str, default="cuda", help="Target hardware accelerator (e.g., cuda, cpu).")
    args = parser.parse_args()
    evaluate(args.model_type, args.device)
