"""
Dataset Preparation Protocol

Orchestrates the retrieval, tokenization, and serialization of the corpus.
Constructs fixed-capacity shards from the document text to facilitate 
efficient sequential batching during distributed pre-training.

Tokenization relies on Byte-Pair Encoding (BPE), a subword compression algorithm 
introduced by Sennrich et al. (2015), providing an optimal balance between 
character-level granularity and word-level semantic density.
"""

import os
import multiprocessing as mp
import numpy as np
import tiktoken
from datasets import load_dataset 
from tqdm import tqdm

# ------------------------------------------
local_dir = "edu_fineweb10B"
remote_name = "sample-10BT"
shard_size = int(1e8) # Shard capacity limit

# Initialize caching directory
DATA_CACHE_DIR = os.path.join(os.path.dirname(__file__), local_dir)
os.makedirs(DATA_CACHE_DIR, exist_ok=True)

# Retrieve the corpus distribution
fw = load_dataset("HuggingFaceFW/fineweb-edu", name=remote_name, split="train")

# Instantiate the BPE tokenizer configuration
enc = tiktoken.get_encoding("gpt2")
eot = enc._special_tokens['<|endoftext|>'] 

def tokenize(doc):
    """
    Applies BPE tokenization to the input document.
    Returns a NumPy array constrained to uint16 memory format.
    """
    tokens = [eot] # Document boundary delimitation
    tokens.extend(enc.encode_ordinary(doc["text"]))
    tokens_np = np.array(tokens)
    assert (0 <= tokens_np).all() and (tokens_np < 2**16).all(), "Vocabulary index exceeds uint16 representation capacity."
    tokens_np_uint16 = tokens_np.astype(np.uint16)
    return tokens_np_uint16

def write_datafile(filename, tokens_np):
    """
    Serializes the token array payload to disk.
    """
    np.save(filename, tokens_np)

# Execute parallelized tokenization protocol
nprocs = max(1, os.cpu_count()//2)
with mp.Pool(nprocs) as pool:
    shard_index = 0
    all_tokens_np = np.empty((shard_size,), dtype=np.uint16)
    token_count = 0
    progress_bar = None
    for tokens in pool.imap(tokenize, fw, chunksize=16):
        # Evaluate capacity threshold for current shard partition
        if token_count + len(tokens) < shard_size:
            all_tokens_np[token_count:token_count+len(tokens)] = tokens
            token_count += len(tokens)
            if progress_bar is None:
                progress_bar = tqdm(total=shard_size, unit="tokens", desc=f"Shard {shard_index}")
            progress_bar.update(len(tokens))
        else:
            # Finalize serialization for current shard and reset buffer
            split = "val" if shard_index == 0 else "train"
            filename = os.path.join(DATA_CACHE_DIR, f"edufineweb_{split}_{shard_index:06d}")
            remainder = shard_size - token_count
            progress_bar.update(remainder)
            all_tokens_np[token_count:token_count+remainder] = tokens[:remainder]
            write_datafile(filename, all_tokens_np)
            shard_index += 1
            progress_bar = None
            
            # Reallocate residual sequence to the subsequent shard
            all_tokens_np[0:len(tokens)-remainder] = tokens[remainder:]
            token_count = len(tokens)-remainder

    # Serialize residual elements if termination occurs mid-shard
    if token_count != 0:
        split = "val" if shard_index == 0 else "train"
        filename = os.path.join(DATA_CACHE_DIR, f"edufineweb_{split}_{shard_index:06d}")
        write_datafile(filename, all_tokens_np[:token_count])
