import os
import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import Dataset
# Dataset class
class LM_Dataset(Dataset):
    def __init__(self, all_ids, block_size=1024):
        """
        Create fixed-length autoregressive chunks from a long token sequence.
        Each sample has:
          input_ids: [block_size]
          labels:    [block_size]
        """
        self.block_size = block_size
        self.input_ids = []

        # Split into chunks of length block_size + 1 (for next-token prediction)
        for i in range(0, len(all_ids) - block_size, block_size):
            chunk = all_ids[i : i + block_size + 1]
            if len(chunk) == block_size + 1:
                self.input_ids.append(torch.tensor(chunk, dtype=torch.long))

        print(f"Created {len(self.input_ids)} chunks of length {block_size + 1}")

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        chunk = self.input_ids[idx]
        return {
            "input_ids": chunk[:-1],
            "labels": chunk[1:],
        }

# Data loading + caching function
def load_wikitext103_dataset(
    tokenizer_name="gpt2",
    block_size=512,
    data_dir="data",
):
    """
    Loads, tokenizes, chunks, and caches Wikitext-103 for autoregressive LM training.

    Returns:
      tokenizer, train_dataset, valid_dataset
    """
    os.makedirs(data_dir, exist_ok=True)
    cache_train = os.path.join(data_dir, f"wikitext103_train_{block_size}.pt")
    cache_valid = os.path.join(data_dir, f"wikitext103_valid_{block_size}.pt")
    cache_test  = os.path.join(data_dir, f"wikitext103_test_{block_size}.pt")

    # --- Try to load from cache first ---
    if os.path.exists(cache_train) and os.path.exists(cache_valid) and os.path.exists(cache_test):
        print(f"Loading cached tokenized data from {data_dir}")
        if hasattr(torch.serialization, "add_safe_globals"):   # torch>=2.4 strict unpickling; no-op on 2.1.2
            torch.serialization.add_safe_globals([LM_Dataset])
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        train_dataset = torch.load(cache_train)
        valid_dataset = torch.load(cache_valid)
        test_dataset  = torch.load(cache_test)
        return tokenizer, train_dataset, valid_dataset, test_dataset

    # --- Otherwise, process from raw Wikitext-103 ---
    print("Downloading and processing Wikitext-103...")
    dataset = load_dataset("wikitext", "wikitext-103-v1")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Tokenize each text sample
    def tokenize_function(examples):
        return tokenizer(examples["text"], return_attention_mask=False, truncation=True)

    tokenized = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    train_ids = [tok for seq in tokenized["train"]["input_ids"] for tok in seq]
    valid_ids = [tok for seq in tokenized["validation"]["input_ids"] for tok in seq]
    test_ids = [tok for seq in tokenized["test"]["input_ids"] for tok in seq]
    # Create autoregressive datasets
    train_dataset = LM_Dataset(train_ids, block_size)
    valid_dataset = LM_Dataset(valid_ids, block_size)
    test_dataset = LM_Dataset(test_ids, block_size)
    # Save to cache
    torch.save(train_dataset, cache_train)
    torch.save(valid_dataset, cache_valid)
    torch.save(test_dataset, cache_test)
    print(f"Saved processed data to {data_dir}/")
    return tokenizer, train_dataset, valid_dataset, test_dataset


def collate_batch(batch):
    input_ids = torch.stack([item["input_ids"] for item in batch])
    labels = torch.stack([item["labels"] for item in batch])
    return {"input_ids": input_ids, "labels": labels}