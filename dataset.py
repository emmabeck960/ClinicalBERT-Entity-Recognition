"""
NER Dataset for Clinical Text (i2b2 2010 BIO format).

Handles tokenization alignment: maps word-level BIO tags to
subword tokens produced by BERT-family tokenizers.
"""

from typing import List, Dict, Optional
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerFast

from model import LABEL2ID


class ClinicalNERDataset(Dataset):
    """
    Token classification dataset from annotated clinical notes.

    Expects data in the format:
        [{"tokens": ["Patient", "has", "diabetes"], "labels": ["O", "O", "B-PROBLEM"]}, ...]

    Handles subword tokenization alignment with the -100 ignore label
    convention used by HuggingFace trainers.
    """

    def __init__(
        self,
        data: List[Dict],
        tokenizer: PreTrainedTokenizerFast,
        max_length: int = 512,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.encodings = self._tokenize_and_align(data)

    def _tokenize_and_align(self, data: List[Dict]) -> List[Dict]:
        encoded = []
        for item in data:
            tokens = item["tokens"]
            word_labels = [LABEL2ID.get(l, 0) for l in item["labels"]]

            tokenized = self.tokenizer(
                tokens,
                is_split_into_words=True,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

            word_ids = tokenized.word_ids(batch_index=0)
            aligned_labels = []
            prev_word_id = None
            for wid in word_ids:
                if wid is None:
                    aligned_labels.append(-100)  # CLS/SEP/PAD
                elif wid != prev_word_id:
                    aligned_labels.append(word_labels[wid])  # first subword
                else:
                    aligned_labels.append(-100)  # continuation subword
                prev_word_id = wid

            encoded.append({
                "input_ids": tokenized["input_ids"].squeeze(0),
                "attention_mask": tokenized["attention_mask"].squeeze(0),
                "labels": torch.tensor(aligned_labels, dtype=torch.long),
            })
        return encoded

    def __len__(self) -> int:
        return len(self.encodings)

    def __getitem__(self, idx: int) -> Dict:
        return self.encodings[idx]


def load_json_dataset(path: str) -> List[Dict]:
    with open(path) as f:
        return json.load(f)


def train_val_split(data: List[Dict], val_frac: float = 0.15):
    n = len(data)
    n_val = int(n * val_frac)
    return data[n_val:], data[:n_val]
