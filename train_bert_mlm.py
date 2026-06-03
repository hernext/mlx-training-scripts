#!/usr/bin/env python3
"""BERT masked LM pretraining on custom text corpus.
This takes a while. Run on GPU.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForMaskedLM, AdamW
import os
import random

# TODO: make these configurable
TRAIN_FILE = "/home/maulana/data/corpus/train.txt"
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 10
LR = 5e-5
MLM_PROB = 0.15


class TextDataset(Dataset):
    def __init__(self, filepath, tokenizer, max_len):
        with open(filepath, "r") as f:
            self.lines = [l.strip() for l in f.readlines() if l.strip()]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, idx):
        text = self.lines[idx]
        encoding = self.tokenizer(
            text, max_length=self.max_len, padding="max_length",
            truncation=True, return_tensors="pt"
        )
        input_ids = encoding["input_ids"].squeeze()
        attention_mask = encoding["attention_mask"].squeeze()

        # create masked labels
        labels = input_ids.clone()
        masked_indices = torch.bernoulli(torch.full(input_ids.shape, MLM_PROB)).bool()
        masked_indices &= attention_mask.bool()  # don't mask padding
        masked_indices &= input_ids != 101  # don't mask [CLS]
        masked_indices &= input_ids != 102  # don't mask [SEP]

        labels[~masked_indices] = -100  # only compute loss on masked tokens
        input_ids[masked_indices] = 103  # [MASK] token

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BertForMaskedLM.from_pretrained("bert-base-uncased").to(device)

    dataset = TextDataset(TRAIN_FILE, tokenizer, MAX_LEN)
    print(f"Loaded {len(dataset)} examples from {TRAIN_FILE}")

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

    optimizer = AdamW(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for step, batch in enumerate(loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            total_loss += loss.item()

            if step % 200 == 0:
                print(f"  epoch {epoch+1} step {step}/{len(loader)} loss={loss.item():.4f}")

        avg = total_loss / len(loader)
        print(f"Epoch {epoch+1}/{EPOCHS} avg_loss={avg:.4f}")

    # save
    model.save_pretrained("./bert-mlm-finetuned")
    tokenizer.save_pretrained("./bert-mlm-finetuned")
    print("Saved to ./bert-mlm-finetuned")


if __name__ == "__main__":
    main()
