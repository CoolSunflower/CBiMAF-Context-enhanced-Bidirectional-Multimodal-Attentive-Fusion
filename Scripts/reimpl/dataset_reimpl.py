"""
Reimplemented dataset module with CLIP preprocessing.
Key differences from OG dataset.py:
  - Uses CLIP's own preprocess transform instead of ImageNet normalization
  - MIMOSA class is top-level for reusability
  - No unnecessary CLIP model loading in dataset module
  - Test loader uses args batch_size (OG hardcoded to 4)
"""

import pandas as pd
import os
import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from transformers import AutoTokenizer
import clip
import time

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

CLASS_MAP = {
    "non-aggressive": 0, "gendered aggression": 1,
    "political aggression": 2, "religious aggression": 3, "others": 4
}


class MIMOSA(Dataset):
    """Top-level dataset class for reusability."""
    def __init__(self, dataframe, tokenizer, data_dir, max_seq_length, transform=None):
        self.data = dataframe.reset_index(drop=True)
        self.max_seq_length = max_seq_length
        self.data_dir = data_dir
        self.tokenizer = tokenizer
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name = os.path.join(self.data_dir, self.data.loc[idx, 'image_name'])
        image = Image.open(img_name).convert('RGB')
        caption = str(self.data.loc[idx, 'Captions'])
        label = int(self.data.loc[idx, 'Label'])

        if self.transform:
            image = self.transform(image)

        inputs = self.tokenizer(
            caption, return_tensors='pt',
            padding='max_length', truncation=True,
            max_length=self.max_seq_length)

        return {
            'image': image,
            'input_ids': inputs['input_ids'].squeeze(),
            'attention_mask': inputs['attention_mask'].squeeze(),
            'label': label
        }


def load_dataset(files_path, memes_path, max_len, batch_size):
    """Load dataset using CLIP preprocessing (paper-faithful)."""
    start_time = time.time()
    print("Fetching MIMOSA Dataset (reimpl with CLIP preprocessing)...")
    print("-----------------------------")
    print("Maximum Text Length:", max_len)
    print("Batch Size:", batch_size)

    train_data = pd.read_csv(os.path.join(files_path, "training_set.csv"))
    valid_data = pd.read_csv(os.path.join(files_path, "validation_set.csv"))
    test_data = pd.read_csv(os.path.join(files_path, "testing_set.csv"))

    for df in [train_data, valid_data, test_data]:
        df['Label'] = df['Label'].replace(CLASS_MAP)

    # Use CLIP's own preprocessing instead of ImageNet normalization
    _, clip_preprocess = clip.load("ViT-B/32", device="cpu")
    tokenizer = AutoTokenizer.from_pretrained("sagorsarker/bangla-bert-base")

    train_dataset = MIMOSA(train_data, tokenizer, memes_path, max_len, transform=clip_preprocess)
    val_dataset = MIMOSA(valid_data, tokenizer, memes_path, max_len, transform=clip_preprocess)
    test_dataset = MIMOSA(test_data, tokenizer, memes_path, max_len, transform=clip_preprocess)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print(f"Fetched. Time: {time.time()-start_time:.2f}s")
    print("--------------------------------")
    return train_loader, val_loader, test_loader
