import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
import ast


class Config:
    # Colab Paths matching your structure
    # ROOT_DIR = "/Users/alexis/Desktop/Desktop/OMSCS/Fall2025/CS7643/final_project"
    ROOT_DIR = os.getcwd()
    PICKLE_PATH = os.path.join(ROOT_DIR, "processed_artemis/artemis_image_caption_dataset.pkl")
    MINI_PICKLE_PATH = os.path.join(ROOT_DIR, "processed_artemis/artemis_image_caption_dataset_mini.pkl")
    VOCAB_PATH = os.path.join(ROOT_DIR, "processed_artemis/vocabulary.pkl")

    # Model Hyperparameters
    EMBED_DIM = 512
    HIDDEN_DIM = 512
    NUM_HEADS = 8
    NUM_LAYERS = 4
    DROPOUT = 0.1

    # Training Settings
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-4
    NUM_EPOCHS = 15
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    VOCAB_SIZE = len(pd.read_pickle(VOCAB_PATH))
    PAD_IDX = 0
    SOS_IDX = 1
    EOS_IDX = 2


class ArtemisDataset(Dataset):
    def __init__(self, pickle_path, transform=None, split='train'):
        print(f"Loading dataset from {pickle_path}...")
        self.df = pd.read_pickle(pickle_path)

        if 'split' in self.df.columns:
            self.df = self.df[self.df['split'] == split].reset_index(drop=True)

        self.transform = transform

        if len(self.df) > 0 and isinstance(self.df.iloc[0]['tokens_encoded'], str):
            print("Parsing token strings to lists...")
            tqdm.pandas(desc="Parsing tokens")
            self.df['tokens_encoded'] = self.df['tokens_encoded'].apply(ast.literal_eval)

        print("Calculating vocabulary size from dataset...")
        max_token = self.df['tokens_encoded'].explode().max()

        if pd.isna(max_token):
            self.vocab_size = 30000
        else:
            self.vocab_size = int(max_token) + 1

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = row['img_path']
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            image = Image.new('RGB', (224, 224), (0, 0, 0))

        if self.transform:
            image = self.transform(image)

        caption_seq = row['tokens_encoded']
        caption_tensor = torch.tensor(caption_seq, dtype=torch.long)

        return image, caption_tensor
