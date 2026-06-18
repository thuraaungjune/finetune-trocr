import io
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from PIL import Image
import torch
from torch.utils.data import DataLoader

def load_data_paths(path):
    """
    Load data paths from a CSV file.

    Args:
        path (str): The path to the CSV file.

    Returns:
        pandas.DataFrame: The loaded data paths.
    """
    # Support CSV or parquet (single file or directory containing parquet files)
    if os.path.isdir(path):
        parts = []
        for root, _, files in os.walk(path):
            for f in files:
                if f.endswith(".parquet"):
                    parts.append(pd.read_parquet(os.path.join(root, f)))
        if not parts:
            raise FileNotFoundError(f"No parquet files found in directory: {path}")
        df = pd.concat(parts, ignore_index=True)
        return df

    # If the file exists, try reading as parquet first (some datasets omit extension), then CSV
    if os.path.isfile(path):
        try:
            return pd.read_parquet(path)
        except Exception:
            try:
                return pd.read_csv(path)
            except Exception as e:
                raise RuntimeError(f"Failed to read file as parquet or CSV: {path}: {e}")

    return pd.read_csv(path)

def split_data(df, random_seed=42, test_size=0.2, val_size=0.2):
    """
    Split the data into train, test, and validation sets.

    Args:
        df (pandas.DataFrame): The input data.
        random_seed (int, optional): Random seed for reproducibility. Defaults to 42.
        test_size (float, optional): The proportion of the data to include in the test set. Defaults to 0.2.
        val_size (float, optional): The proportion of the data to include in the validation set. Defaults to 0.2.

    Returns:
        tuple: A tuple containing train, test, and validation sets.
    """
    train, test = train_test_split(df, test_size=test_size, random_state=random_seed)
    train, val = train_test_split(train, test_size=val_size, random_state=random_seed)
    return train, test, val

class HandWrittenDataset(Dataset):
    def __init__(self, root_dir, df, processor, max_target_length=128):
        """
        Custom dataset for handling handwritten data.

        Args:
            root_dir (str): The root directory of the dataset.
            df (pandas.DataFrame): The input data.
            processor: The image processor.
            max_target_length (int, optional): The maximum length of the target text. Defaults to 128.
        """
        self.root_dir = root_dir
        self.df = df.reset_index(drop=True)
        self.processor = processor
        self.max_target_length = max_target_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        """
        Get an item from the dataset.

        Args:
            idx (int): The index of the item.

        Returns:
            dict: A dictionary containing the image pixel values and labels.
        """
        # Support different column names/formats: 'img_path' (filepath), or 'Image' (bytes/dict)
        if 'img_path' in self.df.columns:
            image_source = self.df['img_path'][idx]
        elif 'Image' in self.df.columns:
            image_source = self.df['Image'][idx]
        else:
            raise KeyError("DataFrame must contain 'img_path' or 'Image' column")

        # text may be under different column names
        if 'text' in self.df.columns:
            text = self.df['text'][idx]
        elif 'Text' in self.df.columns:
            text = self.df['Text'][idx]
        else:
            text = ''

        # prepare image (handle file paths and bytes payloads)
        if isinstance(image_source, str):
            image_path = image_source if os.path.isabs(image_source) else os.path.join(self.root_dir, image_source)
            image = Image.open(image_path).convert("RGB")
        elif isinstance(image_source, dict) and 'bytes' in image_source:
            image = Image.open(io.BytesIO(image_source['bytes'])).convert("RGB")
        elif isinstance(image_source, (bytes, bytearray)):
            image = Image.open(io.BytesIO(image_source)).convert("RGB")
        else:
            # fallback: try opening directly (e.g., Path-like)
            image = Image.open(image_source).convert("RGB")

        pixel_values = self.processor(image, return_tensors="pt").pixel_values.squeeze()

        # add labels (input_ids) by encoding the text
        tokenized = self.processor.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_target_length,
            return_tensors="pt",
        ).input_ids.squeeze(0)

        # ensure PAD tokens are ignored by the loss function
        tokenized[tokenized == self.processor.tokenizer.pad_token_id] = -100

        return {"pixel_values": pixel_values, "labels": tokenized}

def batch_data_loader(train_dataset, eval_dataset, batch_size=24):
    """
    Create batch data loaders for training and evaluation.

    Args:
        train_dataset (HandWrittenDataset): The training dataset.
        eval_dataset (HandWrittenDataset): The evaluation dataset.
        batch_size (int, optional): The batch size. Defaults to 24.

    Returns:
        tuple: A tuple containing the training and evaluation data loaders.
    """
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    eval_dataloader = DataLoader(eval_dataset, batch_size=batch_size)
    return train_dataloader, eval_dataloader