import argparse
import sys
import os
import torch
# import existing helpers
from data_loader import *
from model_training import *

from typing import Iterable, Any, Optional, Tuple, List, Dict
import io
import os
import argparse

import pandas as pd
from datasets import load_dataset, Dataset
from PIL import Image

import torch
from torch.utils.data import Dataset as TorchDataset, DataLoader
from transformers import TrOCRProcessor


def validate_required_columns(df: pd.DataFrame, required_columns: Iterable[str], context: str = "Input parquet") -> None:
	required = set(required_columns)
	missing = required - set(df.columns)
	if missing:
		raise ValueError(f"{context} missing required columns: {sorted(missing)}")


def load_parquet_dataframe(parquet_path: str, required_columns: Optional[Iterable[str]] = None) -> pd.DataFrame:
	df = pd.read_parquet(parquet_path)
	if required_columns is not None:
		validate_required_columns(df, required_columns)
	return df


def extract_image_bytes(image_data: Any) -> bytes:
	if isinstance(image_data, dict) and "bytes" in image_data:
		return image_data["bytes"]
	return image_data


def load_image_as_rgb(image_data: Any) -> Image.Image:
	if hasattr(image_data, "convert"):
		return image_data.convert("RGB")
	if isinstance(image_data, dict) and "bytes" in image_data:
		return Image.open(io.BytesIO(image_data["bytes"])).convert("RGB")
	if isinstance(image_data, bytes):
		return Image.open(io.BytesIO(image_data)).convert("RGB")
	return Image.open(image_data).convert("RGB")


def load_parquet_data_with_fallback(
	parquet_path: str,
	image_column: str = "Image",
	text_column: str = "Text",
	id_column: str = "Identifier",
) -> Dataset:
	if not os.path.exists(parquet_path):
		raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

	try:
		dataset = load_dataset("parquet", data_files=parquet_path)["train"]
		print(f"Loaded dataset with {len(dataset)} samples from {parquet_path}")
		return dataset
	except Exception as e:
		print(f"Error loading with datasets library: {e}")
		df = pd.read_parquet(parquet_path)
		validate_required_columns(df, [id_column, image_column, text_column], context="Parquet")
		dataset = Dataset.from_pandas(df)
		print(f"Loaded dataset with {len(dataset)} samples from {parquet_path} (pandas fallback)")
		return dataset


def decode_parquet_image_example(
	example: Dict[str, Any],
	image_column: str = "Image",
	text_column: str = "Text",
	id_column: str = "Identifier",
) -> Dict[str, Any]:
	try:
		image_data = example[image_column]

		if hasattr(image_data, "convert"):
			image = image_data.convert("RGB")
		elif isinstance(image_data, dict) and "bytes" in image_data:
			image = Image.open(io.BytesIO(image_data["bytes"]) ).convert("RGB")
		elif isinstance(image_data, bytes):
			image = Image.open(io.BytesIO(image_data)).convert("RGB")
		else:
			image = Image.open(image_data).convert("RGB")

		return {"image": image, "text": str(example.get(text_column, "")), "id": str(example.get(id_column, ""))}
	except Exception as e:
		print(f"Error decoding image: {e}")
		return {"image": Image.new("RGB", (224, 224), color=(0, 0, 0)), "text": "", "id": ""}


class TrOCRDataset(TorchDataset):
	def __init__(self, hf_dataset: Dataset, processor: TrOCRProcessor, max_target_length: int = 128, sample_limit: Optional[int] = None):
		self.hf_dataset = hf_dataset
		self.processor = processor
		self.max_target_length = max_target_length
		self.sample_limit = sample_limit

	def __len__(self) -> int:
		return min(len(self.hf_dataset), self.sample_limit) if self.sample_limit is not None else len(self.hf_dataset)

	def __getitem__(self, idx: int) -> Dict[str, Any]:
		example = self.hf_dataset[idx]
		decoded = decode_parquet_image_example(example)
		image = decoded["image"]
		text = decoded["text"]

		# Processor returns pixel values as (1, C, H, W) when return_tensors='pt'
		pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)

		tokenized = self.processor.tokenizer(
			text,
			padding="max_length",
			truncation=True,
			max_length=self.max_target_length,
			return_tensors="pt",
		).input_ids.squeeze(0)

		labels = tokenized.clone()
		labels[labels == self.processor.tokenizer.pad_token_id] = -100

		return {
			"pixel_values": pixel_values,
			"labels": labels,
			"id": decoded.get("id", ""),
			"text": text,
		}


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
	pixel_values = torch.stack([item["pixel_values"] for item in batch])
	labels = torch.stack([item["labels"] for item in batch])
	ids = [item.get("id") for item in batch]
	texts = [item.get("text") for item in batch]
	return {"pixel_values": pixel_values, "labels": labels, "ids": ids, "texts": texts}


def prepare_dataset_for_training(
	parquet_path: str,
	processor_name: str = "microsoft/trocr-small-handwritten",
	max_target_length: int = 128,
	sample_limit: Optional[int] = None,
) -> Tuple[TrOCRDataset, TrOCRProcessor]:
	processor = TrOCRProcessor.from_pretrained(processor_name)
	hf_dataset = load_parquet_data_with_fallback(parquet_path)
	dataset = TrOCRDataset(hf_dataset, processor, max_target_length=max_target_length, sample_limit=sample_limit)
	return dataset, processor


def train_trocer(paths_data_path, trocr_path, path_to_save, test_size=0.2, val_size=0.2, max_length=64, early_stopping=True, no_repeat_ngram_size=3, length_penalty=2.0, num_beams=4, learning_rate=5e-5, batch_size=24, sample_limit=None):
    """
    Train the TrOCR model.

    Args:
        paths_data_path (str): The file path to the data paths file.
        trocr_path (str): The file path to the TrOCR model.
        path_to_save (str): The directory path to save the trained model.
        test_size (float, optional): The proportion of the dataset to include in the test split. Defaults to 0.2.
        val_size (float, optional): The proportion of the dataset to include in the validation split. Defaults to 0.2.
        max_length (int, optional): The maximum length of the input sequences. Defaults to 64.
        early_stopping (bool, optional): Whether to use early stopping during training. Defaults to True.
        no_repeat_ngram_size (int, optional): The size of the n-gram to avoid repeating in the generated sequences. Defaults to 3.
        length_penalty (float, optional): The length penalty factor for beam search. Defaults to 2.0.
        num_beams (int, optional): The number of beams for beam search. Defaults to 4.
        learning_rate (float, optional): The learning rate for the optimizer. Defaults to 5e-5.
        batch_size (int, optional): The batch size for training. Defaults to 24.
        sample_limit (int, optional): Maximum number of dataset rows to use. Defaults to None.
    """
    processor = load_processor(trocr_path)

    # If a directory with files named 'train', 'validation' and 'test' exists, load those files individually
    if os.path.isdir(paths_data_path):
        train_file = os.path.join(paths_data_path, 'train')
        val_file = os.path.join(paths_data_path, 'validation')
        test_file = os.path.join(paths_data_path, 'test')
        if os.path.exists(train_file) and os.path.exists(test_file):
            # load each split separately (these may be parquet files without extension)
            train_ds = load_parquet_data_with_fallback(train_file)
            val_ds = load_parquet_data_with_fallback(val_file) if os.path.exists(val_file) else None
            test_ds = load_parquet_data_with_fallback(test_file)
            # create val or test from train if missing
            if val_ds is None:
                split = train_ds.train_test_split(test_size=val_size, seed=42)
                train_ds = split['train']
                val_ds = split['test']
            if test_ds is None:
                split = train_ds.train_test_split(test_size=test_size, seed=42)
                train_ds = split['train']
                test_ds = split['test']
        else:
            # not per-split files, try loading as single dataset
            hf_ds = load_parquet_data_with_fallback(paths_data_path)
            if hasattr(hf_ds, 'keys') and ('train' in hf_ds.keys() or 'validation' in hf_ds.keys() or 'test' in hf_ds.keys()):
                train_ds = hf_ds.get('train')
                val_ds = hf_ds.get('validation') or hf_ds.get('val')
                test_ds = hf_ds.get('test')
                if val_ds is None and train_ds is not None:
                    split = train_ds.train_test_split(test_size=val_size, seed=42)
                    train_ds = split['train']
                    val_ds = split['test']
                if test_ds is None and train_ds is not None:
                    split = train_ds.train_test_split(test_size=test_size, seed=42)
                    train_ds = split['train']
                    test_ds = split['test']
            else:
                split1 = hf_ds.train_test_split(test_size=test_size, seed=42)
                train_rem = split1['train']
                test_ds = split1['test']
                split2 = train_rem.train_test_split(test_size=val_size, seed=42)
                train_ds = split2['train']
                val_ds = split2['test']
    else:
        # path not a directory — try loading as single parquet file/dataset
        hf_ds = load_parquet_data_with_fallback(paths_data_path)
        if hasattr(hf_ds, 'keys') and ('train' in hf_ds.keys() or 'validation' in hf_ds.keys() or 'test' in hf_ds.keys()):
            train_ds = hf_ds.get('train')
            val_ds = hf_ds.get('validation') or hf_ds.get('val')
            test_ds = hf_ds.get('test')
            if val_ds is None and train_ds is not None:
                split = train_ds.train_test_split(test_size=val_size, seed=42)
                train_ds = split['train']
                val_ds = split['test']
            if test_ds is None and train_ds is not None:
                split = train_ds.train_test_split(test_size=test_size, seed=42)
                train_ds = split['train']
                test_ds = split['test']
        else:
            split1 = hf_ds.train_test_split(test_size=test_size, seed=42)
            train_rem = split1['train']
            test_ds = split1['test']
            split2 = train_rem.train_test_split(test_size=val_size, seed=42)
            train_ds = split2['train']
            val_ds = split2['test']

    train_dataset = TrOCRDataset(train_ds, processor, sample_limit=sample_limit)
    eval_dataset = TrOCRDataset(val_ds, processor, sample_limit=sample_limit)
    test_dataset = TrOCRDataset(test_ds, processor, sample_limit=sample_limit)

    # collate function: return only tensors expected by training loop
    def _collate(batch):
        return {
            'pixel_values': torch.stack([b['pixel_values'] for b in batch]),
            'labels': torch.stack([b['labels'] for b in batch]),
        }

    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=_collate)
    eval_dataloader = torch.utils.data.DataLoader(eval_dataset, batch_size=batch_size, collate_fn=_collate)

    # Execute training loop: load model, set params, train and save
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = load_model(trocr_path)
    model = set_model_params(model, processor, max_length=max_length, early_stopping=early_stopping, no_repeat_ngram_size=no_repeat_ngram_size, length_penalty=length_penalty, num_beams=num_beams)

    # optimizer
    try:
        optimizer = AdamW(model.parameters(), lr=learning_rate)
    except NameError:
        from transformers import AdamW as _AdamW
        optimizer = _AdamW(model.parameters(), lr=learning_rate)

    print("Starting training...")
    model = train_model(model, train_dataloader, eval_dataloader, optimizer, device)

    # ensure save dir
    os.makedirs(path_to_save, exist_ok=True)
    model = save_model(model, path_to_save)
    print("Training finished and model saved to:", path_to_save)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TrOCR Model")
    parser.add_argument("--paths_data_path", type=str, required=True, help="Path to your dataset folder or parquet file")
    parser.add_argument("--trocr_path", type=str, default="microsoft/trocr-small-handwritten", help="Model name or path")
    parser.add_argument("--path_to_save", type=str, default="./out", help="Directory to save checkpoint files")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test set proportion")
    parser.add_argument("--val_size", type=float, default=0.2, help="Validation set proportion")
    parser.add_argument("--max_length", type=int, default=64, help="Maximum generated token sequence length")
    parser.add_argument("--early_stopping", type=bool, default=True, help="Use early stopping criteria")
    parser.add_argument("--no_repeat_ngram_size", type=int, default=3, help="Avoid repeating n-grams of this length")
    parser.add_argument("--length_penalty", type=float, default=2.0, help="Length penalty for generation beam search")
    parser.add_argument("--num_beams", type=int, default=4, help="Number of beams for generation search")
    parser.add_argument("--learning_rate", type=float, default=5e-5, help="Learning rate value for optimizer")
    parser.add_argument("--batch_size", type=int, default=24, help="Batch sizing configuration")
    parser.add_argument("--sample-limit", dest="sample_limit", type=int, default=None, help="Truncate dataset rows count limit")

    args = parser.parse_args()

    train_trocer(
        paths_data_path=args.paths_data_path, 
        trocr_path=args.trocr_path, 
        path_to_save=args.path_to_save, 
        test_size=args.test_size, 
        val_size=args.val_size, 
        max_length=args.max_length, 
        early_stopping=args.early_stopping, 
        no_repeat_ngram_size=args.no_repeat_ngram_size, 
        length_penalty=args.length_penalty, 
        num_beams=args.num_beams, 
        learning_rate=args.learning_rate, 
        batch_size=args.batch_size, 
        sample_limit=args.sample_limit
    )
