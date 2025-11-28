"""
Dataset loading and processing for translation tasks.
Downloads datasets from HuggingFace and prepares them for training.
"""

import os
from typing import Dict, List, Tuple, Optional
from datasets import load_dataset
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


class TranslationDataset(Dataset):
    """
    PyTorch Dataset for translation tasks.
    Handles tokenization and batching of source-target pairs.
    """
    
    def __init__(
        self,
        data: List[Dict[str, str]],
        src_vocab,
        tgt_vocab,
        max_length: int = 100
    ):
        """
        Args:
            data: List of dictionaries with 'src' and 'tgt' keys
            src_vocab: Source language vocabulary
            tgt_vocab: Target language vocabulary
            max_length: Maximum sequence length
        """
        self.data = data
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_length = max_length
        
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Returns a dictionary containing:
            - src: Source sequence tensor
            - tgt: Target sequence tensor
            - src_mask: Source padding mask
            - tgt_mask: Target padding mask
        """
        item = self.data[idx]
        
        # Tokenize and encode
        src_tokens = self.src_vocab.encode(item['src'], max_length=self.max_length)
        tgt_tokens = self.tgt_vocab.encode(item['tgt'], max_length=self.max_length)
        
        # Create masks (1 for real tokens, 0 for padding)
        src_mask = (src_tokens != self.src_vocab.pad_id).long()
        tgt_mask = (tgt_tokens != self.tgt_vocab.pad_id).long()
        
        return {
            'src': src_tokens,
            'tgt': tgt_tokens,
            'src_mask': src_mask,
            'tgt_mask': tgt_mask
        }


def load_translation_data(
    dataset_name: str = 'wmt14',
    language_pair: str = 'de-en',
    cache_dir: Optional[str] = None,
    max_samples: Optional[int] = None
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    """
    Load translation dataset from HuggingFace.
    
    Args:
        dataset_name: Name of the dataset (e.g., 'wmt14', 'wmt16', 'opus100')
        language_pair: Language pair (e.g., 'de-en', 'fr-en')
        cache_dir: Directory to cache downloaded datasets
        max_samples: Maximum number of samples to load (None for all)
    
    Returns:
        Tuple of (train_data, val_data, test_data)
        Each is a list of dictionaries with 'src' and 'tgt' keys
    """
    print(f"Loading {dataset_name} dataset for {language_pair}...")
    
    if cache_dir is None:
        cache_dir = os.path.join(os.path.expanduser('~'), '.cache', 'translation_datasets')
    
    # Load dataset from HuggingFace
    try:
        if dataset_name == 'wmt14':
            dataset = load_dataset('wmt14', language_pair, cache_dir=cache_dir)
        elif dataset_name == 'wmt16':
            dataset = load_dataset('wmt16', language_pair, cache_dir=cache_dir)
        elif dataset_name == 'opus100':
            # OPUS-100 uses different format
            lang_code = language_pair.replace('-', '')
            dataset = load_dataset('opus100', lang_code, cache_dir=cache_dir)
        else:
            # Try loading as a generic dataset
            dataset = load_dataset(dataset_name, language_pair, cache_dir=cache_dir)
    except Exception as e:
        print(f"Error loading {dataset_name}: {e}")
        print("Falling back to opus_books dataset...")
        dataset = load_dataset('opus_books', language_pair, cache_dir=cache_dir)
    
    # Parse language codes
    src_lang, tgt_lang = language_pair.split('-')
    
    def process_split(split_name: str) -> List[Dict[str, str]]:
        """Process a dataset split into our format."""
        if split_name not in dataset:
            print(f"Warning: {split_name} split not found, skipping...")
            return []
        
        split_data = dataset[split_name]
        processed = []
        
        # Determine the structure of the dataset
        sample = split_data[0]
        
        # Handle different dataset structures
        if 'translation' in sample:
            # WMT format
            for item in tqdm(split_data, desc=f"Processing {split_name}"):
                translation = item['translation']
                processed.append({
                    'src': translation[src_lang],
                    'tgt': translation[tgt_lang]
                })
                if max_samples and len(processed) >= max_samples:
                    break
        elif src_lang in sample and tgt_lang in sample:
            # Direct format
            for item in tqdm(split_data, desc=f"Processing {split_name}"):
                processed.append({
                    'src': item[src_lang],
                    'tgt': item[tgt_lang]
                })
                if max_samples and len(processed) >= max_samples:
                    break
        else:
            raise ValueError(f"Unknown dataset structure: {sample.keys()}")
        
        return processed
    
    # Process all splits
    train_data = process_split('train')
    
    # Some datasets use 'validation', others use 'dev'
    val_data = process_split('validation') or process_split('dev')
    
    # Try test split
    test_data = process_split('test')
    
    # If no validation split, create one from training data
    if not val_data and train_data:
        split_idx = int(len(train_data) * 0.95)
        val_data = train_data[split_idx:]
        train_data = train_data[:split_idx]
        print(f"Created validation split: {len(val_data)} samples")
    
    print(f"Dataset loaded:")
    print(f"  Train: {len(train_data)} samples")
    print(f"  Validation: {len(val_data)} samples")
    print(f"  Test: {len(test_data)} samples")
    
    return train_data, val_data, test_data


def create_dataloaders(
    train_data: List[Dict[str, str]],
    val_data: List[Dict[str, str]],
    test_data: List[Dict[str, str]],
    src_vocab,
    tgt_vocab,
    batch_size: int = 32,
    max_length: int = 100,
    num_workers: int = 0
):
    """
    Create PyTorch DataLoaders for train/val/test splits.
    
    Args:
        train_data: Training data
        val_data: Validation data
        test_data: Test data
        src_vocab: Source vocabulary
        tgt_vocab: Target vocabulary
        batch_size: Batch size
        max_length: Maximum sequence length
        num_workers: Number of data loading workers
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    from torch.utils.data import DataLoader
    
    def collate_fn(batch):
        """Custom collate function to handle batching."""
        src = torch.stack([item['src'] for item in batch])
        tgt = torch.stack([item['tgt'] for item in batch])
        src_mask = torch.stack([item['src_mask'] for item in batch])
        tgt_mask = torch.stack([item['tgt_mask'] for item in batch])
        
        return {
            'src': src,
            'tgt': tgt,
            'src_mask': src_mask,
            'tgt_mask': tgt_mask
        }
    
    train_dataset = TranslationDataset(train_data, src_vocab, tgt_vocab, max_length)
    val_dataset = TranslationDataset(val_data, src_vocab, tgt_vocab, max_length)
    test_dataset = TranslationDataset(test_data, src_vocab, tgt_vocab, max_length) if test_data else None
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    test_loader = None
    if test_dataset:
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=True
        )
    
    return train_loader, val_loader, test_loader

