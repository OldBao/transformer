"""
Vocabulary and tokenization utilities.
Builds vocabulary from training data with BPE tokenization.
"""

from typing import List, Optional, Dict
from collections import Counter
import torch
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
import pickle
import os


class Vocabulary:
    """
    Vocabulary class with BPE tokenization support.
    Handles encoding/decoding and special tokens.
    """
    
    # Special tokens
    PAD_TOKEN = '<pad>'
    UNK_TOKEN = '<unk>'
    BOS_TOKEN = '<bos>'  # Beginning of sequence
    EOS_TOKEN = '<eos>'  # End of sequence
    
    def __init__(self, vocab_size: int = 32000):
        """
        Args:
            vocab_size: Maximum vocabulary size
        """
        self.vocab_size = vocab_size
        self.tokenizer = None
        
        # Special token IDs (will be set after training)
        self.pad_id = 0
        self.unk_id = 1
        self.bos_id = 2
        self.eos_id = 3
        
    def build_from_texts(self, texts: List[str], save_path: Optional[str] = None):
        """
        Build vocabulary from a list of texts using BPE.
        
        Args:
            texts: List of text strings
            save_path: Optional path to save the trained tokenizer
        """
        print(f"Building vocabulary with size {self.vocab_size}...")
        
        # Initialize BPE tokenizer
        self.tokenizer = Tokenizer(BPE(unk_token=self.UNK_TOKEN))
        self.tokenizer.pre_tokenizer = Whitespace()
        
        # Configure trainer
        trainer = BpeTrainer(
            vocab_size=self.vocab_size,
            special_tokens=[
                self.PAD_TOKEN,
                self.UNK_TOKEN,
                self.BOS_TOKEN,
                self.EOS_TOKEN
            ],
            show_progress=True
        )
        
        # Train tokenizer on texts
        self.tokenizer.train_from_iterator(texts, trainer=trainer)
        
        # Set up post-processor to add BOS/EOS tokens
        self.tokenizer.post_processor = TemplateProcessing(
            single=f"{self.BOS_TOKEN} $A {self.EOS_TOKEN}",
            special_tokens=[
                (self.BOS_TOKEN, self.bos_id),
                (self.EOS_TOKEN, self.eos_id),
            ],
        )
        
        # Update special token IDs
        self.pad_id = self.tokenizer.token_to_id(self.PAD_TOKEN)
        self.unk_id = self.tokenizer.token_to_id(self.UNK_TOKEN)
        self.bos_id = self.tokenizer.token_to_id(self.BOS_TOKEN)
        self.eos_id = self.tokenizer.token_to_id(self.EOS_TOKEN)
        
        print(f"Vocabulary built: {self.tokenizer.get_vocab_size()} tokens")
        print(f"Special token IDs: PAD={self.pad_id}, UNK={self.unk_id}, "
              f"BOS={self.bos_id}, EOS={self.eos_id}")
        
        if save_path:
            self.save(save_path)
    
    def encode(self, text: str, max_length: Optional[int] = None) -> torch.Tensor:
        """
        Encode text to token IDs.
        
        Args:
            text: Input text string
            max_length: Maximum sequence length (including BOS/EOS)
        
        Returns:
            Tensor of token IDs with padding
        """
        if self.tokenizer is None:
            raise ValueError("Vocabulary not built. Call build_from_texts() first.")
        
        # Encode text
        encoding = self.tokenizer.encode(text)
        ids = encoding.ids
        
        # Truncate if needed
        if max_length and len(ids) > max_length:
            # Keep BOS, truncate middle, keep EOS
            ids = [ids[0]] + ids[1:max_length-1] + [ids[-1]]
        
        # Pad if needed
        if max_length:
            padding_length = max_length - len(ids)
            if padding_length > 0:
                ids = ids + [self.pad_id] * padding_length
        
        return torch.tensor(ids, dtype=torch.long)
    
    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        Decode token IDs to text.
        
        Args:
            ids: List of token IDs
            skip_special_tokens: Whether to remove special tokens
        
        Returns:
            Decoded text string
        """
        if self.tokenizer is None:
            raise ValueError("Vocabulary not built. Call build_from_texts() first.")
        
        # Remove padding tokens
        if skip_special_tokens:
            ids = [
                id for id in ids 
                if id not in [self.pad_id, self.bos_id, self.eos_id]
            ]
        
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)
    
    def decode_batch(self, ids_batch: torch.Tensor, skip_special_tokens: bool = True) -> List[str]:
        """
        Decode a batch of token ID sequences.
        
        Args:
            ids_batch: Tensor of shape (batch_size, seq_len)
            skip_special_tokens: Whether to remove special tokens
        
        Returns:
            List of decoded strings
        """
        return [
            self.decode(ids.tolist(), skip_special_tokens=skip_special_tokens)
            for ids in ids_batch
        ]
    
    def save(self, path: str):
        """Save vocabulary to file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # Save tokenizer
        tokenizer_path = path + '.tokenizer.json'
        self.tokenizer.save(tokenizer_path)
        
        # Save metadata
        metadata = {
            'vocab_size': self.vocab_size,
            'pad_id': self.pad_id,
            'unk_id': self.unk_id,
            'bos_id': self.bos_id,
            'eos_id': self.eos_id,
        }
        with open(path + '.meta.pkl', 'wb') as f:
            pickle.dump(metadata, f)
        
        print(f"Vocabulary saved to {path}")
    
    def load(self, path: str):
        """Load vocabulary from file."""
        # Load tokenizer
        tokenizer_path = path + '.tokenizer.json'
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        
        # Load metadata
        with open(path + '.meta.pkl', 'rb') as f:
            metadata = pickle.load(f)
        
        self.vocab_size = metadata['vocab_size']
        self.pad_id = metadata['pad_id']
        self.unk_id = metadata['unk_id']
        self.bos_id = metadata['bos_id']
        self.eos_id = metadata['eos_id']
        
        print(f"Vocabulary loaded from {path}")
        print(f"Vocab size: {self.vocab_size}")
    
    def __len__(self) -> int:
        """Return vocabulary size."""
        if self.tokenizer is None:
            return 0
        return self.tokenizer.get_vocab_size()


def build_vocabularies(
    train_data: List[Dict[str, str]],
    src_vocab_size: int = 32000,
    tgt_vocab_size: int = 32000,
    save_dir: Optional[str] = None
):
    """
    Build source and target vocabularies from training data.
    
    Args:
        train_data: List of dictionaries with 'src' and 'tgt' keys
        src_vocab_size: Source vocabulary size
        tgt_vocab_size: Target vocabulary size
        save_dir: Directory to save vocabularies
    
    Returns:
        Tuple of (src_vocab, tgt_vocab)
    """
    # Extract source and target texts
    src_texts = [item['src'] for item in train_data]
    tgt_texts = [item['tgt'] for item in train_data]
    
    # Build source vocabulary
    print("Building source vocabulary...")
    src_vocab = Vocabulary(vocab_size=src_vocab_size)
    src_vocab.build_from_texts(
        src_texts,
        save_path=os.path.join(save_dir, 'src_vocab') if save_dir else None
    )
    
    # Build target vocabulary
    print("Building target vocabulary...")
    tgt_vocab = Vocabulary(vocab_size=tgt_vocab_size)
    tgt_vocab.build_from_texts(
        tgt_texts,
        save_path=os.path.join(save_dir, 'tgt_vocab') if save_dir else None
    )
    
    return src_vocab, tgt_vocab

