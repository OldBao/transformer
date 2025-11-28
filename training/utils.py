"""
Training utilities including loss functions, schedulers, and metrics.
"""

import torch
import torch.nn as nn
from typing import List
import sacrebleu


class LabelSmoothing(nn.Module):
    """
    Label smoothing loss.
    Prevents the model from becoming over-confident in predictions.
    """
    
    def __init__(self, vocab_size: int, padding_idx: int, smoothing: float = 0.1):
        """
        Args:
            vocab_size: Size of vocabulary
            padding_idx: Index of padding token (ignored in loss)
            smoothing: Smoothing factor (0.0 = no smoothing, 0.1 is typical)
        """
        super().__init__()
        self.criterion = nn.KLDivLoss(reduction='sum')
        self.padding_idx = padding_idx
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.vocab_size = vocab_size
        self.true_dist = None
        
    def forward(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Predictions (batch_size * seq_len, vocab_size) - log probabilities
            target: Ground truth labels (batch_size * seq_len)
        
        Returns:
            Loss value
        """
        assert x.size(1) == self.vocab_size
        
        true_dist = x.data.clone()
        true_dist.fill_(self.smoothing / (self.vocab_size - 2))
        true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        true_dist[:, self.padding_idx] = 0
        
        mask = torch.nonzero(target.data == self.padding_idx)
        if mask.dim() > 0 and len(mask) > 0:
            true_dist.index_fill_(0, mask.squeeze(), 0.0)
        
        self.true_dist = true_dist
        return self.criterion(x, true_dist.clone().detach())


class NoamScheduler:
    """
    Learning rate scheduler from 'Attention is All You Need'.
    Increases learning rate linearly for warmup steps, then decreases proportionally to inverse sqrt of step number.
    """
    
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        d_model: int,
        warmup_steps: int = 4000,
        factor: float = 1.0
    ):
        """
        Args:
            optimizer: Optimizer to schedule
            d_model: Model dimension
            warmup_steps: Number of warmup steps
            factor: Scaling factor
        """
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.factor = factor
        self._step = 0
        self._rate = 0
        
    def step(self):
        """Update learning rate."""
        self._step += 1
        rate = self.get_lr()
        for p in self.optimizer.param_groups:
            p['lr'] = rate
        self._rate = rate
        
    def get_lr(self) -> float:
        """Calculate current learning rate."""
        step = self._step
        if step == 0:
            step = 1
        return self.factor * (
            self.d_model ** (-0.5) *
            min(step ** (-0.5), step * self.warmup_steps ** (-1.5))
        )
    
    def get_last_lr(self) -> List[float]:
        """Get last learning rate (for compatibility with PyTorch schedulers)."""
        return [self._rate]


def calculate_bleu(
    predictions: List[str],
    references: List[str],
    lowercase: bool = False
) -> float:
    """
    Calculate BLEU score for translations.
    
    Args:
        predictions: List of predicted translations
        references: List of reference translations
        lowercase: Whether to lowercase before scoring
    
    Returns:
        BLEU score (0-100)
    """
    # sacrebleu expects references as list of lists
    refs = [[ref] for ref in references]
    
    bleu = sacrebleu.corpus_bleu(
        predictions,
        refs,
        lowercase=lowercase,
        tokenize='13a'  # Standard tokenization
    )
    
    return bleu.score


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def initialize_weights(model: nn.Module):
    """
    Initialize model weights using Xavier uniform initialization.
    Common practice for transformer models.
    """
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

