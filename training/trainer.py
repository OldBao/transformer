"""
Training loop and checkpoint management.
"""

import os
import time
from typing import Optional, Dict
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .utils import LabelSmoothing, calculate_bleu, count_parameters


class Trainer:
    """
    Handles the training loop, validation, and checkpointing.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        optimizer: torch.optim.Optimizer,
        scheduler,
        src_vocab,
        tgt_vocab,
        config: Dict,
        device: torch.device,
        checkpoint_dir: str = './checkpoints',
        log_dir: str = './logs'
    ):
        """
        Args:
            model: The transformer model
            train_loader: Training data loader
            val_loader: Validation data loader
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            src_vocab: Source vocabulary
            tgt_vocab: Target vocabulary
            config: Configuration dictionary
            device: Device to train on
            checkpoint_dir: Directory to save checkpoints
            log_dir: Directory for TensorBoard logs
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.config = config
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        
        # Create directories
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        
        # TensorBoard writer
        self.writer = SummaryWriter(log_dir=log_dir)
        
        # Loss function
        self.criterion = LabelSmoothing(
            vocab_size=len(tgt_vocab),
            padding_idx=tgt_vocab.pad_id,
            smoothing=config.get('label_smoothing', 0.1)
        )
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        
        # Log model info
        num_params = count_parameters(model)
        print(f"Model has {num_params:,} trainable parameters")
        
    def train_epoch(self) -> float:
        """
        Train for one epoch.
        
        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0
        total_tokens = 0
        
        # tqdm is used to display a progress bar during training.
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            src = batch['src'].to(self.device)
            tgt = batch['tgt'].to(self.device)
            src_mask = batch['src_mask'].to(self.device)
            tgt_mask = batch['tgt_mask'].to(self.device)
            
            # Prepare target input (all but last token) and output (all but first token)
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            tgt_mask_input = tgt_mask[:, :-1]
            
            # Forward pass
            self.optimizer.zero_grad()
            
            try:
                logits = self.model(src, tgt_input, src_mask, tgt_mask_input)
            except NotImplementedError:
                print("\n" + "="*70)
                print("ERROR: Model forward pass not implemented!")
                print("Please implement the TransformerModel in model/transformer.py")
                print("="*70)
                raise
            
            # Calculate loss
            batch_size, seq_len, vocab_size = logits.shape
            loss = self.criterion(
                logits.reshape(-1, vocab_size),
                tgt_output.reshape(-1)
            )
            
            # Count non-padding tokens
            n_tokens = (tgt_output != self.tgt_vocab.pad_id).sum().item()
            loss = loss / n_tokens
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.get('grad_clip', 1.0)
            )
            
            self.optimizer.step()
            
            # Update scheduler
            if self.scheduler is not None:
                self.scheduler.step()
                current_lr = self.scheduler.get_last_lr()[0]
            else:
                current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update metrics
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens
            self.global_step += 1
            
            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'lr': f'{current_lr:.2e}'
            })
            
            # Log to TensorBoard
            if self.global_step % 100 == 0:
                self.writer.add_scalar('train/loss', loss.item(), self.global_step)
                self.writer.add_scalar('train/learning_rate', current_lr, self.global_step)
        
        avg_loss = total_loss / total_tokens
        return avg_loss
    
    @torch.no_grad()
    def validate(self, calculate_bleu_score: bool = False) -> Dict[str, float]:
        """
        Validate the model.
        
        Args:
            calculate_bleu_score: Whether to calculate BLEU score (slower)
        
        Returns:
            Dictionary with validation metrics
        """
        self.model.eval()
        total_loss = 0
        total_tokens = 0
        
        predictions = []
        references = []
        
        pbar = tqdm(self.val_loader, desc="Validating")
        
        for batch in pbar:
            # Move batch to device
            src = batch['src'].to(self.device)
            tgt = batch['tgt'].to(self.device)
            src_mask = batch['src_mask'].to(self.device)
            tgt_mask = batch['tgt_mask'].to(self.device)
            
            # Prepare target
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            tgt_mask_input = tgt_mask[:, :-1]
            
            # Forward pass
            try:
                logits = self.model(src, tgt_input, src_mask, tgt_mask_input)
            except NotImplementedError:
                print("\n" + "="*70)
                print("ERROR: Model forward pass not implemented!")
                print("Please implement the TransformerModel in model/transformer.py")
                print("="*70)
                raise
            
            # Calculate loss
            batch_size, seq_len, vocab_size = logits.shape
            loss = self.criterion(
                logits.reshape(-1, vocab_size),
                tgt_output.reshape(-1)
            )
            
            n_tokens = (tgt_output != self.tgt_vocab.pad_id).sum().item()
            loss = loss / n_tokens
            
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens
            
            # Generate translations for BLEU score
            if calculate_bleu_score:
                try:
                    # Generate predictions
                    generated = self.model.generate(
                        src,
                        src_mask,
                        max_length=self.config.get('max_gen_length', 100),
                        bos_idx=self.tgt_vocab.bos_id,
                        eos_idx=self.tgt_vocab.eos_id
                    )
                    
                    # Decode predictions and references
                    pred_texts = self.tgt_vocab.decode_batch(generated)
                    ref_texts = self.tgt_vocab.decode_batch(tgt)
                    
                    predictions.extend(pred_texts)
                    references.extend(ref_texts)
                except NotImplementedError:
                    calculate_bleu_score = False
                    print("Warning: Model.generate() not implemented, skipping BLEU calculation")
        
        avg_loss = total_loss / total_tokens
        
        metrics = {'loss': avg_loss}
        
        if calculate_bleu_score and predictions:
            bleu = calculate_bleu(predictions, references)
            metrics['bleu'] = bleu
        
        return metrics
    
    def train(self, num_epochs: int):
        """
        Train the model for multiple epochs.
        
        Args:
            num_epochs: Number of epochs to train
        """
        print(f"\nStarting training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        print()
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch + 1
            
            # Train
            train_loss = self.train_epoch()
            
            # Validate
            val_metrics = self.validate(
                calculate_bleu_score=(epoch % self.config.get('bleu_every', 5) == 0)
            )
            
            # Log metrics
            print(f"\nEpoch {self.current_epoch}:")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f}")
            if 'bleu' in val_metrics:
                print(f"  BLEU: {val_metrics['bleu']:.2f}")
            
            self.writer.add_scalar('val/loss', val_metrics['loss'], self.current_epoch)
            if 'bleu' in val_metrics:
                self.writer.add_scalar('val/bleu', val_metrics['bleu'], self.current_epoch)
            
            # Save checkpoint
            is_best = val_metrics['loss'] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_metrics['loss']
            
            self.save_checkpoint(is_best=is_best)
            
            print()
        
        print("Training completed!")
        self.writer.close()
    
    def save_checkpoint(self, is_best: bool = False):
        """
        Save model checkpoint.
        
        Args:
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config,
        }
        
        # Save latest checkpoint
        checkpoint_path = os.path.join(self.checkpoint_dir, 'latest.pt')
        torch.save(checkpoint, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'best.pt')
            torch.save(checkpoint, best_path)
            print(f"  💾 Saved best checkpoint (val_loss: {self.best_val_loss:.4f})")
        
        # Save periodic checkpoint
        if self.current_epoch % self.config.get('save_every', 10) == 0:
            epoch_path = os.path.join(self.checkpoint_dir, f'epoch_{self.current_epoch}.pt')
            torch.save(checkpoint, epoch_path)
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        Load model from checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint['best_val_loss']
        
        print(f"Loaded checkpoint from epoch {self.current_epoch}")

