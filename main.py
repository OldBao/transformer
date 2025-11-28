"""
Main training script for transformer translation model.
Handles data loading, model initialization, and training.
"""

import argparse
import yaml
import torch
import os
import random
import numpy as np

from data import load_translation_data, create_dataloaders
from data.vocabulary import build_vocabularies, Vocabulary
from model.transformer import TransformerModel
from training import Trainer
from training.utils import NoamScheduler, initialize_weights


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_device(device_str: str) -> torch.device:
    """Get PyTorch device."""
    if device_str == 'cuda' and torch.cuda.is_available():
        return torch.device('cuda')
    elif device_str == 'mps' and torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description='Train transformer translation model')
    parser.add_argument(
        '--config',
        type=str,
        default='config/default.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume from'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Load configuration
    config = load_config(args.config)
    print("Configuration loaded:")
    print(yaml.dump(config, default_flow_style=False))
    
    # Get device
    device = get_device(config['device'])
    print(f"\nUsing device: {device}")
    
    # ========================================================================
    # Load Data
    # ========================================================================
    print("\n" + "="*70)
    print("STEP 1: Loading Dataset")
    print("="*70)
    
    train_data, val_data, test_data = load_translation_data(
        dataset_name=config['data']['dataset_name'],
        language_pair=config['data']['language_pair'],
        cache_dir=config['data']['cache_dir'],
        max_samples=config['data']['max_samples']
    )
    
    # ========================================================================
    # Build Vocabularies
    # ========================================================================
    print("\n" + "="*70)
    print("STEP 2: Building Vocabularies")
    print("="*70)
    
    vocab_dir = config['data']['vocab_save_dir']
    os.makedirs(vocab_dir, exist_ok=True)
    
    src_vocab_path = os.path.join(vocab_dir, 'src_vocab')
    tgt_vocab_path = os.path.join(vocab_dir, 'tgt_vocab')
    
    # Check if vocabularies already exist
    if (os.path.exists(src_vocab_path + '.tokenizer.json') and 
        os.path.exists(tgt_vocab_path + '.tokenizer.json')):
        print("Loading existing vocabularies...")
        src_vocab = Vocabulary(vocab_size=config['data']['src_vocab_size'])
        tgt_vocab = Vocabulary(vocab_size=config['data']['tgt_vocab_size'])
        src_vocab.load(src_vocab_path)
        tgt_vocab.load(tgt_vocab_path)
    else:
        print("Building new vocabularies...")
        src_vocab, tgt_vocab = build_vocabularies(
            train_data,
            src_vocab_size=config['data']['src_vocab_size'],
            tgt_vocab_size=config['data']['tgt_vocab_size'],
            save_dir=vocab_dir
        )
    
    # ========================================================================
    # Create DataLoaders
    # ========================================================================
    print("\n" + "="*70)
    print("STEP 3: Creating DataLoaders")
    print("="*70)
    
    train_loader, val_loader, test_loader = create_dataloaders(
        train_data,
        val_data,
        test_data,
        src_vocab,
        tgt_vocab,
        batch_size=config['training']['batch_size'],
        max_length=config['data']['max_length'],
        num_workers=config['training']['num_workers']
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    if test_loader:
        print(f"Test batches: {len(test_loader)}")
    
    # ========================================================================
    # Initialize Model
    # ========================================================================
    print("\n" + "="*70)
    print("STEP 4: Initializing Model")
    print("="*70)
    
    try:
        model = TransformerModel(
            src_vocab_size=len(src_vocab),
            tgt_vocab_size=len(tgt_vocab),
            d_model=config['model']['d_model'],
            nhead=config['model']['nhead'],
            num_encoder_layers=config['model']['num_encoder_layers'],
            num_decoder_layers=config['model']['num_decoder_layers'],
            dim_feedforward=config['model']['dim_feedforward'],
            dropout=config['model']['dropout'],
            max_seq_length=config['model']['max_seq_length'],
            pad_idx=tgt_vocab.pad_id
        )
        
        # Initialize weights
        initialize_weights(model)
        
    except NotImplementedError as e:
        print("\n" + "="*70)
        print("⚠️  MODEL NOT IMPLEMENTED!")
        print("="*70)
        print("\nThe model architecture needs to be implemented in:")
        print("  model/transformer.py")
        print("\nPlease implement the following:")
        print("  1. __init__() - Initialize model components")
        print("  2. forward() - Forward pass through the model")
        print("  3. generate() - Greedy decoding for inference")
        print("\nKey components to implement:")
        print("  - Token embeddings")
        print("  - Positional encodings")
        print("  - Multi-head attention")
        print("  - Encoder and Decoder")
        print("  - Feed-forward networks")
        print("\nAfter implementing the model, run this script again!")
        print("="*70)
        return
    
    model = model.to(device)
    print(f"Model initialized and moved to {device}")
    
    # ========================================================================
    # Initialize Optimizer and Scheduler
    # ========================================================================
    print("\n" + "="*70)
    print("STEP 5: Setting up Optimizer and Scheduler")
    print("="*70)
    
    if config['optimizer']['type'] == 'adam':
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config['optimizer']['lr'],
            betas=config['optimizer']['betas'],
            eps=config['optimizer']['eps']
        )
    elif config['optimizer']['type'] == 'adamw':
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config['optimizer']['lr'],
            betas=config['optimizer']['betas'],
            eps=config['optimizer']['eps'],
            weight_decay=config['optimizer']['weight_decay']
        )
    else:
        raise ValueError(f"Unknown optimizer: {config['optimizer']['type']}")
    
    if config['scheduler']['use_noam']:
        scheduler = NoamScheduler(
            optimizer,
            d_model=config['model']['d_model'],
            warmup_steps=config['scheduler']['warmup_steps'],
            factor=config['scheduler']['factor']
        )
        print("Using Noam learning rate scheduler")
    else:
        scheduler = None
        print(f"Using constant learning rate: {config['optimizer']['lr']}")
    
    # ========================================================================
    # Initialize Trainer
    # ========================================================================
    print("\n" + "="*70)
    print("STEP 6: Initializing Trainer")
    print("="*70)
    
    # Merge training config
    training_config = {
        **config['training'],
        'label_smoothing': config['training']['label_smoothing'],
        'grad_clip': config['training']['grad_clip'],
        'save_every': config['training']['save_every'],
        'bleu_every': config['training']['bleu_every'],
        'max_gen_length': config['training']['max_gen_length']
    }
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        src_vocab=src_vocab,
        tgt_vocab=tgt_vocab,
        config=training_config,
        device=device,
        checkpoint_dir=config['paths']['checkpoint_dir'],
        log_dir=config['paths']['log_dir']
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        print(f"\nResuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    # ========================================================================
    # Train
    # ========================================================================
    print("\n" + "="*70)
    print("STEP 7: Training")
    print("="*70)
    
    try:
        trainer.train(num_epochs=config['training']['num_epochs'])
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        print("Saving checkpoint...")
        trainer.save_checkpoint()
        print("Checkpoint saved!")
    
    print("\n" + "="*70)
    print("Training Complete!")
    print("="*70)
    print(f"\nCheckpoints saved to: {config['paths']['checkpoint_dir']}")
    print(f"TensorBoard logs saved to: {config['paths']['log_dir']}")
    print("\nTo view training progress:")
    print(f"  tensorboard --logdir {config['paths']['log_dir']}")


if __name__ == '__main__':
    main()

