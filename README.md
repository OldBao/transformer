# Self-Attention Translation Model

A PyTorch-based implementation for training a translation model using self-attention mechanisms.

## Project Structure

```
transformer/
├── data/
│   ├── __init__.py
│   ├── dataset.py          # Dataset downloading and processing
│   └── vocabulary.py       # Vocabulary building and tokenization
├── model/
│   └── transformer.py      # Model architecture (TO BE IMPLEMENTED)
├── training/
│   ├── __init__.py
│   ├── trainer.py          # Training loop
│   └── utils.py            # Training utilities
├── config/
│   └── default.yaml        # Default configuration
├── main.py                 # Main training script
├── requirements.txt        # Dependencies
└── README.md              # This file
```

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run training:
```bash
python main.py --config config/default.yaml
```

## Configuration

Edit `config/default.yaml` to customize:
- Dataset selection (default: WMT14 en-de)
- Model hyperparameters
- Training parameters
- Vocabulary size and tokenization settings

## Model Implementation

The model architecture is located in `model/transformer.py`. You need to implement:
- `TransformerModel` class with self-attention mechanisms
- Encoder and Decoder components
- Multi-head attention layers

## Features

- ✅ Automatic dataset downloading from HuggingFace
- ✅ Vocabulary building with BPE tokenization
- ✅ Training loop with validation
- ✅ TensorBoard logging
- ✅ Checkpoint saving and loading
- ⏳ Model architecture (for you to implement!)

## Dataset

By default, uses translation datasets from HuggingFace:
- WMT14 English-German
- Can be configured to use other translation pairs

## Training

The training framework includes:
- Gradient accumulation
- Learning rate scheduling
- Checkpoint management
- BLEU score evaluation
- TensorBoard visualization

