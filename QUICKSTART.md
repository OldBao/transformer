# Quick Start Guide

This guide will help you get started with training and using your transformer model for translation.

## Installation

1. **Create a virtual environment** (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

## Training Your Model

### Step 1: Implement the Model

The most important step - you need to implement the transformer architecture in `model/transformer.py`.

The skeleton provides the structure, but you need to implement:
- ✏️ `__init__()` - Initialize model components
- ✏️ `forward()` - Forward pass through encoder-decoder
- ✏️ `generate()` - Greedy decoding for inference

Key components to implement:
- Token embeddings for source and target
- Positional encodings (a helper is provided)
- Multi-head attention mechanisms
- Encoder layers
- Decoder layers with cross-attention
- Feed-forward networks
- Output projection layer

### Step 2: Configure Training

Edit `config/default.yaml` to customize:

```yaml
# Choose your dataset
data:
  dataset_name: 'wmt14'  # or 'wmt16', 'opus100', 'opus_books'
  language_pair: 'de-en'  # German-English translation
  max_samples: null  # Use all data (or set a number to limit)

# Adjust model size (default is base transformer)
model:
  d_model: 512
  nhead: 8
  num_encoder_layers: 6
  num_decoder_layers: 6

# Training settings
training:
  num_epochs: 50
  batch_size: 32
```

### Step 3: Run Training

```bash
python main.py --config config/default.yaml
```

The script will:
1. Download the translation dataset from HuggingFace
2. Build BPE vocabularies (saved to `./vocabularies/`)
3. Initialize your model
4. Train with validation
5. Save checkpoints to `./checkpoints/`
6. Log metrics to TensorBoard

### Step 4: Monitor Training

Open TensorBoard to visualize training progress:

```bash
tensorboard --logdir logs
```

Then open http://localhost:6006 in your browser.

## Using Your Trained Model

### Interactive Translation

```bash
python translate.py --checkpoint checkpoints/best.pt
```

This will start an interactive session where you can type text and get translations.

### Single Translation

```bash
python translate.py --checkpoint checkpoints/best.pt --text "Guten Tag"
```

## Project Structure

```
transformer/
├── data/
│   ├── dataset.py       # HuggingFace dataset loading
│   └── vocabulary.py    # BPE tokenization and vocab
├── model/
│   └── transformer.py   # YOUR MODEL GOES HERE! ✏️
├── training/
│   ├── trainer.py       # Training loop
│   └── utils.py         # Loss, scheduler, metrics
├── config/
│   └── default.yaml     # Configuration
├── main.py              # Training script
├── translate.py         # Inference script
└── README.md
```

## Dataset Options

The repository supports various translation datasets from HuggingFace:

### WMT Datasets (Competition-grade)
- `wmt14`: WMT 2014 - Large, high-quality
- `wmt16`: WMT 2016 - Similar to WMT14

Language pairs: `de-en`, `fr-en`, `cs-en`, `ru-en`, etc.

### OPUS Datasets (Multi-lingual)
- `opus100`: 100 language pairs
- `opus_books`: Book translations

For OPUS-100, use language codes like: `deen`, `fren`, `esen` (no hyphen)

### Small Dataset for Testing

If you want to test quickly with a smaller dataset:

```yaml
data:
  dataset_name: 'opus_books'
  language_pair: 'en-fr'
  max_samples: 10000  # Limit to 10k samples
```

## Training Tips

1. **Start Small**: Begin with a smaller model to verify your implementation:
   ```yaml
   model:
     d_model: 256
     nhead: 4
     num_encoder_layers: 3
     num_decoder_layers: 3
   ```

2. **Use GPU**: Training will be much faster on GPU. The code automatically detects CUDA/MPS.

3. **Gradient Accumulation**: If you run out of memory, reduce batch_size and increase gradient accumulation (you'll need to implement this).

4. **Resume Training**: You can resume from a checkpoint:
   ```bash
   python main.py --config config/default.yaml --resume checkpoints/latest.pt
   ```

5. **Validation BLEU**: BLEU score is calculated every 5 epochs by default (configurable in `bleu_every`).

## Troubleshooting

### "Model not implemented" error
- You need to implement the model in `model/transformer.py`
- Remove the `raise NotImplementedError()` lines after implementing

### Out of memory
- Reduce `batch_size` in config
- Reduce `d_model` or number of layers
- Reduce `max_length`

### Dataset download is slow
- First download will be slow, but datasets are cached
- Cache location: `~/.cache/translation_datasets/`

### No GPU detected
- Check with: `python -c "import torch; print(torch.cuda.is_available())"`
- Install PyTorch with CUDA from: https://pytorch.org/

## Next Steps

After implementing your model:

1. Train on a small dataset to verify everything works
2. Experiment with different hyperparameters
3. Try different datasets and language pairs
4. Implement beam search for better inference
5. Add more advanced features (mixed precision, gradient accumulation, etc.)

Good luck with your implementation! 🚀

