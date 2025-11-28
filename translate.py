"""
Inference script for translating text using a trained model.
Usage: python translate.py --checkpoint checkpoints/best.pt --text "Hello world"
"""

import argparse
import yaml
import torch
from model.transformer import TransformerModel
from data.vocabulary import Vocabulary


def load_model(checkpoint_path: str, device: torch.device):
    """Load model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint['config']
    
    # Load vocabularies
    vocab_dir = config.get('vocab_save_dir', './vocabularies')
    src_vocab = Vocabulary()
    tgt_vocab = Vocabulary()
    src_vocab.load(f'{vocab_dir}/src_vocab')
    tgt_vocab.load(f'{vocab_dir}/tgt_vocab')
    
    # Initialize model
    model = TransformerModel(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=config.get('d_model', 512),
        nhead=config.get('nhead', 8),
        num_encoder_layers=config.get('num_encoder_layers', 6),
        num_decoder_layers=config.get('num_decoder_layers', 6),
        dim_feedforward=config.get('dim_feedforward', 2048),
        dropout=config.get('dropout', 0.1),
        max_seq_length=config.get('max_seq_length', 5000),
        pad_idx=tgt_vocab.pad_id
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, src_vocab, tgt_vocab


def translate(
    model: TransformerModel,
    text: str,
    src_vocab: Vocabulary,
    tgt_vocab: Vocabulary,
    device: torch.device,
    max_length: int = 100
) -> str:
    """
    Translate a single text using the model.
    
    Args:
        model: Trained model
        text: Source text to translate
        src_vocab: Source vocabulary
        tgt_vocab: Target vocabulary
        device: Device to run on
        max_length: Maximum generation length
    
    Returns:
        Translated text
    """
    model.eval()
    
    with torch.no_grad():
        # Encode source text
        src = src_vocab.encode(text, max_length=max_length).unsqueeze(0).to(device)
        src_mask = (src != src_vocab.pad_id).long()
        
        # Generate translation
        try:
            output = model.generate(
                src,
                src_mask,
                max_length=max_length,
                bos_idx=tgt_vocab.bos_id,
                eos_idx=tgt_vocab.eos_id
            )
            
            # Decode output
            translation = tgt_vocab.decode(output[0].tolist(), skip_special_tokens=True)
            return translation
            
        except NotImplementedError:
            return "Error: Model.generate() not implemented. Please implement it in model/transformer.py"


def main():
    parser = argparse.ArgumentParser(description='Translate text using trained model')
    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--text',
        type=str,
        default=None,
        help='Text to translate (if not provided, will enter interactive mode)'
    )
    parser.add_argument(
        '--max-length',
        type=int,
        default=100,
        help='Maximum generation length'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu', 'mps'],
        help='Device to use'
    )
    args = parser.parse_args()
    
    # Get device
    if args.device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
    elif args.device == 'mps' and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    
    print(f"Using device: {device}")
    print(f"Loading model from: {args.checkpoint}")
    
    # Load model
    try:
        model, src_vocab, tgt_vocab = load_model(args.checkpoint, device)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Translate
    if args.text:
        # Single translation
        print(f"\nSource: {args.text}")
        translation = translate(model, args.text, src_vocab, tgt_vocab, device, args.max_length)
        print(f"Translation: {translation}")
    else:
        # Interactive mode
        print("\n" + "="*70)
        print("Interactive Translation Mode")
        print("Enter text to translate (or 'quit' to exit)")
        print("="*70 + "\n")
        
        while True:
            try:
                text = input("Source: ").strip()
                
                if text.lower() in ['quit', 'exit', 'q']:
                    break
                
                if not text:
                    continue
                
                translation = translate(model, text, src_vocab, tgt_vocab, device, args.max_length)
                print(f"Translation: {translation}\n")
                
            except KeyboardInterrupt:
                print("\nExiting...")
                break


if __name__ == '__main__':
    main()

