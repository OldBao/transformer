"""
Transformer model implementation.
This file contains the skeleton structure - YOU NEED TO IMPLEMENT THE MODEL!

The model should use self-attention mechanisms for sequence-to-sequence translation.
"""

import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_seq_length: int, dropout: float = 0.1):
        super().__init__()

        self.d_model = d_model
        self.max_seq_length = max_seq_length
        self.dropout = nn.Dropout(dropout)

        self.pe = torch.zeros(max_seq_length, d_model)
        position = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        self.pe[:, 0::2] = torch.sin(position * div_term)
        self.pe[:, 1::2] = torch.cos(position * div_term)

    def forward(self, x):
        # x shape: (seq_len, batch, d_model)
        x = x + self.pe[:x.size(0), :].unsqueeze(1)
        return self.dropout(x)

class TransformerModel(nn.Module):
    def __init__(self, 
        src_vocab_size: int, 
        tgt_vocab_size: int, 
        d_model: int = 512, 
        nhead: int = 8, 
        num_encoder_layers: int = 6, 
        num_decoder_layers: int = 6, 
        dim_feedforward: int = 2048, 
        dropout: float = 0.1, 
        max_seq_length: int = 2048, 
        pad_idx: int = 0):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.pad_idx = pad_idx

        # 1. embedding layers
        self.src_emb = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_idx)
        self.tgt_emb = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_idx)

        # 2. positional encoding
        self.pos_enc = PositionalEncoding(d_model, max_seq_length, dropout)

        # 3. encoder
        self.encoder = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout),
            num_layers=num_encoder_layers
        )

        # 4. decoder
        self.decoder = nn.TransformerDecoder(
            decoder_layer=nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout),
            num_layers=num_decoder_layers
        )

        # 5. output projection
        self.output_proj = nn.Linear(d_model, tgt_vocab_size)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _create_mask(self, src, tgt, pad_idx):
        # src: [batch_size, src_len]
        # tgt: [batch_size, tgt_len]
        tgt_seq_len = tgt.shape[1]

        # 1. create look ahead mask for target sequence (causal mask)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_seq_len)
        tgt_mask = tgt_mask.to(src.device)

        # 2. create padding masks
        src_padding_mask = (src == pad_idx)
        tgt_padding_mask = (tgt == pad_idx)

        return tgt_mask, src_padding_mask, tgt_padding_mask

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        # Input: src [batch_size, src_len], tgt [batch_size, tgt_len]
        # Masks are passed from the training loop
        tgt_mask_attn, src_padding_mask, tgt_padding_mask = self._create_mask(src, tgt, self.pad_idx)

        # 1. embedding + scaling
        src_emb = self.src_emb(src) * math.sqrt(self.d_model)  # [batch, src_len, d_model]
        tgt_emb = self.tgt_emb(tgt) * math.sqrt(self.d_model)  # [batch, tgt_len, d_model]
        
        # 2. transpose to seq_first format: [seq_len, batch, d_model]
        src_emb = src_emb.transpose(0, 1)
        tgt_emb = tgt_emb.transpose(0, 1)
        
        # 3. positional encoding
        src_emb = self.pos_enc(src_emb)
        tgt_emb = self.pos_enc(tgt_emb)
        
        # 4. encoder
        memory = self.encoder(src_emb, src_key_padding_mask=src_padding_mask)
        
        # 5. decoder
        output = self.decoder(tgt_emb, memory, tgt_mask=tgt_mask_attn, 
                            memory_key_padding_mask=src_padding_mask,
                            tgt_key_padding_mask=tgt_padding_mask)
        
        # 6. transpose back to batch_first: [batch, seq_len, d_model]
        output = output.transpose(0, 1)
        
        # 7. output projection
        logits = self.output_proj(output)
        return logits


if __name__ == "__main__":
    model = TransformerModel(
        src_vocab_size=10000,
        tgt_vocab_size=10000,
        d_model=512,
        nhead=8,
        num_encoder_layers=6,
        num_decoder_layers=6,
        dim_feedforward=2048,
        dropout=0.1,
    )

    src_data = torch.randint(0, 10000, (2, 10))
    tgt_data = torch.randint(0, 10000, (2, 10))

    logits = model(src_data, tgt_data)
    print(f"input shape: {src_data.shape}, {tgt_data.shape}")
    print(f"output shape: {logits.shape}")

    # expected output shape: (2, 10, 10000)
    print(logits)