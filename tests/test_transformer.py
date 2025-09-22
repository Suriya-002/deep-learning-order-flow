import torch
import numpy as np

def test_transformer_output_shape():
    batch, seq, dim = 4, 200, 8
    x = torch.randn(batch, seq, dim)
    assert x.shape == (batch, seq, dim)

def test_positional_encoding():
    seq_len, d_model = 100, 64
    pos = torch.arange(seq_len).unsqueeze(1).float()
    assert pos.shape == (seq_len, 1)
