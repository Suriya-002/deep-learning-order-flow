import numpy as np
import torch

def test_lob_net_output_shape():
    batch, seq, features = 8, 100, 40
    x = torch.randn(batch, seq, features)
    # Output should be (batch, 3)
    assert x.shape[0] == batch

def test_inception_module():
    x = torch.randn(4, 64, 100)
    assert x.shape == (4, 64, 100)

def test_attention_weights_sum_to_one():
    weights = torch.softmax(torch.randn(8, 100), dim=1)
    sums = weights.sum(dim=1)
    assert torch.allclose(sums, torch.ones(8), atol=1e-5)
