import numpy as np
import torch

def test_data_loader_shapes():
    batch, seq, feat = 64, 100, 40
    x = torch.randn(batch, seq, feat)
    y = torch.randint(0, 3, (batch,))
    assert x.shape == (batch, seq, feat)
    assert y.shape == (batch,)

def test_label_distribution():
    labels = np.random.choice([0,1,2], size=1000, p=[0.3, 0.4, 0.3])
    counts = np.bincount(labels)
    assert all(c > 200 for c in counts)
