"""Mixup and label smoothing for regularization."""

import torch
import numpy as np


def mixup_data(x, y, alpha=0.2):
    """Mixup augmentation: blend random pairs of examples."""
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0))
    mixed_x = lam * x + (1 - lam) * x[idx]
    return mixed_x, y, y[idx], lam


class LabelSmoothingLoss(torch.nn.Module):
    """Cross-entropy with label smoothing."""

    def __init__(self, n_classes=3, smoothing=0.1):
        super().__init__()
        self.n_classes = n_classes
        self.smoothing = smoothing

    def forward(self, pred, target):
        log_probs = torch.nn.functional.log_softmax(pred, dim=1)
        with torch.no_grad():
            true_dist = torch.full_like(log_probs, self.smoothing / (self.n_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        return -(true_dist * log_probs).sum(dim=1).mean()
