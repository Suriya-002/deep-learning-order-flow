"""Learning rate finder for optimal LR selection."""

import torch
import numpy as np
from typing import Tuple


class LRFinder:
    """
    Leslie Smith's learning rate range test.
    Exponentially increase LR and track loss to find optimal range.
    """

    def __init__(self, model, optimizer, criterion, device='cpu'):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device

    def find(self, train_loader, start_lr=1e-7, end_lr=10, n_steps=100):
        lrs, losses = [], []
        lr_mult = (end_lr / start_lr) ** (1 / n_steps)
        lr = start_lr

        self.model.train()
        for i, (X, y) in enumerate(train_loader):
            if i >= n_steps:
                break
            for pg in self.optimizer.param_groups:
                pg['lr'] = lr

            X, y = X.to(self.device), y.to(self.device)
            self.optimizer.zero_grad()
            output = self.model(X)
            loss = self.criterion(output, y)
            loss.backward()
            self.optimizer.step()

            lrs.append(lr)
            losses.append(loss.item())
            lr *= lr_mult

        return lrs, losses

    @staticmethod
    def suggest_lr(lrs, losses):
        """Suggest LR at steepest loss decline."""
        smoothed = np.convolve(losses, np.ones(5)/5, mode='valid')
        gradients = np.diff(smoothed)
        best_idx = np.argmin(gradients)
        return lrs[best_idx + 2]
