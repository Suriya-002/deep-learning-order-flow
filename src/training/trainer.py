"""Training utilities: loops, early stopping, learning rate scheduling."""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Optional
import time


class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience=10, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


class Trainer:
    """Generic training loop for PyTorch models."""

    def __init__(self, model, optimizer, criterion, device='cpu',
                 scheduler=None, early_stopping=None):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.scheduler = scheduler
        self.early_stopping = early_stopping
        self.history = {'train_loss': [], 'val_loss': [], 'val_acc': []}

    def train_epoch(self, dataloader):
        self.model.train()
        total_loss, n_batches = 0.0, 0
        for X, y in dataloader:
            X, y = X.to(self.device), y.to(self.device)
            self.optimizer.zero_grad()
            output = self.model(X)
            loss = self.criterion(output, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        return total_loss / n_batches

    def evaluate(self, dataloader):
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for X, y in dataloader:
                X, y = X.to(self.device), y.to(self.device)
                output = self.model(X)
                loss = self.criterion(output, y)
                total_loss += loss.item()
                preds = output.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        return total_loss / max(len(dataloader), 1), correct / max(total, 1)

    def train(self, train_loader, val_loader, n_epochs=100):
        for epoch in range(n_epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss, val_acc = self.evaluate(val_loader)

            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            if self.scheduler:
                self.scheduler.step(val_loss)

            if self.early_stopping:
                self.early_stopping(val_loss)
                if self.early_stopping.should_stop:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}: train={train_loss:.4f} val={val_loss:.4f} acc={val_acc:.3f}")

        return self.history
