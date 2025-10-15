"""Model checkpointing and experiment tracking."""

import torch
import json
import os
from datetime import datetime


class ExperimentTracker:
    """Track experiments with metrics and model checkpoints."""

    def __init__(self, experiment_name, save_dir='models'):
        self.name = experiment_name
        self.save_dir = save_dir
        self.metrics = []
        os.makedirs(save_dir, exist_ok=True)

    def log(self, epoch, train_loss, val_loss, val_acc, **kwargs):
        entry = {
            'epoch': epoch, 'train_loss': train_loss,
            'val_loss': val_loss, 'val_acc': val_acc,
            'timestamp': datetime.now().isoformat(), **kwargs
        }
        self.metrics.append(entry)

    def save_checkpoint(self, model, optimizer, epoch, val_loss):
        path = os.path.join(self.save_dir, f'{self.name}_best.pt')
        torch.save({
            'epoch': epoch, 'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss
        }, path)

    def save_metrics(self):
        path = os.path.join(self.save_dir, f'{self.name}_metrics.json')
        with open(path, 'w') as f:
            json.dump(self.metrics, f, indent=2)
