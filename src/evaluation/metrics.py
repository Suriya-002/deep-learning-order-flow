"""Model evaluation: metrics, confusion matrix, latency profiling."""

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import time
from typing import Dict


class ModelEvaluator:
    """Evaluate model performance with trading-relevant metrics."""

    @staticmethod
    def classification_metrics(y_true, y_pred, class_names=None):
        if class_names is None:
            class_names = ['down', 'flat', 'up']
        report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
        cm = confusion_matrix(y_true, y_pred)
        return {'report': report, 'confusion_matrix': cm,
                'accuracy': report['accuracy']}

    @staticmethod
    def directional_accuracy(y_true, y_pred):
        """Accuracy on directional predictions only (ignore flat)."""
        mask = (y_true != 1) & (y_pred != 1)
        if mask.sum() == 0:
            return 0.0
        return (y_true[mask] == y_pred[mask]).mean()

    @staticmethod
    def measure_latency(model, sample_input, n_runs=100):
        """Measure inference latency in milliseconds."""
        import torch
        model.eval()
        times = []
        with torch.no_grad():
            for _ in range(n_runs):
                start = time.perf_counter()
                _ = model(sample_input)
                end = time.perf_counter()
                times.append((end - start) * 1000)
        return {
            'mean_ms': np.mean(times), 'std_ms': np.std(times),
            'p50_ms': np.percentile(times, 50),
            'p99_ms': np.percentile(times, 99)
        }

    @staticmethod
    def pnl_from_predictions(y_pred, actual_returns, transaction_cost_bps=2.0):
        """Simulate PnL from directional predictions."""
        positions = np.where(y_pred == 2, 1, np.where(y_pred == 0, -1, 0))
        tc = transaction_cost_bps / 10000
        gross = positions * actual_returns
        costs = np.abs(np.diff(positions, prepend=0)) * tc
        net = gross - costs
        return {'total_return': net.sum(), 'sharpe': net.mean() / net.std() * np.sqrt(252 * 390) if net.std() > 0 else 0,
                'win_rate': (net > 0).sum() / (net != 0).sum() if (net != 0).sum() > 0 else 0}
