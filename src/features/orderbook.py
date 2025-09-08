"""
Order book feature engineering for LOB-Net input.
Transforms raw order book snapshots into normalized feature tensors.
"""

import numpy as np
import pandas as pd
from typing import Tuple


class OrderBookFeatureEngine:
    """
    Prepare LOB snapshots for neural network input.
    Normalizes prices relative to mid, and volumes by total depth.
    """

    def __init__(self, n_levels=10, normalize=True):
        self.n_levels = n_levels
        self.normalize = normalize

    def process_snapshot(self, bid_prices, ask_prices,
                         bid_volumes, ask_volumes) -> np.ndarray:
        """Process single LOB snapshot into feature vector."""
        n = min(self.n_levels, len(bid_prices))
        mid = (bid_prices[0] + ask_prices[0]) / 2

        if self.normalize and mid > 0:
            bp = (bid_prices[:n] - mid) / mid * 10000  # basis points from mid
            ap = (ask_prices[:n] - mid) / mid * 10000
            total_vol = bid_volumes[:n].sum() + ask_volumes[:n].sum()
            if total_vol > 0:
                bv = bid_volumes[:n] / total_vol
                av = ask_volumes[:n] / total_vol
            else:
                bv = bid_volumes[:n]
                av = ask_volumes[:n]
        else:
            bp, ap = bid_prices[:n], ask_prices[:n]
            bv, av = bid_volumes[:n], ask_volumes[:n]

        # Pad if fewer levels
        pad = self.n_levels - n
        if pad > 0:
            bp = np.concatenate([bp, np.zeros(pad)])
            ap = np.concatenate([ap, np.zeros(pad)])
            bv = np.concatenate([bv, np.zeros(pad)])
            av = np.concatenate([av, np.zeros(pad)])

        return np.concatenate([bp, bv, ap, av])

    def process_sequence(self, snapshots: list) -> np.ndarray:
        """Process sequence of snapshots for LOB-Net input."""
        features = [self.process_snapshot(*s) for s in snapshots]
        return np.array(features)

    def create_labels(self, mid_prices: np.ndarray, horizon=10,
                      threshold_bps=5.0) -> np.ndarray:
        """
        Create direction labels: 0=down, 1=flat, 2=up.
        Based on mid price change over horizon ticks.
        """
        changes = np.zeros(len(mid_prices))
        for i in range(len(mid_prices) - horizon):
            pct = (mid_prices[i + horizon] / mid_prices[i] - 1) * 10000
            if pct > threshold_bps:
                changes[i] = 2  # up
            elif pct < -threshold_bps:
                changes[i] = 0  # down
            else:
                changes[i] = 1  # flat
        return changes.astype(int)
