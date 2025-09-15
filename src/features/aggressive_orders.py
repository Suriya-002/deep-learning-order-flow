"""Sweep and quote stuffing detection."""

import numpy as np
import pandas as pd


class AggressiveOrderDetector:
    """Detect aggressive trading patterns in order flow."""

    @staticmethod
    def detect_sweeps(trades_df, volume_threshold=3.0, time_window=5):
        """Detect sweep orders (large volume in short time)."""
        vol_ma = trades_df['volume'].rolling(50).mean()
        is_large = trades_df['volume'] > volume_threshold * vol_ma
        return is_large.astype(int)

    @staticmethod
    def detect_quote_stuffing(timestamps, quotes_per_second_threshold=100):
        """Flag periods of abnormal quote activity."""
        if len(timestamps) < 2:
            return np.zeros(len(timestamps))
        diffs = np.diff(timestamps)
        rate = 1.0 / np.maximum(diffs, 1e-6)
        flags = np.zeros(len(timestamps))
        flags[1:] = (rate > quotes_per_second_threshold).astype(float)
        return flags
