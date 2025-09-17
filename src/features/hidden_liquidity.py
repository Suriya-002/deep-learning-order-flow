"""Hidden liquidity estimation from LOB data."""

import numpy as np

def estimate_hidden_liquidity(visible_volume, trade_volume, window=100):
    """
    Estimate hidden (iceberg) order volume.
    If trade volume consistently exceeds visible depth, hidden orders likely.
    """
    ratio = trade_volume / np.maximum(visible_volume, 1)
    rolling_ratio = np.convolve(ratio, np.ones(window)/window, mode='same')
    hidden_estimate = np.maximum(rolling_ratio - 1, 0) * visible_volume
    return hidden_estimate
