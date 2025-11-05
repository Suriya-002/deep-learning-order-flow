"""Backtesting framework for order flow predictions."""

import numpy as np
import pandas as pd


class OrderFlowBacktester:
    """Backtest directional predictions with realistic execution."""

    def __init__(self, tc_bps=2.0, max_position=1.0):
        self.tc_bps = tc_bps
        self.max_position = max_position

    def run(self, predictions, mid_prices, timestamps=None):
        n = len(predictions)
        positions = np.where(predictions == 2, 1, np.where(predictions == 0, -1, 0))
        returns = np.diff(mid_prices) / mid_prices[:-1]

        pnl = positions[:-1] * returns
        tc = np.abs(np.diff(positions, prepend=0))[:-1] * self.tc_bps / 10000
        net_pnl = pnl - tc

        cumulative = np.cumprod(1 + net_pnl)
        peak = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - peak) / peak

        return {
            'total_return': cumulative[-1] - 1,
            'sharpe': net_pnl.mean() / net_pnl.std() * np.sqrt(252*390) if net_pnl.std() > 0 else 0,
            'max_drawdown': drawdown.min(),
            'win_rate': (net_pnl > 0).sum() / (net_pnl != 0).sum() if (net_pnl != 0).sum() > 0 else 0,
            'n_trades': np.abs(np.diff(positions)).sum(),
            'cumulative_pnl': cumulative
        }
