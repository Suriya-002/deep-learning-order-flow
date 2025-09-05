"""
Microstructure feature engineering from order book and trade data.

Implements key market microstructure measures used in
high-frequency trading and academic research.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional


class MicrostructureFeatures:
    """
    Compute microstructure features from raw LOB and trade data.
    All features are designed to be predictive of short-term price moves.
    """

    @staticmethod
    def order_flow_imbalance(bid_volumes, ask_volumes, n_levels=5, decay=0.5):
        """
        Weighted order flow imbalance across LOB levels.
        Exponential decay weighting: deeper levels matter less.

        OFI = sum(w_i * (bid_vol_i - ask_vol_i)) / sum(w_i * (bid_vol_i + ask_vol_i))
        """
        weights = np.exp(-decay * np.arange(n_levels))
        weights /= weights.sum()

        bv = bid_volumes[:n_levels]
        av = ask_volumes[:n_levels]

        weighted_bid = np.sum(bv * weights)
        weighted_ask = np.sum(av * weights)
        total = weighted_bid + weighted_ask

        if total == 0:
            return 0.0
        return (weighted_bid - weighted_ask) / total

    @staticmethod
    def vpin(trades: pd.DataFrame, bucket_size: int = 50,
             window: int = 50) -> pd.Series:
        """
        Volume-synchronized Probability of Informed Trading.

        Classifies trades as buy/sell using tick rule,
        then measures imbalance in volume buckets.
        """
        price_change = trades['price'].diff()
        buy_vol = trades['volume'].where(price_change > 0, 0).fillna(0)
        sell_vol = trades['volume'].where(price_change < 0, 0).fillna(0)

        # Split neutral volume equally
        neutral = (price_change == 0)
        buy_vol = buy_vol + trades['volume'].where(neutral, 0).fillna(0) * 0.5
        sell_vol = sell_vol + trades['volume'].where(neutral, 0).fillna(0) * 0.5

        total = trades['volume'].rolling(window).sum()
        imbalance = (buy_vol.rolling(window).sum() -
                     sell_vol.rolling(window).sum()).abs()

        return imbalance / total

    @staticmethod
    def kyle_lambda(returns: pd.Series, volume: pd.Series,
                    window: int = 100) -> pd.Series:
        """
        Kyle's lambda: price impact per unit of signed volume.
        lambda = Cov(dP, sign(V)*sqrt(|V|)) / Var(sign(V)*sqrt(|V|))
        Higher lambda = less liquid market.
        """
        signed_sqrt_vol = np.sign(returns) * np.sqrt(volume.abs())

        lambdas = pd.Series(index=returns.index, dtype=float)
        for i in range(window, len(returns)):
            y = returns.iloc[i - window:i].values
            x = signed_sqrt_vol.iloc[i - window:i].values
            x_with_const = np.column_stack([np.ones(window), x])
            try:
                beta = np.linalg.lstsq(x_with_const, y, rcond=None)[0]
                lambdas.iloc[i] = beta[1]
            except Exception:
                pass

        return lambdas

    @staticmethod
    def weighted_mid_price(bid_prices, ask_prices, bid_volumes, ask_volumes,
                           n_levels=3):
        """
        Volume-weighted mid price using top n levels.
        More accurate than simple mid when book is asymmetric.
        """
        bp = bid_prices[:n_levels]
        ap = ask_prices[:n_levels]
        bv = bid_volumes[:n_levels]
        av = ask_volumes[:n_levels]

        total = bv.sum() + av.sum()
        if total == 0:
            return (bp[0] + ap[0]) / 2

        # Weight bid prices by ask volume and vice versa
        return (np.sum(bp * av) + np.sum(ap * bv)) / total

    @staticmethod
    def spread_features(bid_prices, ask_prices, n_levels=5) -> Dict:
        """Compute spread-related features at multiple levels."""
        features = {}
        for i in range(min(n_levels, len(bid_prices))):
            spread = ask_prices[i] - bid_prices[i]
            mid = (ask_prices[i] + bid_prices[i]) / 2
            features[f'spread_l{i+1}'] = spread
            features[f'spread_bps_l{i+1}'] = spread / mid * 10000 if mid > 0 else 0
        return features

    @staticmethod
    def depth_profile(bid_volumes, ask_volumes, n_levels=10) -> Dict:
        """Compute cumulative depth profile and imbalance."""
        features = {}
        cum_bid = np.cumsum(bid_volumes[:n_levels])
        cum_ask = np.cumsum(ask_volumes[:n_levels])

        for i in range(min(n_levels, len(bid_volumes))):
            total = cum_bid[i] + cum_ask[i]
            features[f'depth_imbalance_l{i+1}'] = (
                (cum_bid[i] - cum_ask[i]) / total if total > 0 else 0
            )

        features['total_bid_depth'] = float(cum_bid[-1]) if len(cum_bid) > 0 else 0
        features['total_ask_depth'] = float(cum_ask[-1]) if len(cum_ask) > 0 else 0
        return features

    @staticmethod
    def trade_intensity(timestamps, window_seconds=60):
        """Compute trade arrival rate (trades per second)."""
        if len(timestamps) < 2:
            return 0.0
        time_diffs = np.diff(timestamps)
        recent = time_diffs[-window_seconds:] if len(time_diffs) > window_seconds else time_diffs
        avg_gap = np.mean(recent)
        return 1.0 / avg_gap if avg_gap > 0 else 0.0
