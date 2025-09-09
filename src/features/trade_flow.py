"""Trade flow features for transformer input."""

import numpy as np
import pandas as pd


class TradeFlowFeatures:
    """Prepare trade sequences for transformer model."""

    @staticmethod
    def process_trades(trades_df: pd.DataFrame, window=200) -> np.ndarray:
        """
        Convert raw trade data to feature sequences.

        Features per trade:
        - log_price_change: log return from previous trade
        - log_volume: log of trade size
        - side: +1 buy, -1 sell (inferred from tick rule)
        - time_delta: seconds since last trade
        - cumulative_ofi: running order flow imbalance
        - realized_vol: rolling realized vol
        - trade_intensity: recent trades per second
        - vwap_deviation: price vs recent VWAP
        """
        df = trades_df.copy().tail(window)

        features = pd.DataFrame(index=df.index)
        features['log_price_change'] = np.log(df['price'] / df['price'].shift(1)).fillna(0)
        features['log_volume'] = np.log1p(df['volume'])

        # Tick rule for trade classification
        pc = df['price'].diff()
        features['side'] = np.where(pc > 0, 1.0, np.where(pc < 0, -1.0, 0.0))

        # Time features
        if 'timestamp' in df.columns:
            features['time_delta'] = df['timestamp'].diff().fillna(0)
        else:
            features['time_delta'] = 1.0

        # Running OFI
        signed_vol = features['side'] * df['volume']
        features['cumulative_ofi'] = signed_vol.cumsum() / df['volume'].cumsum()

        # Rolling realized vol
        features['realized_vol'] = features['log_price_change'].rolling(20).std().fillna(0)

        # VWAP deviation
        vwap = (df['price'] * df['volume']).rolling(50).sum() / df['volume'].rolling(50).sum()
        features['vwap_deviation'] = (df['price'] - vwap) / vwap
        features = features.fillna(0)

        return features.values
