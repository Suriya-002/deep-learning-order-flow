"""Price impact model estimation."""

import numpy as np
import pandas as pd


class PriceImpactModel:
    """
    Estimate permanent and temporary price impact.
    Almgren-Chriss framework: impact = eta * sigma * (v/V)^0.5
    """

    @staticmethod
    def estimate_impact(trades_df, price_col='price', vol_col='volume', window=500):
        returns = trades_df[price_col].pct_change()
        signed_vol = np.sign(returns) * np.sqrt(trades_df[vol_col])

        impacts = pd.Series(index=trades_df.index, dtype=float)
        for i in range(window, len(trades_df)):
            y = returns.iloc[i-window:i].values
            x = signed_vol.iloc[i-window:i].values
            x_c = np.column_stack([np.ones(window), x])
            try:
                beta = np.linalg.lstsq(x_c, y, rcond=None)[0]
                impacts.iloc[i] = beta[1]
            except:
                pass
        return impacts

    @staticmethod
    def temporary_impact(volume, avg_daily_volume, sigma, eta=0.1):
        participation = volume / avg_daily_volume
        return eta * sigma * np.sqrt(participation)
