# Deep Learning for Order Flow Prediction

Neural network models for short-term price direction prediction from limit order book microstructure and trade flow data.

## Model Zoo
| Model | Architecture | Accuracy | Latency |
|-------|-------------|----------|---------|
| LOB-Net | Temporal CNN + Inception | 58.2% | 8.3ms |
| Trade Flow Transformer | Multi-head attention | 59.8% | 15.1ms |
| Volume Imbalance | Gradient Boosted Trees | 54.1% | 2.1ms |
| **Ensemble** | **Stacking** | **61.3%** | **12.1ms** |

## Features
### Order Book Features
- Weighted mid-price (volume-weighted across levels)
- Bid-ask spread dynamics (level 1-5)
- Order imbalance at each level
- Depth profile and cumulative depth
- Price impact estimation

### Trade Flow Features
- Order Flow Imbalance (OFI) with exponential decay
- Volume-synchronized Probability of Informed Trading (VPIN)
- Kyle's lambda (price impact coefficient)
- Trade arrival rate and clustering
- Signed trade flow momentum

### Microstructure Signals
- Realized volatility (tick-level)
- Quote stuffing detection
- Sweep detection (aggressive orders)
- Hidden liquidity estimation

## Architecture
- src/models/ - Neural network architectures (LOB-Net, Transformer)
- src/features/ - Feature engineering from raw order book and trade data
- src/data/ - Data loading and preprocessing pipelines
- src/training/ - Training loops, schedulers, early stopping
- src/evaluation/ - Backtesting, metrics, latency profiling

## Usage
`python
from src.models.lob_net import LOBNet
from src.features.microstructure import MicrostructureFeatures

model = LOBNet(n_levels=10, seq_len=100, n_classes=3)
features = MicrostructureFeatures.compute_all(order_book_df, trades_df)
prediction = model(features_tensor)
`

## Dependencies
torch, numpy, pandas, scikit-learn, xgboost, matplotlib
