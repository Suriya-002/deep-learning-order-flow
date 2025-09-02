"""
LOB-Net: Temporal CNN for limit order book prediction.

Architecture:
- Conv1D projection layer
- Inception modules for multi-scale temporal patterns
- Bidirectional LSTM for sequential dependencies
- FC head for classification (up/down/flat)

Input: (batch, seq_len, 4*n_levels) - bid/ask price/volume at each level
Output: (batch, n_classes) - probability of price direction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class InceptionModule(nn.Module):
    """Multi-scale temporal convolution block."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        mid = out_channels // 4

        self.branch_1x1 = nn.Conv1d(in_channels, mid, kernel_size=1)

        self.branch_3x3 = nn.Sequential(
            nn.Conv1d(in_channels, mid, kernel_size=1),
            nn.Conv1d(mid, mid, kernel_size=3, padding=1)
        )

        self.branch_5x5 = nn.Sequential(
            nn.Conv1d(in_channels, mid, kernel_size=1),
            nn.Conv1d(mid, mid, kernel_size=5, padding=2)
        )

        self.branch_pool = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, mid, kernel_size=1)
        )

        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        b1 = self.branch_1x1(x)
        b3 = self.branch_3x3(x)
        b5 = self.branch_5x5(x)
        bp = self.branch_pool(x)
        out = torch.cat([b1, b3, b5, bp], dim=1)
        return F.relu(self.bn(out))


class LOBNet(nn.Module):
    """
    Limit Order Book Network.
    Processes LOB snapshots through inception modules
    then captures temporal dynamics with bidirectional LSTM.
    """

    def __init__(self, n_levels=10, seq_len=100, hidden_dim=64,
                 n_classes=3, dropout=0.2):
        super().__init__()
        in_features = 4 * n_levels  # bid_price, bid_vol, ask_price, ask_vol

        # Projection
        self.conv1 = nn.Conv1d(in_features, hidden_dim, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(hidden_dim)

        # Multi-scale feature extraction
        self.inception1 = InceptionModule(hidden_dim, hidden_dim)
        self.inception2 = InceptionModule(hidden_dim, hidden_dim)
        self.inception3 = InceptionModule(hidden_dim, hidden_dim)

        # Temporal modeling
        self.lstm = nn.LSTM(
            hidden_dim, hidden_dim // 2, num_layers=2,
            batch_first=True, dropout=dropout, bidirectional=True
        )

        # Attention pooling
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.Tanh(),
            nn.Linear(hidden_dim // 4, 1)
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, n_classes)
        )

    def forward(self, x):
        # x: (batch, seq_len, features)
        x = x.permute(0, 2, 1)  # (batch, features, seq_len)

        x = F.relu(self.bn1(self.conv1(x)))
        x = self.inception1(x)
        x = self.inception2(x)
        x = self.inception3(x)

        x = x.permute(0, 2, 1)  # (batch, seq_len, hidden)
        x, _ = self.lstm(x)

        # Attention pooling
        attn_weights = F.softmax(self.attention(x).squeeze(-1), dim=1)
        x = torch.bmm(attn_weights.unsqueeze(1), x).squeeze(1)

        return self.classifier(x)
