"""Attention visualization for interpretability."""

import numpy as np
import matplotlib.pyplot as plt


def plot_attention_weights(weights, timestamps=None, title='Attention Weights'):
    fig, ax = plt.subplots(figsize=(14, 3))
    ax.bar(range(len(weights)), weights, alpha=0.7, color='steelblue')
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Attention Weight')
    ax.set_title(title)
    plt.tight_layout()
    return fig


def plot_feature_importance(importances, feature_names, top_k=15):
    idx = np.argsort(importances)[-top_k:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(range(len(idx)), importances[idx], color='steelblue')
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels([feature_names[i] for i in idx])
    ax.set_title(f'Top {top_k} Feature Importances')
    plt.tight_layout()
    return fig
