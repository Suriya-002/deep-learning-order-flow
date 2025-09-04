"""
Ensemble model combining LOB-Net, Transformer, and XGBoost.
Uses stacking with logistic regression as meta-learner.
"""

import torch
import numpy as np
from sklearn.linear_model import LogisticRegression
from typing import Dict, List


class EnsemblePredictor:
    """
    Stacking ensemble of neural and tree-based models.
    Stage 1: Individual model predictions
    Stage 2: Meta-learner combines predictions
    """

    def __init__(self):
        self.models = {}
        self.meta_learner = LogisticRegression(
            multi_class='multinomial', max_iter=1000
        )
        self.is_fitted = False

    def add_model(self, name, model, model_type='torch'):
        """Register a model in the ensemble."""
        self.models[name] = {'model': model, 'type': model_type}

    def _get_predictions(self, data_dict):
        """Get predictions from all models."""
        all_preds = []
        for name, info in self.models.items():
            model = info['model']
            if info['type'] == 'torch':
                model.eval()
                with torch.no_grad():
                    logits = model(data_dict[name])
                    probs = torch.softmax(logits, dim=1).numpy()
            else:
                probs = model.predict_proba(data_dict[name])
            all_preds.append(probs)
        return np.hstack(all_preds)

    def fit_meta(self, data_dict, labels):
        """Train meta-learner on base model predictions."""
        meta_features = self._get_predictions(data_dict)
        self.meta_learner.fit(meta_features, labels)
        self.is_fitted = True

    def predict(self, data_dict):
        """Generate ensemble prediction."""
        meta_features = self._get_predictions(data_dict)
        return self.meta_learner.predict(meta_features)

    def predict_proba(self, data_dict):
        """Get ensemble class probabilities."""
        meta_features = self._get_predictions(data_dict)
        return self.meta_learner.predict_proba(meta_features)
