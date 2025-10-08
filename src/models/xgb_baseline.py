"""XGBoost baseline model for volume imbalance prediction."""

import numpy as np
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit


class XGBBaseline:
    """Gradient boosted trees baseline using hand-crafted features."""

    def __init__(self, n_estimators=500, max_depth=6, learning_rate=0.05):
        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, objective='multi:softprob',
            num_class=3, tree_method='hist', eval_metric='mlogloss',
            use_label_encoder=False
        )

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        eval_set = [(X_val, y_val)] if X_val is not None else None
        self.model.fit(X_train, y_train, eval_set=eval_set,
                       verbose=False)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def feature_importance(self):
        return self.model.feature_importances_

    def cross_validate(self, X, y, n_splits=5):
        tscv = TimeSeriesSplit(n_splits=n_splits)
        scores = []
        for train_idx, val_idx in tscv.split(X):
            self.fit(X[train_idx], y[train_idx])
            preds = self.predict(X[val_idx])
            acc = (preds == y[val_idx]).mean()
            scores.append(acc)
        return np.mean(scores), np.std(scores)
