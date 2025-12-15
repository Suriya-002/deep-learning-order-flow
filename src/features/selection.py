"""Feature selection using mutual information."""

import numpy as np
from sklearn.feature_selection import mutual_info_classif


class FeatureSelector:
    """Select most predictive features using MI scoring."""

    @staticmethod
    def rank_features(X, y, feature_names, top_k=20):
        mi_scores = mutual_info_classif(X, y, random_state=42)
        ranking = sorted(zip(feature_names, mi_scores), key=lambda x: -x[1])
        return ranking[:top_k]

    @staticmethod
    def remove_redundant(X, feature_names, corr_threshold=0.95):
        corr = np.corrcoef(X.T)
        to_drop = set()
        for i in range(len(feature_names)):
            for j in range(i+1, len(feature_names)):
                if abs(corr[i, j]) > corr_threshold:
                    to_drop.add(j)
        keep = [i for i in range(len(feature_names)) if i not in to_drop]
        return X[:, keep], [feature_names[i] for i in keep]
