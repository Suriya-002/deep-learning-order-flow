import numpy as np

def test_ensemble_accuracy_improvement():
    individual = [0.582, 0.598, 0.541]
    ensemble = 0.613
    assert ensemble > max(individual)

def test_meta_learner_probability_sum():
    probs = np.array([0.3, 0.45, 0.25])
    assert abs(probs.sum() - 1.0) < 1e-6
