import numpy as np

def extract_features(X):
    features = []

    for sample in X:
        feature_vector = [
            np.mean(sample),
            np.std(sample),
            np.min(sample),
            np.max(sample)
        ]
        features.append(feature_vector)

    return np.array(features)