import numpy as np

def normalize(X):
    """
    Standardize features
    """
    return (X - X.mean(axis=0)) / X.std(axis=0)

def accuracy(y, y_hat):
    """
    Compute classification accuracy
    """
    predictions = (y_hat > 0.5).astype(int)
    return np.mean(predictions == y)
