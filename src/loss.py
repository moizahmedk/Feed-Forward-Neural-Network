import numpy as np

def binary_cross_entropy(y, y_hat):
    """
    Binary Cross-Entropy loss
    Used for binary classification
    """
    epsilon = 1e-8
    return -np.mean(
        y * np.log(y_hat + epsilon) +
        (1 - y) * np.log(1 - y_hat + epsilon)
    )
