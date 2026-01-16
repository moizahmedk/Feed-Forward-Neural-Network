import numpy as np

def relu(z):
    """
    ReLU activation function
    f(z) = max(0, z)
    """
    return np.maximum(0, z)

def relu_derivative(z):
    """
    Derivative of ReLU
    Used during backpropagation
    """
    return (z > 0).astype(float)

def sigmoid(z):
    """
    Sigmoid activation function
    Maps values to (0, 1)
    """
    return 1 / (1 + np.exp(-z))
