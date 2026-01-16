import numpy as np
from activations import relu, relu_derivative, sigmoid

class FeedForwardNN:
    def __init__(self, input_dim, hidden_dim, output_dim, lr=0.01):
        self.lr = lr
        self.W1 = np.random.randn(input_dim, hidden_dim)
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, output_dim)
        self.b2 = np.zeros(output_dim)

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = relu(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        return sigmoid(self.z2)

    def backward(self, X, y, y_hat):
        m = X.shape[0]
        dz2 = y_hat - y
        dW2 = self.a1.T @ dz2 / m
        db2 = np.mean(dz2, axis=0)

        dz1 = dz2 @ self.W2.T * relu_derivative(self.z1)
        dW1 = X.T @ dz1 / m
        db1 = np.mean(dz1, axis=0)

        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
