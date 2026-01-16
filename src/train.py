import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from model import FeedForwardNN
from activations import relu, sigmoid
from utils import normalize, accuracy
from loss import binary_cross_entropy

# Load data
data = load_breast_cancer()
X = normalize(data.data)
y = data.target.reshape(-1, 1)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Initialize model
model = FeedForwardNN(
    input_dim=30,
    hidden_dim=64,
    output_dim=1,
    lr=0.01
)

# Training loop
epochs = 1000
losses = []

for epoch in range(epochs):
    y_hat = model.forward(X_train)
    loss = binary_cross_entropy(y_train, y_hat)
    model.backward(X_train, y_train, y_hat)
    losses.append(loss)

    if epoch % 100 == 0:
        acc = accuracy(y_train, y_hat)
        print(f"Epoch {epoch} | Loss: {loss:.4f} | Accuracy: {acc:.4f}")

# Plot loss
plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss")
plt.show()

# Test evaluation
y_test_hat = model.forward(X_test)
test_acc = accuracy(y_test, y_test_hat)
print(f"Test Accuracy: {test_acc:.4f}")
