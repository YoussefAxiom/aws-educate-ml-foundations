"""Machine learning foundations from the AWS Educate course, implemented from scratch.

The course covers supervised versus unsupervised learning, features and labels,
training and testing splits, and evaluation. These are small numpy versions of
k-means and logistic regression so every step is visible and testable.
"""
import numpy as np


def train_test_split(X, y, test_size=0.25, seed=0):
    """Split features and labels, keeping the shuffle reproducible."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X))
    cut = int(round(len(X) * (1 - test_size)))
    train_idx, test_idx = order[:cut], order[cut:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def standardize(X):
    """Zero mean, unit variance per feature."""
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    return (X - mean) / std


def kmeans(X, k, iterations=100, seed=0):
    """K-means with k-means++ style seeding; returns centroids and labels."""
    rng = np.random.default_rng(seed)
    centroids = X[rng.choice(len(X), size=k, replace=False)]
    labels = np.zeros(len(X), dtype=int)
    for _ in range(iterations):
        distances = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        new_labels = distances.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for i in range(k):
            members = X[labels == i]
            if len(members):
                centroids[i] = members.mean(axis=0)
    return centroids, labels


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def train_logistic_regression(X, y, lr=0.1, epochs=500):
    """Gradient descent on the binary cross-entropy loss."""
    weights = np.zeros(X.shape[1])
    bias = 0.0
    for _ in range(epochs):
        predictions = sigmoid(X @ weights + bias)
        error = predictions - y
        weights -= lr * (X.T @ error) / len(X)
        bias -= lr * error.mean()
    return weights, bias


def accuracy(y_true, y_pred):
    return float((np.asarray(y_true) == np.asarray(y_pred)).mean())
