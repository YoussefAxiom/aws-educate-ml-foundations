"""Tests for ml_foundations.py. Run with: python -m unittest -v"""
import unittest

import numpy as np

from ml_foundations import (
    accuracy,
    kmeans,
    standardize,
    train_logistic_regression,
    train_test_split,
)


class TestMLFoundations(unittest.TestCase):
    def test_split_sizes(self):
        X = np.arange(40).reshape(20, 2).astype(float)
        y = np.arange(20)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)
        self.assertEqual(len(X_train), 15)
        self.assertEqual(len(X_test), 5)

    def test_standardize(self):
        X = np.array([[1.0, 10.0], [3.0, 30.0]])
        Z = standardize(X)
        self.assertAlmostEqual(float(Z[:, 0].mean()), 0.0, places=6)

    def test_kmeans_separates_two_blobs(self):
        rng = np.random.default_rng(1)
        blob_a = rng.normal(0, 0.1, size=(20, 2))
        blob_b = rng.normal(5, 0.1, size=(20, 2))
        X = np.vstack([blob_a, blob_b])
        centroids, labels = kmeans(X, k=2, seed=3)
        self.assertEqual(len(set(labels[:20])), 1)
        self.assertEqual(len(set(labels[20:])), 1)
        self.assertNotEqual(labels[0], labels[-1])

    def test_logistic_regression_separates_classes(self):
        X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
        y = np.array([0.0, 0.0, 1.0, 1.0])
        weights, bias = train_logistic_regression(X, y, lr=0.5, epochs=2000)
        predictions = (X @ weights + bias > 0).astype(float)
        self.assertEqual(accuracy(y, predictions), 1.0)


if __name__ == "__main__":
    unittest.main()
