#!/usr/bin/env python3
"""
Decision Tree Classifier using CART algorithm.

A simple implementation that splits data recursively using Gini impurity
to find the best feature and threshold at each node.

Example:
    >>> tree = DecisionTree(max_depth=3)
    >>> tree.fit(X_train, y_train)
    >>> predictions = tree.predict(X_test)
"""

from typing import Any, Dict, List, Optional, Union

import numpy as np


def calculate_split_quality(
    y: np.ndarray, left_mask: np.ndarray, criterion: str = "gini"
) -> float:
    """
    Calculate split quality for a given criterion.

    Args:
        y: Target labels
        left_mask: Boolean mask for left partition
        criterion: One of "gini" or "entropy"

    Returns:
        Quality score (higher is better)
    """
    if criterion == "gini":
        return _calculate_gini_gain(y, left_mask)
    elif criterion == "entropy":
        return _calculate_entropy_gain(y, left_mask)
    else:
        raise ValueError(f"Unknown criterion: {criterion}")


def _calculate_gini_gain(y: np.ndarray, left_mask: np.ndarray) -> float:
    """Calculate information gain using Gini impurity."""

    def gini(labels):
        if len(labels) == 0:
            return 0
        _, counts = np.unique(labels, return_counts=True)
        probs = counts / len(labels)
        return 1 - np.sum(probs**2)

    parent_gini = gini(y)
    left_gini = gini(y[left_mask])
    right_gini = gini(y[~left_mask])

    n_left = left_mask.sum()
    n_right = (~left_mask).sum()
    n_total = len(y)

    weighted_gini = (n_left / n_total) * left_gini + (n_right / n_total) * right_gini
    return parent_gini - weighted_gini


def _calculate_entropy_gain(y: np.ndarray, left_mask: np.ndarray) -> float:
    """Calculate information gain using entropy."""

    def entropy(labels):
        if len(labels) == 0:
            return 0
        _, counts = np.unique(labels, return_counts=True)
        probs = counts / len(labels)
        probs = probs[probs > 0]
        return -np.sum(probs * np.log2(probs))

    parent_entropy = entropy(y)
    left_entropy = entropy(y[left_mask])
    right_entropy = entropy(y[~left_mask])

    n_left = left_mask.sum()
    n_right = (~left_mask).sum()
    n_total = len(y)

    weighted_entropy = (n_left / n_total) * left_entropy + (
        n_right / n_total
    ) * right_entropy
    return parent_entropy - weighted_entropy


class DecisionTree:
    """Decision Tree class supporting classification and regression."""

    def __init__(
        self,
        max_depth: Optional[int] = 3,
        criterion: str = "entropy",
        task: str = "classification",
        random_state: Optional[int] = None,
    ) -> None:
        self.max_depth = max_depth
        self.criterion = criterion
        self.task = task
        self.tree: Optional[Union[Dict[str, Any], np.ndarray, float]] = None
        self.classes_: Optional[np.ndarray] = None
        self.random_state = random_state

        if task not in ["classification", "regression"]:
            raise ValueError("task must be 'classification' or 'regression'")
        if task == "classification" and criterion not in ["gini", "entropy"]:
            raise ValueError("criterion must be 'gini' or 'entropy' for classification")
        if task == "regression" and criterion != "mse":
            raise ValueError("criterion must be 'mse' for regression")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTree":
        """Fit the decision tree."""
        if self.random_state is not None:
            np.random.seed(self.random_state)
        if self.task == "classification":
            self.classes_ = np.unique(y)
        self.tree = self._build_tree(X, y, 0)
        return self

    def predict(self, X: np.ndarray) -> List[Union[int, float]]:
        """Predict outputs for the given data."""
        return [self._predict_single(x) for x in X]

    def predict_proba(self, X: np.ndarray) -> List[np.ndarray]:
        """Predict class probabilities for the given data."""
        if self.task != "classification":
            raise ValueError("predict_proba is only available for classification")
        return [self._predict_proba_single(x) for x in X]

    def _build_tree(
        self, X: np.ndarray, y: np.ndarray, depth: int
    ) -> Union[Dict[str, Any], np.ndarray, float]:
        """Build the decision tree."""
        max_depth_reached = self.max_depth is not None and depth >= self.max_depth
        if self.task == "classification":
            if max_depth_reached or len(np.unique(y)) == 1:
                return self._get_leaf_value(y)
        elif max_depth_reached or len(y) <= 1:
            return self._get_leaf_value(y)

        # Find best split
        best_gain, best_split = 0, None

        for feature in range(X.shape[1]):
            for threshold in np.unique(X[:, feature]):
                left = X[:, feature] <= threshold

                if not (left.any() and (~left).any()):  # Skip if empty split
                    continue

                if self.task == "classification":
                    if self.criterion == "gini":
                        parent_impurity = self._gini(y)
                        weighted_impurity = sum(
                            mask.sum() / len(y) * self._gini(y[mask])
                            for mask in [left, ~left]
                        )
                    else:  # entropy
                        parent_impurity = self._entropy(y)
                        weighted_impurity = sum(
                            mask.sum() / len(y) * self._entropy(y[mask])
                            for mask in [left, ~left]
                        )
                    gain = parent_impurity - weighted_impurity
                else:  # regression
                    gain = self._variance_gain(y, left)

                if gain > best_gain:
                    best_gain, best_split = gain, (feature, threshold)

        if best_split is None:
            return self._get_leaf_value(y)

        # Split and recurse
        feature, threshold = best_split
        left = X[:, feature] <= threshold
        right = ~left

        return {
            "feature": feature,
            "threshold": threshold,
            "left": self._build_tree(X[left], y[left], depth + 1),
            "right": self._build_tree(X[right], y[right], depth + 1),
        }

    def _gini(self, y: np.ndarray) -> float:
        """Calculate the Gini impurity of the given data."""
        if len(y) == 0:
            return 0
        _, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return 1 - np.sum(probs**2)

    def _entropy(self, y: np.ndarray) -> float:
        """Calculate the entropy of the given data."""
        if len(y) == 0:
            return 0
        _, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        # Avoid log(0) by filtering out zero probabilities
        probs = probs[probs > 0]
        return -np.sum(probs * np.log2(probs))

    def _variance_gain(self, y: np.ndarray, left_mask: np.ndarray) -> float:
        """Variance reduction for regression splits."""
        parent_var = np.var(y)
        left_var = np.var(y[left_mask]) if left_mask.any() else 0.0
        right_var = np.var(y[~left_mask]) if (~left_mask).any() else 0.0
        n_total = len(y)
        n_left = left_mask.sum()
        n_right = n_total - n_left
        weighted_var = 0.0
        if n_total > 0:
            weighted_var = (n_left / n_total) * left_var + (
                n_right / n_total
            ) * right_var
        return parent_var - weighted_var

    def _get_leaf_value(self, y: np.ndarray) -> Union[np.ndarray, float]:
        """Get leaf value based on task."""
        if self.task == "classification":
            if len(y) == 0:
                return np.ones(len(self.classes_)) / len(self.classes_)
            probs = np.zeros(len(self.classes_))
            for i, class_label in enumerate(self.classes_):
                probs[i] = np.sum(y == class_label) / len(y)
            return probs
        return 0.0 if len(y) == 0 else float(np.mean(y))

    def _predict_single(self, x: np.ndarray) -> Union[int, float]:
        """Predict value for single sample."""
        if self.task == "classification":
            probs = self._predict_proba_single(x)
            return int(np.argmax(probs))
        node = self.tree
        while isinstance(node, dict):
            if x[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return float(node)

    def _predict_proba_single(self, x: np.ndarray) -> np.ndarray:
        """Predict class probabilities for a single sample."""
        node = self.tree
        while isinstance(node, dict):
            if x[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node

    def print_tree(
        self, node: Optional[Union[Dict[str, Any], np.ndarray]] = None, depth: int = 0
    ) -> None:
        """Print tree structure for understanding."""
        if node is None:
            node = self.tree
        if isinstance(node, dict):
            print(
                "  " * depth + f"Feature {node['feature']} <= {node['threshold']:.2f}"
            )
            self.print_tree(node["left"], depth + 1)
            self.print_tree(node["right"], depth + 1)
        elif self.task == "classification":
            probs = [f"{p:.2f}" for p in node]
            print("  " * depth + f"Leaf: [{', '.join(probs)}]")
        else:
            print("  " * depth + f"Leaf: {float(node):.4f}")


# Demo
if __name__ == "__main__":
    # Test with multivariate data (3 features for example)
    np.random.seed(42)
    X = np.random.rand(200, 3) * 4  # 3 features
    y = (X[:, 0] + X[:, 1] - X[:, 2] > 1.5).astype(int)

    print(f"Dataset shape: {X.shape}")
    print(f"Features: {X.shape[1]}, Samples: {X.shape[0]}")
    print(f"Class distribution: {np.bincount(y)}")
    print()

    # Test all three criteria
    for criterion in ["gini", "entropy"]:
        print(f"\n{'=' * 60}")
        print(f"=== DECISION TREE (criterion={criterion}) ===")
        print("=" * 60)

        tree = DecisionTree(max_depth=3, criterion=criterion, random_state=42)
        tree.fit(X, y)
        predictions = tree.predict(X)
        probabilities = tree.predict_proba(X)
        accuracy = np.mean(predictions == y)

        print(f"Accuracy: {accuracy:.3f}")
        print(f"Predictions: {predictions[:10]}")
        print(
            f"Probabilities: {[p.tolist() if hasattr(p, 'tolist') else p for p in probabilities[:5]]}"
        )
        print("\nTree structure:")
        tree.print_tree()

        # Compare with scikit-learn
        try:
            from sklearn.tree import DecisionTreeClassifier as SKTree

            sk_tree = SKTree(
                max_depth=3,
                criterion=criterion,
                random_state=42,
            )
            sk_tree.fit(X, y)
            sk_pred = sk_tree.predict(X)
            sk_proba = sk_tree.predict_proba(X)
            sk_acc = np.mean(sk_pred == y)

            print(f"\n--- SCIKIT-LEARN COMPARISON (criterion={criterion}) ---")
            print(f"SK Accuracy: {sk_acc:.3f}")
            print(f"SK Predictions: {sk_pred[:10].tolist()}")
            print(f"SK Probabilities: {sk_proba[:5].tolist()}")
            print(f"Prediction agreement: {np.mean(predictions == sk_pred):.1%}")
        except ImportError:
            print("\n(Install scikit-learn to see comparison)")
