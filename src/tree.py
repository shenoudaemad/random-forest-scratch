"""CART decision tree classifier from scratch (gini, feature subsampling)."""
import numpy as np


class DecisionTree:
    def __init__(self, max_depth=10, min_samples_split=2, max_features=None, rng=None):
        self.max_depth, self.min_samples_split = max_depth, min_samples_split
        self.max_features = max_features
        self.rng = rng or np.random.default_rng(0)

    def fit(self, X, y):
        self.n_classes_ = len(np.unique(y))
        self.n_features_ = X.shape[1]
        self.root_ = self._grow(X, y, 0)
        return self

    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        p = counts / len(y)
        return 1.0 - (p ** 2).sum()

    def _best_split(self, X, y):
        n, d = X.shape
        mf = self.max_features or d
        feats = self.rng.choice(d, min(mf, d), replace=False)
        best = (None, None, 0.0)
        base = self._gini(y)
        for f in feats:
            vals = np.unique(X[:, f])
            if len(vals) <= 1:
                continue
            thresholds = (vals[:-1] + vals[1:]) / 2
            if len(thresholds) > 16:  # subsample thresholds for speed
                thresholds = self.rng.choice(thresholds, 16, replace=False)
            for t in thresholds:
                left = X[:, f] <= t
                nl = left.sum()
                if nl == 0 or nl == n:
                    continue
                gain = base - (nl / n) * self._gini(y[left]) - ((n - nl) / n) * self._gini(y[~left])
                if gain > best[2]:
                    best = (f, t, gain)
        return best

    def _grow(self, X, y, depth):
        counts = np.bincount(y, minlength=self.n_classes_)
        node = {"proba": counts / counts.sum(), "n": len(y)}
        if (depth >= self.max_depth or len(y) < self.min_samples_split
                or len(np.unique(y)) == 1):
            return node
        f, t, gain = self._best_split(X, y)
        if f is None:
            return node
        left = X[:, f] <= t
        node.update(feature=f, threshold=t,
                    left=self._grow(X[left], y[left], depth + 1),
                    right=self._grow(X[~left], y[~left], depth + 1))
        return node

    def _predict_one(self, x, node):
        while "feature" in node:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node["proba"]

    def predict_proba(self, X):
        return np.array([self._predict_one(x, self.root_) for x in X])

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)
