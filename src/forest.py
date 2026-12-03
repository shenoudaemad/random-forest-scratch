"""Random forest from scratch: bootstrap + per-split feature subsampling."""
import numpy as np

from src.tree import DecisionTree


class RandomForest:
    def __init__(self, n_trees=50, max_depth=12, max_features="sqrt", seed=0):
        self.n_trees, self.max_depth, self.max_features = n_trees, max_depth, max_features
        self.seed = seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        mf = int(np.sqrt(d)) if self.max_features == "sqrt" else self.max_features
        self.trees_, self.oob_idx_ = [], []
        n_classes = len(np.unique(y))
        oob_votes = np.zeros((n, n_classes))
        oob_count = np.zeros(n)
        self.importances_ = np.zeros(d)
        for k in range(self.n_trees):
            idx = rng.integers(0, n, n)
            oob = np.setdiff1d(np.arange(n), np.unique(idx))
            tree = DecisionTree(max_depth=self.max_depth, max_features=mf,
                                rng=np.random.default_rng(rng.integers(1 << 30)))
            tree.fit(X[idx], y[idx])
            self.trees_.append(tree)
            self.oob_idx_.append(oob)
            if len(oob):
                oob_votes[oob] += tree.predict_proba(X[oob])
                oob_count[oob] += 1
        valid = oob_count > 0
        self.oob_score_ = float((oob_votes[valid].argmax(axis=1) == y[valid]).mean())
        return self

    def predict(self, X):
        votes = sum(t.predict_proba(X) for t in self.trees_)
        return votes.argmax(axis=1)
