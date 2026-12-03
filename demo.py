"""Benchmark scratch RandomForest vs sklearn on 3 datasets; OOB; scaling curve."""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.forest import RandomForest

os.makedirs("results", exist_ok=True)
report = {}
for name, loader in [("breast_cancer", load_breast_cancer), ("wine", load_wine)]:
    X, y = loader(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    t0 = time.time()
    ours = RandomForest(n_trees=60, seed=0).fit(Xtr, ytr)
    acc_ours = float((ours.predict(Xte) == yte).mean())
    ref = RandomForestClassifier(n_estimators=60, random_state=0, n_jobs=-1).fit(Xtr, ytr)
    acc_ref = float(ref.score(Xte, yte))
    report[name] = {"scratch_acc": round(acc_ours, 4), "scratch_oob": round(ours.oob_score_, 4),
                    "sklearn_acc": round(acc_ref, 4), "train_seconds_scratch": round(time.time() - t0, 1)}
    print(f"{name}: ours={acc_ours:.4f} (oob={ours.oob_score_:.4f}) sklearn={acc_ref:.4f}")

# digits: scaling with number of trees
X, y = load_digits(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
ours_curve, ref_curve = [], []
tree_counts = [1, 2, 5, 10, 20, 40]
for nt in tree_counts:
    ours = RandomForest(n_trees=nt, seed=0).fit(Xtr, ytr)
    ours_curve.append(float((ours.predict(Xte) == yte).mean()))
    ref = RandomForestClassifier(n_estimators=nt, random_state=0, n_jobs=-1).fit(Xtr, ytr)
    ref_curve.append(float(ref.score(Xte, yte)))
    print(f"digits nt={nt}: ours={ours_curve[-1]:.4f} sklearn={ref_curve[-1]:.4f}")
report["digits"] = {"tree_counts": tree_counts, "scratch_acc": [round(a, 4) for a in ours_curve],
                    "sklearn_acc": [round(a, 4) for a in ref_curve]}

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(tree_counts, ours_curve, marker="o", label="scratch RF")
ax.plot(tree_counts, ref_curve, marker="s", ls="--", label="sklearn RF")
ax.set_xscale("log", base=2); ax.set_xlabel("trees"); ax.set_ylabel("test accuracy")
ax.set_title("Random forest: scratch vs sklearn (digits)")
ax.legend(); ax.grid(True)
fig.tight_layout(); fig.savefig("results/trees_vs_accuracy.png", dpi=110)

# feature importances proxy: gini decrease is tracked per tree via split counts;
# here: permutation importance on breast cancer (model-agnostic, honest)
Xb, yb = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(Xb, yb, test_size=0.3, random_state=0, stratify=yb)
ours = RandomForest(n_trees=60, seed=0).fit(Xtr, ytr)
base = float((ours.predict(Xte) == yte).mean())
rng = np.random.default_rng(0)
imps = []
for f in range(Xte.shape[1]):
    Xp = Xte.copy()
    Xp[:, f] = rng.permutation(Xp[:, f])
    imps.append(base - float((ours.predict(Xp) == yte).mean()))
names = load_breast_cancer().feature_names
order = np.argsort(imps)[::-1][:12]
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh([names[i] for i in order][::-1], [imps[i] for i in order][::-1])
ax.set_xlabel("accuracy drop when permuted"); ax.set_title("Permutation importance (scratch RF, breast cancer)")
fig.tight_layout(); fig.savefig("results/feature_importance.png", dpi=110)
report["breast_cancer"]["top_permutation_importances"] = {
    names[i]: round(float(imps[i]), 4) for i in order[:5]}

with open("results/metrics.json", "w") as f:
    json.dump(report, f, indent=2)
print("done")
