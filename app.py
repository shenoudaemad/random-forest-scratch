"""Gradio app: train the scratch random forest on a dataset and compare with scikit-learn."""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import gradio as gr
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from src.forest import RandomForest

DATA = {"Breast cancer": load_breast_cancer, "Wine": load_wine, "Digits": load_digits}


def run(name, n_trees, depth, seed):
    X, y = DATA[name](return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=int(seed), stratify=y)
    t0 = time.time()
    ours = RandomForest(n_trees=int(n_trees), max_depth=int(depth), seed=int(seed)).fit(Xtr, ytr)
    sec = time.time() - t0
    pred = ours.predict(Xte)
    acc = float((pred == yte).mean())
    ref = RandomForestClassifier(n_estimators=int(n_trees), max_depth=int(depth), random_state=int(seed)).fit(Xtr, ytr)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(confusion_matrix(yte, pred), cmap="Blues"); ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Confusion matrix (scratch RF)")
    fig.tight_layout()
    rows = [["Scratch random forest", f"{acc:.3f}", f"{ours.oob_score_:.3f}", f"{sec:.1f}s"],
            ["scikit-learn RandomForest", f"{ref.score(Xte, yte):.3f}", "-", "-"]]
    return rows, fig


with gr.Blocks(title="Random forest from scratch") as demo:
    gr.Markdown("# Random forest from scratch (CART + bagging)\nChoose a dataset and settings, train, and compare with scikit-learn.")
    with gr.Row():
        ds = gr.Dropdown(list(DATA), value="Breast cancer", label="Dataset")
        nt = gr.Slider(1, 100, value=40, step=1, label="Trees")
        dp = gr.Slider(2, 20, value=12, step=1, label="Max depth")
        sd = gr.Number(value=0, precision=0, label="Seed")
    btn = gr.Button("Train and evaluate", variant="primary")
    tbl = gr.Dataframe(headers=["Model", "Test accuracy", "OOB score", "Train time"]); plot = gr.Plot()
    btn.click(run, [ds, nt, dp, sd], [tbl, plot])

if __name__ == "__main__":
    demo.launch()
