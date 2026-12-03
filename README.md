# Random Forest from Scratch (CART + bagging in NumPy)

A random forest classifier implemented from scratch: CART decision trees with
gini impurity, per-split random feature subsampling (sqrt), bootstrap
aggregation, out-of-bag evaluation, and permutation importance. Benchmarked
against scikit-learn's RandomForest on three datasets.

## Results

| Dataset | Scratch RF | sklearn RF | Scratch OOB |
|---|---|---|---|
| Breast cancer (60 trees) | **95.3%** | 94.7% | 96.7% |
| Wine (60 trees) | **100%** | 100% | 96.8% |
| Digits (40 trees) | **96.7%** | 97.0% | — |

Digits scaling with the number of trees tracks sklearn across two orders of
magnitude:

![trees vs accuracy](results/trees_vs_accuracy.png)

Permutation importance on breast cancer (computed with the scratch model):

![importance](results/feature_importance.png)

Full numbers in [results/metrics.json](results/metrics.json).

## Run the app (ready to use)

Pick a dataset, number of trees and depth, train the scratch forest live, and compare it with scikit-learn.

```bash
git clone https://github.com/shenoudaemad/random-forest-scratch
cd random-forest-scratch
./run_app.sh          # Windows: double-click run_app.bat
```

That creates a virtualenv, installs the requirements and starts the app. Open the printed
address (usually http://127.0.0.1:7860) in your browser. Or do it by hand:

```bash
pip install -r requirements.txt
python app.py
```

Needs Python 3.9+. The app is a [Gradio](https://gradio.app) UI in [`app.py`](app.py).

## Usage

```bash
pip install -r requirements.txt
python demo.py   # trains scratch + sklearn forests, benchmarks, plots
```

## Layout

- `src/tree.py` — CART decision tree: gini splits, feature subsampling, threshold search
- `src/forest.py` — RandomForest: bootstrap sampling, OOB score, vote aggregation
- `demo.py` — three-dataset benchmark, scaling curve, permutation importance

## License

MIT — see [LICENSE](LICENSE).
