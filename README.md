# Machine Learning Models from Scratch — Online News Popularity

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saint-Jimmy-13/MachineLearning/blob/main/MachineLearningModels.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A clean, tested Python library and benchmark notebook implementing core Machine Learning algorithms **from scratch in NumPy** and comparing them side-by-side against **scikit-learn** on the UCI [Online News Popularity](https://archive.ics.uci.edu/ml/datasets/Online+News+Popularity) dataset.

---

## Implemented Algorithms (`src/ml_from_scratch/`)

| Category | From-Scratch Implementation | Key Details |
| :--- | :--- | :--- |
| **Trees** | `MyDecisionTreeClassifier` | Entropy / information gain CART tree with $O(F \cdot N \log N)$ sorted cumulative split search and constant-feature guards |
| **Linear Regression** | `MyLinearRegression`, `MyLasso`, `MyRidge`, `MyElasticNet` | Unregularized bias, proximal gradient descent (ISTA) for exact L1 sparsity |
| **Linear Classification** | `MyLinearClassifier`, `MyLassoClassifier`, `MyRidgeClassifier`, `MyElasticNetClassifier` | Least-squares continuous fit on `{-1, +1}` with `0` threshold (matching `RidgeClassifier`) |
| **Logistic Regression** | `MyLogisticRegression` | Binary cross-entropy with optional L2 regularization and overflow-safe piecewise sigmoid |
| **k-Nearest Neighbors** | `MyKNNRegressor`, `MyKNNClassifier` | Memory-safe batched NumPy Euclidean distance matrix + `np.argpartition` |
| **Neural Networks** | `MyNeuralNetworkRegressor`, `MyNeuralNetworkClassifier` | Configurable MLP with He/Xavier init, exact backprop (gradient-checked), L2 decay, mini-batch Adam/SGD |
| **Utilities** | `MyStandardScaler`, `prepare_dataset`, `metrics` | Cross-platform idempotent dataset loader, leak-free train/val/test preprocessing, accuracy/F1/RMSE/MAE/$R^2$ |

---

## Repository Structure

```text
.
├── MachineLearningModels.ipynb   # Executed end-to-end EDA and benchmark notebook
├── README.md
├── LICENSE
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── src/
│   └── ml_from_scratch/
│       ├── __init__.py
│       ├── data.py               # Dataset download/load + leak-free scaling/imputation
│       ├── metrics.py            # Classification & regression metrics
│       ├── decision_tree.py      # Entropy-based CART classifier
│       ├── linear_models.py      # Linear/Lasso/Ridge/ElasticNet & Logistic Regression
│       ├── knn.py                # Batched vectorized KNN regressor & classifier
│       └── neural_network.py     # MLP regressor & classifier with Adam/SGD
└── tests/
    └── test_models.py            # Finite-difference gradient checks & sklearn parity tests
```

---

## Dataset

* **Source:** [UCI Machine Learning Repository — Online News Popularity](https://archive.ics.uci.edu/ml/datasets/Online+News+Popularity)
* **Citation:** K. Fernandes, P. Vinagre, and P. Cortez. *"A Proactive Intelligent Decision Support System for Predicting the Popularity of Online News."* Proceedings of the 17th EPIA 2015 — Portuguese Conference on Artificial Intelligence, September 2015, Coimbra, Portugal.
* **Size:** 39,644 Mashable articles, 58 predictive numerical features (after dropping non-predictive `url` and `timedelta`), and 1 target (`shares`).
* **Tasks:**
  * **Classification:** Popular (`shares >= 1,400`) vs. Unpopular (`shares < 1,400`), evaluated with Accuracy and F1 Score.
  * **Regression:** Raw `shares` prediction, evaluated with RMSE, MAE, and $R^2$.

---

## Getting Started

### 1. Clone and install dependencies

```bash
git clone https://github.com/Saint-Jimmy-13/MachineLearning.git
cd MachineLearning
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the test suite

```bash
pytest -v
```

The test suite verifies:
* Zero `RuntimeWarning`s (strict warning-as-error policy)
* Leak-free train/test scaling and zero-variance column handling
* Finite-difference backpropagation gradient checks (`< 1e-6` relative error across `sigmoid`, `tanh`, `relu`, and `identity`)
* Parameter and prediction parity against scikit-learn

### 3. Run the benchmark notebook

```bash
jupyter notebook MachineLearningModels.ipynb
```

The notebook automatically downloads and caches the UCI dataset under `data/` (ignored by git) and executes end-to-end in ~2.5 minutes on CPU.

---

## Benchmark Results (Held-Out 20% Test Set, `random_state=42`)

All preprocessing (mean imputation and standardization) is fit exclusively on the training set; KNN hyperparameters (`k`) are tuned on a separate validation split.

### Classification (7,929 test articles; Majority-Class Baseline: `53.36%`)

| Model | My Train Acc | My Test Acc | My Test F1 | My Time | scikit-learn Test Acc | scikit-learn Test F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DecisionTreeClassifier** (`max_depth=7`) | 66.55% | 64.19% | 0.674 | 1.94 s | 64.22% | 0.674 |
| **LinearClassifier (OLS)** | 65.32% | 65.19% | 0.681 | 11.15 s | 65.48% | 0.683 |
| **LassoClassifier** (`alpha=0.005`) | 65.23% | 65.29% | 0.685 | 4.86 s | 65.29% | 0.685 |
| **RidgeClassifier** (`alpha=0.01`) | 65.40% | 65.39% | 0.683 | 11.88 s | 65.39% | 0.683 |
| **ElasticNetClassifier** (`alpha=0.005`) | 65.26% | 65.37% | 0.684 | 7.72 s | 65.37% | 0.684 |
| **LogisticRegression** (`alpha=1e-4`) | 65.53% | 65.44% | 0.684 | 20.03 s | 65.48% | 0.684 |
| **KNNClassifier** (`k=65`, val-tuned) | 65.67% | 63.78% | 0.658 | 3.69 s | 63.78% | 0.658 |
| **NeuralNetworkClassifier** (`(32, 16)`) | 69.54% | **65.46%** | **0.693** | 3.60 s | 64.32% | 0.661 |

### Regression (7,929 test articles; Mean-Predictor Baseline: `RMSE = 10,985.40`, `R² = -0.0001`)

| Model | My Train RMSE | My Test RMSE | My Test MAE | My Test $R^2$ | My Time | scikit-learn Test RMSE | scikit-learn $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LinearRegression (OLS)** | 11,652.54 | 10,842.41 | 2,999.37 | 0.026 | 15.29 s | 10,840.33 | 0.026 |
| **Lasso** (`alpha=1.0`) | 11,652.60 | **10,842.34** | 2,998.71 | **0.026** | 12.54 s | 10,842.34 | 0.026 |
| **Ridge** (`alpha=0.1`) | 11,659.59 | 10,846.57 | 3,001.26 | 0.025 | 6.41 s | 10,846.57 | 0.025 |
| **ElasticNet** (`alpha=0.1, l1=0.5`) | 11,656.21 | 10,844.65 | 2,999.26 | 0.025 | 10.90 s | 10,844.65 | 0.025 |
| **KNNRegressor** (`k=105`, val-tuned) | 14,177.24 | 10,900.01 | **2,883.44** | 0.015 | 3.83 s | 10,900.01 | 0.015 |
| **NeuralNetworkRegressor** (`(32, 16)`) | 11,523.42 | 10,888.68 | 3,249.35 | 0.017 | 5.07 s | 10,857.33 | 0.023 |

---

## License

This project is released under the [MIT License](LICENSE).
