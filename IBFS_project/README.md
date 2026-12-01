# Information Bottleneck Feature Selection (MDIB & Mv-MDIB) — Research Demo

**Paper:** Zhang, Lu, Yu, Xin, Chen, *"An information bottleneck approach for feature selection"*, *Pattern Recognition* 164 (2025) 111564.

> **Disclaimer:** This Streamlit application is a lightweight classroom demonstration evaluated on a **single 36-sample test split** of `sklearn.datasets.load_wine()` (178 samples, 13 features, 3 classes). It does **not** reproduce or claim to reproduce the paper's published results, which used different benchmark datasets and a 10-fold cross-validation protocol for MDIB.

---

## Project Structure

All three team components — the dashboard/baseline, Person 1's MDIB model, and Person 2's Mv-MDIB model — are integrated and working:

| File | Purpose |
| --- | --- |
| `app.py` | Five-page Streamlit dashboard (`Home`, `Dataset Explorer`, `MDIB`, `Mv-MDIB`, `Results and Comparison`), sidebar status badges, session-state persistence, and `Reset results` button |
| `preprocessing.py` | Single source of truth for loading `load_wine()`, performing an 80:20 stratified split (`random_state=42`), and fitting `StandardScaler` **only** on the 142 training samples to prevent data leakage |
| `evaluation.py` | Logistic Regression baseline (`LogisticRegression(max_iter=1000, random_state=42)`), classification metrics (`accuracy`, macro `precision`, macro `recall`, macro `f1`), confusion matrices, lazy `importlib` loading, and strict output validation |
| `visualization.py` | Interactive Plotly charts (class distribution, feature keep scores, view fusion weights, confusion matrices, model comparison) and Graphviz DOT architecture diagrams |
| `mdib_model.py` | Person 1's PyTorch single-view MDIB architecture (`FeatureSelector` with Concrete relaxation, 3-layer MLP `FeatureExtractor`, `Classifier`, `MDIB`, `matrix_renyi_entropy` with $\alpha = 1.01$, `mdib_loss`) and dashboard `train_mdib(...)` entry point |
| `train_mdib.py` | Person 1's MDIB training/evaluation pipeline (`300` epochs, `batch_size=10`, `Adam(lr=1e-3)`, `StepLR`, $\beta = 0.05$, `keep_threshold=0.5`) — used by `mdib_model.train_mdib(...)` and also runnable standalone (writes plots/CSVs to `results/`) |
| `mv_mdib_model.py` | Person 2's PyTorch multi-view Mv-MDIB architecture (`renyi_entropy_matrix`, `ViewEncoder`, `MvMDIB` with softmax-normalized view fusion weights) and dashboard `train_mv_mdib(...)` entry point |
| `train_mv_mdib.py` | Person 2's Mv-MDIB training/evaluation pipeline (`150` epochs, `batch_size=32`, `Adam(lr=1e-3)`, $\beta = 10^{-3}$, `keep_prob >= 0.5`) — used by `mv_mdib_model.train_mv_mdib(...)` and also runnable standalone |
| `smoke_test.py` | Plain-Python automated test suite (`streamlit.testing.v1.AppTest`, preprocessing/leakage checks, output validation, real MDIB & Mv-MDIB integration, and reproducibility checks) |
| `.streamlit/config.toml` | Academic light theme configuration (`#2F5D8C` primary, `#FFFFFF` background, `#F3F6FA` secondary background, `#1F2933` text) |
| `requirements.txt` | Pinned Python 3.12 package versions including CPU-compatible PyTorch |

---

## Installation (New Users — Python 3.12)

If you are setting up the project from scratch on Windows PowerShell with **Python 3.12**:

1. Create and activate a virtual environment:
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install all pinned dependencies (including CPU-compatible PyTorch `torch==2.15.0+cpu`, configured via `--extra-index-url https://download.pytorch.org/whl/cpu` inside `requirements.txt`):
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

*(If you already have the project's preconfigured `.venv`, do not recreate it — run commands directly with `.\.venv\Scripts\python.exe`.)*

---

## Running Tests, Training Scripts, and the Dashboard

1. **Run the automated smoke test suite** (no `pytest` required):
   ```powershell
   .\.venv\Scripts\python.exe smoke_test.py
   ```
   Verifies dataset shapes (`178 x 13`, `142` train / `36` test), leakage-free scaling, baseline metrics, output validation, reproducibility, and all five Streamlit pages (including clicking **Train MDIB** and **Train Mv-MDIB**).

2. **Launch the Streamlit dashboard:**
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
   Open the local URL printed in the terminal (typically `http://localhost:8501`).

3. **Optional — run the standalone model training scripts directly:**
   ```powershell
   .\.venv\Scripts\python.exe train_mdib.py
   .\.venv\Scripts\python.exe train_mv_mdib.py
   ```

---

## Latest Observed Results (Wine Test Split, `n = 36`)

All three methods are evaluated on the exact same 80:20 stratified split (`random_state=42`, `142` training samples, `36` test samples) scaled with `StandardScaler` fitted strictly on the training split:

| Method | Features Used | Test Accuracy | Notes on Evaluation |
| --- | --- | --- | --- |
| **Baseline (Logistic Regression)** | `13 / 13` | **97.22%** (`0.9722`) | `LogisticRegression(max_iter=1000, random_state=42)` on all scaled features (`35/36` correct) |
| **MDIB (Person 1)** | `5 / 13` | **94.44%** (`0.9444`) | Hard-masked evaluation on the 5 selected features (`keep_prob > 0.5`): `color_intensity`, `flavanoids`, `magnesium`, `ash`, `od280/od315_of_diluted_wines` (`34/36` correct; Macro P/R/F1 `0.9484`) |
| **Mv-MDIB (Person 2)** | `12 / 13` | **100.00%** (`1.0000`) | Soft-masked evaluation (`keep_prob * scale`) across 3 simulated views; rejects `nonflavanoid_phenols` (`keep_prob < 0.5`); learned fusion weights: View 1 `0.3128`, View 2 `0.2864`, View 3 `0.4008` (`36/36` correct; Macro P/R/F1 `1.0000`) |

### Important Interpretation Caveats
- **Single small test split:** With only `36` test samples, **1 single sample changes accuracy by ~2.8 percentage points** ($1 / 36 \approx 2.78\%$).
- **Not a paper reproduction:** The paper evaluated MDIB with **10-fold cross-validation** on different benchmark datasets. Logistic Regression is our own project baseline, not one of the paper's competitor methods.
- **Masking difference at test time:** Following each teammate's implementation, `train_mdib.py` evaluates MDIB with a hard binary mask on the selected subset, whereas `mv_mdib_model.py` (`ViewEncoder.forward`) evaluates Mv-MDIB using continuous `keep_prob` weights at inference.

---

## Simulated Multi-View Setup on Wine

The `load_wine()` dataset is natively a **single-view** tabular dataset (13 chemical measurements). It does **not** contain separate physical modalities.

To demonstrate Mv-MDIB in `train_mv_mdib.py`, Person 2 partitions the 13 columns by index into three **simulated multi-view** groups:

- **View 1 (Simulated: Cols 0–4):** `alcohol`, `malic_acid`, `ash`, `alcalinity_of_ash`, `magnesium`
- **View 2 (Simulated: Cols 5–8):** `total_phenols`, `flavanoids`, `nonflavanoid_phenols`, `proanthocyanins`
- **View 3 (Simulated: Cols 9–12):** `color_intensity`, `hue`, `od280/od315_of_diluted_wines`, `proline`

*(Note: `preprocessing.py` also defines an earlier conceptual grouping `SUGGESTED_WINE_VIEWS` — `Composition`, `Phenolics`, `Colour` — shown as a reference example in the dashboard expander, while actual Mv-MDIB training uses Person 2's 3-view column partition above.)*

A learned view weight $w_i$ represents that view's share in the linear representation fusion $Z = \sum_i w_i Z_i$ ($\sum_i w_i = 1$), **not** proof of causal importance.

---

## Professor Demonstration Script (3 Minutes)

1. **Home (40 sec):**
   - Introduce the *Pattern Recognition* (2025) paper and the three challenges of feature selection (noisy/redundant features, synergy missed by greedy methods, high-dimensional mutual information estimation).
   - Walk through the Information Bottleneck objective $\max I(Y; Z) - \beta I(X; Z)$, how $H(X_s)$ replaces $|X_s|$, and the redrawn MDIB and Mv-MDIB architecture diagrams.
2. **Dataset Explorer (40 sec):**
   - Show the Wine summary cards (`178` samples, `13` features, `3` classes), zero missing values, and class distribution chart.
   - Emphasize leakage prevention: `preprocessing.py` runs the 80:20 stratified split (`random_state=42`) first, fits `StandardScaler` only on the 142 training samples, and applies it to the 36 test samples for all three methods.
3. **MDIB Page (35 sec):**
   - Briefly explain the 6 steps (learnable drop probability $p_i$, Concrete relaxation, MLP + classifier, matrix-based Rényi entropy $H(Z)$ with $\alpha = 1.01$).
   - Click **Train MDIB** (~15–20 sec on CPU) and show the real results: **94.44%** accuracy using **5/13** selected features, the keep-score bar chart (`1 - p_i`), and the confusion matrix.
4. **Mv-MDIB Page (35 sec):**
   - Explain per-view masks/extractors and weighted fusion, explicitly pointing out that the 3 Wine views are **simulated multi-view data** created by splitting the 13 columns, and that view weights show fusion share rather than causal proof.
   - Click **Train Mv-MDIB** (~2 sec on CPU) and show **100.00%** accuracy, learned view weights (`View 1: 31.3%`, `View 2: 28.6%`, `View 3: 40.1%`), `12/13` selected features (`nonflavanoid_phenols` rejected), and the confusion matrix.
5. **Results and Comparison (30 sec):**
   - Point out the sidebar badges showing all three models as **Trained**, then compare **Baseline (97.22%, 13 features)**, **MDIB (94.44%, 5 features)**, and **Mv-MDIB (100.00%, 12 features)** in the table and grouped bar chart.
   - Conclude with the methodological caveats: 1 test sample out of 36 shifts accuracy by ~2.8 percentage points, and this classroom demo is not directly comparable to the paper's 10-fold CV protocol.

---

## Dashboard Integration Contract (Reference)

Both optional modules follow the shared dashboard interface in `evaluation.py`:

```python
# mdib_model.py (Person 1)
train_mdib(X_train, y_train, X_test, feature_names, random_state=42) -> dict

# mv_mdib_model.py (Person 2)
train_mv_mdib(X_train, y_train, X_test, feature_names, random_state=42) -> dict
```

- Inputs (`X_train`, `X_test`) are already-scaled NumPy arrays from `preprocessing.py`; `y_test` is never passed to the models.
- `evaluation.py` validates prediction lengths, integer labels, feature-score ranges (`[0, 1]`), selected feature names, view partitions, and view weight normalization (`sum = 1.0`), then computes all metrics and confusion matrices uniformly.
