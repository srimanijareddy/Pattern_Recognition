# Single-View MDIB Feature Selection (Pattern Recognition, 2025)

A clean, self-contained PyTorch implementation of the single-view **Masked Deterministic Information Bottleneck (MDIB)** model from:

> Q. Zhang, M. Lu, S. Yu, J. Xin, B. Chen,  
> **"An information bottleneck approach for feature selection,"**  
> *Pattern Recognition*, vol. 164, 111564, 2025.

This repository demonstrates end-to-end supervised feature selection and classification on the Scikit-learn **Wine** dataset (`178` samples, `13` features, `3` classes).

---

## Project Structure

```text
IBFS_project/
├── mdib_model.py        # MDIB components (FeatureSelector, FeatureExtractor, Classifier) & Renyi entropy loss
├── train_mdib.py        # Wine dataset preprocessing, training loop, evaluation, and plotting
├── requirements.txt     # Python package dependencies
├── README.md            # Project documentation and usage guide
└── results/             # Generated outputs and visualizations
    ├── training_loss.png
    ├── feature_selection.png
    ├── confusion_matrix.png
    ├── confusion_matrix_selected_features.png
    ├── feature_mask_probabilities.csv
    └── metrics_summary.txt
```

---

## Model Overview

MDIB jointly learns a feature mask and a classifier by optimizing the Information Bottleneck objective (Eq. 10):

$$\min_{\theta, p, \psi} \; \mathcal{L}_{\text{CE}}(\hat{Y}; Y) + \beta H_\alpha(Z)$$

1. **Feature Selector ($M$)**: Learns feature-wise dropout probabilities $p_i \in (0, 1)$ and keeps features with probability $1 - p_i$, rescaled by $c = \frac{d}{d - \sum_i p_i}$ (Eq. 7). Uses **Concrete relaxation** (Eq. 8) during training so gradients flow through discrete mask sampling.
2. **Feature Extractor ($f_\theta$)**: Three-layer `ReLU` MLP following Section 5.1.2 ($a\text{-}b\text{-}c\text{-}d_{\text{out}}$ with multipliers $5.5\times, 4.2\times, 2.6\times$, yielding `13 -> 72 -> 55 -> 34` for Wine).
3. **Classifier ($g_\psi$)**: Linear classification layer mapping latent representation $Z \in \mathbb{R}^{34}$ to class logits $\hat{Y} \in \mathbb{R}^{3}$.
4. **Matrix-Based Rényi's $\alpha$-Order Entropy ($H_\alpha(Z)$)**: Computed from the eigenspectrum of the trace-normalized Gaussian kernel Gram matrix $A_Z$ of mini-batch representations $Z$ with $\alpha = 1.01$ and adaptive kernel width $\sigma$ from $k$-nearest neighbor distances (Eq. 13, Section 4.4).

---

## Installation

Install the required packages (Python 3.9+ recommended):

```bash
pip install -r requirements.txt
```

Required libraries:
- `torch>=2.0.0`
- `numpy>=1.24.0`
- `pandas>=2.0.0`
- `scikit-learn>=1.3.0`
- `matplotlib>=3.7.0`

---

## Running the Experiment

Run the training and evaluation script from the project root:

```bash
python train_mdib.py
```

If using an Anaconda Python interpreter directly on Windows:

```powershell
& "C:\Users\MVS SRI MANIJA REDDY\anaconda3\python.exe" train_mdib.py
```

> **Windows Note:** `train_mdib.py` sets `os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")` at startup to prevent OpenMP DLL conflicts between Anaconda MKL and PyTorch.

---

## Understanding the Outputs

### 1. Terminal Output
- **Dataset Summary**: Confirms total (`178`), train (`142`), and test (`36`) sample counts after an 80/20 stratified split, with `StandardScaler` fit strictly on training data.
- **Training Progress**: Prints `Total Loss`, `CE Loss`, `H(Z)` (in bits), and learning rate across 300 epochs.
- **Learned Feature Mask Probabilities**: Table of all 13 Wine features sorted by keep probability ($1 - p_i$), alongside dropout probability ($p_i$) and selection status (`keep_probability > 0.5`).
- **Test Classification Metrics**:
  - **Soft-Masked MDIB**: Evaluation using learned continuous keep probabilities $1 - p_i$.
  - **Hard-Masked Selected Subset**: Evaluation using *only* the binary-selected features ($1 - p_i > 0.5$) to verify that the selected subset retains discriminative power.

### 2. Saved Files in `results/`
- **`training_loss.png`**: Plots Total Loss, Cross-Entropy Loss, and $H(Z)$ over 300 epochs.
- **`feature_selection.png`**: Horizontal bar chart comparing each feature's keep probability against the `0.5` selection threshold.
- **`confusion_matrix.png`**: Test confusion matrix for the soft-masked MDIB model.
- **`confusion_matrix_selected_features.png`**: Test confusion matrix using only the selected feature subset.
- **`feature_mask_probabilities.csv`**: CSV export of all 13 features with `dropout_prob_p`, `keep_probability`, and `selected`.
- **`metrics_summary.txt`**: Plain-text summary of hyperparameters, final losses, selected features, and test metrics.

---

## Observed Wine Dataset Results (`seed=42`, `beta=0.05`)

- **Final Training Loss (Epoch 300)**: `Total = 0.1551`, `CE = 0.0859`, `H(Z) = 1.3848`
- **Selected Features (5 / 13)**: `color_intensity` (`0.9057`), `flavanoids` (`0.8300`), `magnesium` (`0.6916`), `ash` (`0.6778`), `od280/od315_of_diluted_wines` (`0.5051`)
- **Soft-Masked Test Metrics**: Accuracy = `0.9444`, Macro Precision = `0.9505`, Macro Recall = `0.9429`, Macro F1 = `0.9453`
- **Hard-Masked Selected Subset (5 features)**: Accuracy = `0.9444`, Macro Precision = `0.9484`, Macro Recall = `0.9484`, Macro F1 = `0.9484`

---

## Documented Implementation Notes & Deviations from the Paper

1. **Dropout vs. Keep Probability Threshold**: Eq. (7) and Fig. 1 define $p_i$ as the *dropout* probability (keep probability is $1 - p_i$), while Section 4.2 text briefly writes $\mathbb{1}_{[p > t]}$. This implementation follows Eq. (7) and Fig. 1 consistently and selects features where keep probability $1 - p_i > 0.5$.
2. **Concrete Temperature ($\lambda$)**: Not numerically specified in Section 5.1.2; set to $\lambda = 0.2$.
3. **Mask Initialization Bounds**: Initial dropout probabilities $p_i$ are sampled from $\mathcal{U}(0.05, 0.95)$ instead of open $(0, 1)$ so initial logits $\log(p_i / (1 - p_i))$ remain finite.
4. **Mini-Batch Size & $k$-NN Bandwidth ($\sigma$)**: With `batch_size = 10` (Section 5.1.2), `drop_last=True` prevents 2-sample remainder batches, and $k$ is clamped to $N - 1 = 9$ non-self neighbors inside `torch.no_grad()`.
5. **Eigenvalue Clamping**: $A_Z$ is symmetrized and eigenvalues are clamped to $\ge 10^{-12}$ before raising to $\alpha = 1.01$ to prevent `NaN` gradients from numerical roundoff.
6. **Single Split Demo**: Uses one stratified 80/20 train/test split (`beta = 0.05`) instead of the paper's 10-fold CV across 10 repeats and $\beta$ grid search.
