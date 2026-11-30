"""
Training and evaluation script for single-view MDIB on the Scikit-learn Wine dataset.

Reference:
    Q. Zhang, M. Lu, S. Yu, J. Xin, B. Chen,
    "An information bottleneck approach for feature selection,"
    Pattern Recognition 164 (2025) 111564.
"""

import os

# Avoid OpenMP duplicate DLL error on Windows when mixing Anaconda MKL and PyTorch.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_wine
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from mdib_model import MDIB, mdib_loss


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for reproducibility across runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_and_preprocess_wine(test_size: float = 0.2, seed: int = 42):
    """Load Wine dataset, perform stratified split, and standardize without leakage."""
    wine = load_wine()
    X = wine.data
    y = wine.target
    feature_names = list(wine.feature_names)
    class_names = list(wine.target_names)

    # Stratified split preserves class proportions in train and test sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=seed,
    )

    # Fit StandardScaler ONLY on training data to prevent data leakage.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, feature_names, class_names


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute actual classification metrics and confusion matrix."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }


def save_training_loss_plot(history: dict, out_path: Path) -> None:
    """Plot total MDIB loss, cross-entropy loss, and weighted entropy term across epochs."""
    epochs = range(1, len(history["total_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["total_loss"], label="Total Loss (CE + beta*H(Z))", color="#1f77b4", linewidth=2)
    axes[0].plot(epochs, history["ce_loss"], label="Cross-Entropy Loss", color="#ff7f0e", linestyle="--")
    axes[0].set_title("MDIB Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history["h_z"], label="Matrix Renyi Entropy H(Z)", color="#2ca02c", linewidth=2)
    axes[1].set_title("Latent Representation Entropy H(Z)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("H(Z) (bits)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def save_feature_selection_plot(df_features: pd.DataFrame, threshold: float, out_path: Path) -> None:
    """Plot learned keep probabilities (1 - p_i) with the selection threshold."""
    df_sorted = df_features.sort_values("keep_probability", ascending=True)
    colors = ["#2ca02c" if sel else "#b0b0b0" for sel in df_sorted["selected"]]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(df_sorted["feature_name"], df_sorted["keep_probability"], color=colors)
    ax.axvline(threshold, color="#d62728", linestyle="--", linewidth=1.8, label=f"Selection Threshold (1 - p > {threshold})")

    for bar, val in zip(bars, df_sorted["keep_probability"]):
        ax.text(
            min(val + 0.015, 1.02),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            fontsize=8.5,
        )

    ax.set_xlim(0.0, 1.12)
    ax.set_xlabel("Learned Keep Probability (1 - p_i)")
    ax.set_title("MDIB Feature Selection on Wine Dataset")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def save_confusion_matrix_plot(cm: np.ndarray, class_names: list, title: str, out_path: Path) -> None:
    """Save a readable heatmap of the test confusion matrix."""
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=11,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    # Paper hyperparameters (Section 4.4 & Section 5.1.2)
    seed = 42
    epochs = 300
    batch_size = 10
    learning_rate = 1e-3
    lr_decay_step = 80
    lr_decay_gamma = 0.5
    alpha = 1.01
    beta = 0.05
    k_neighbors = 10
    concrete_temp = 0.2
    keep_threshold = 0.5

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load and preprocess Wine dataset without data leakage
    X_train, X_test, y_train, y_test, feature_names, class_names = load_and_preprocess_wine(
        test_size=0.2,
        seed=seed,
    )
    num_features = X_train.shape[1]
    num_classes = len(class_names)

    print("=== Dataset Summary (Wine) ===")
    print(f"Total samples : {len(X_train) + len(X_test)}")
    print(f"Train samples : {len(X_train)} | Test samples: {len(X_test)}")
    print(f"Features ({num_features}) : {feature_names}")
    print(f"Classes ({num_classes})   : {class_names}\n")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    # drop_last=True avoids tiny remainder batches (e.g. 2 samples) in Gram matrix estimation.
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    X_test_tensor = torch.tensor(X_test, dtype=torch.float32, device=device)

    # 2. Initialize MDIB model, optimizer, and LR scheduler
    model = MDIB(
        num_features=num_features,
        num_classes=num_classes,
        temperature=concrete_temp,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=lr_decay_step,
        gamma=lr_decay_gamma,
    )

    # 3. Training loop (Algorithm 1)
    history = {"total_loss": [], "ce_loss": [], "h_z": []}

    print("=== Training MDIB ===")
    print(
        f"Config: epochs={epochs}, batch_size={batch_size}, lr={learning_rate}, "
        f"beta={beta}, alpha={alpha}, temp={concrete_temp}, device={device}"
    )

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_total = 0.0
        epoch_ce = 0.0
        epoch_hz = 0.0
        num_batches = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits, z, _ = model(x_batch)
            total_loss, ce_loss, h_z = mdib_loss(
                logits,
                y_batch,
                z,
                beta=beta,
                alpha=alpha,
                k=k_neighbors,
            )
            total_loss.backward()
            optimizer.step()

            epoch_total += total_loss.item()
            epoch_ce += ce_loss.item()
            epoch_hz += h_z.item()
            num_batches += 1

        scheduler.step()

        avg_total = epoch_total / num_batches
        avg_ce = epoch_ce / num_batches
        avg_hz = epoch_hz / num_batches
        history["total_loss"].append(avg_total)
        history["ce_loss"].append(avg_ce)
        history["h_z"].append(avg_hz)

        if epoch == 1 or epoch % 30 == 0 or epoch == epochs:
            current_lr = scheduler.get_last_lr()[0]
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Total Loss: {avg_total:.4f} | "
                f"CE Loss: {avg_ce:.4f} | "
                f"H(Z): {avg_hz:.4f} | "
                f"LR: {current_lr:.6f}"
            )

    # 4. Evaluate on test set
    model.eval()
    with torch.no_grad():
        logits_soft, _, _ = model(X_test_tensor)
        y_pred_soft = torch.argmax(logits_soft, dim=1).cpu().numpy()

        hard_mask = model.get_selected_mask(threshold=keep_threshold).to(device)
        # Fallback if threshold eliminates all features: keep top feature so forward pass stays valid.
        if hard_mask.sum().item() == 0:
            top_idx = int(torch.argmax(model.get_keep_probabilities()).item())
            hard_mask[top_idx] = 1.0

        logits_hard, _, _ = model(X_test_tensor, hard_mask=hard_mask)
        y_pred_hard = torch.argmax(logits_hard, dim=1).cpu().numpy()

    metrics_soft = evaluate_predictions(y_test, y_pred_soft)
    metrics_hard = evaluate_predictions(y_test, y_pred_hard)

    # 5. Extract learned mask probabilities and selected features
    dropout_probs = model.get_dropout_probabilities().cpu().numpy()
    keep_probs = model.get_keep_probabilities().cpu().numpy()
    selected_flags = keep_probs > keep_threshold

    df_features = pd.DataFrame(
        {
            "feature_name": feature_names,
            "dropout_prob_p": dropout_probs,
            "keep_probability": keep_probs,
            "selected": selected_flags,
        }
    ).sort_values("keep_probability", ascending=False).reset_index(drop=True)

    selected_features = df_features.loc[df_features["selected"], "feature_name"].tolist()

    print("\n=== Learned Feature Mask Probabilities ===")
    print(f"Selection rule: keep_probability (1 - p_i) > {keep_threshold}")
    print(df_features.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nSelected Features ({len(selected_features)}/{num_features}): {selected_features}")

    print("\n=== Test Classification Metrics (Soft-Masked MDIB) ===")
    print(f"Accuracy           : {metrics_soft['accuracy']:.4f}")
    print(f"Precision (Macro)  : {metrics_soft['precision_macro']:.4f}")
    print(f"Recall (Macro)     : {metrics_soft['recall_macro']:.4f}")
    print(f"F1-Score (Macro)   : {metrics_soft['f1_macro']:.4f}")
    print(f"Precision (Weight) : {metrics_soft['precision_weighted']:.4f}")
    print(f"Recall (Weight)    : {metrics_soft['recall_weighted']:.4f}")
    print(f"F1-Score (Weight)  : {metrics_soft['f1_weighted']:.4f}")
    print("\nConfusion Matrix (Soft-Masked):")
    print(metrics_soft["confusion_matrix"])
    print("\nClassification Report (Soft-Masked):")
    print(classification_report(y_test, y_pred_soft, target_names=class_names, digits=4, zero_division=0))

    print(f"=== Test Classification Metrics (Hard-Masked Selected Subset: {len(selected_features)} features) ===")
    print(f"Accuracy           : {metrics_hard['accuracy']:.4f}")
    print(f"Precision (Macro)  : {metrics_hard['precision_macro']:.4f}")
    print(f"Recall (Macro)     : {metrics_hard['recall_macro']:.4f}")
    print(f"F1-Score (Macro)   : {metrics_hard['f1_macro']:.4f}")
    print("\nConfusion Matrix (Hard-Masked Selected Subset):")
    print(metrics_hard["confusion_matrix"])

    # 6. Save CSV, text summary, and plots to results/
    df_features.to_csv(results_dir / "feature_mask_probabilities.csv", index=False)

    summary_text = (
        "MDIB Single-View Experiment Results (Wine Dataset)\n"
        "==================================================\n"
        f"Hyperparameters: epochs={epochs}, batch_size={batch_size}, lr={learning_rate}, "
        f"beta={beta}, alpha={alpha}, concrete_temp={concrete_temp}, threshold={keep_threshold}\n"
        f"Final Train Loss: total={history['total_loss'][-1]:.4f}, "
        f"ce={history['ce_loss'][-1]:.4f}, H(Z)={history['h_z'][-1]:.4f}\n\n"
        f"Selected Features ({len(selected_features)}/{num_features}): {selected_features}\n\n"
        "Test Metrics (Soft-Masked MDIB):\n"
        f"  Accuracy          : {metrics_soft['accuracy']:.4f}\n"
        f"  Precision (Macro) : {metrics_soft['precision_macro']:.4f}\n"
        f"  Recall (Macro)    : {metrics_soft['recall_macro']:.4f}\n"
        f"  F1-Score (Macro)  : {metrics_soft['f1_macro']:.4f}\n"
        f"  Confusion Matrix  :\n{metrics_soft['confusion_matrix']}\n\n"
        f"Test Metrics (Hard-Masked Selected Subset, {len(selected_features)} features):\n"
        f"  Accuracy          : {metrics_hard['accuracy']:.4f}\n"
        f"  Precision (Macro) : {metrics_hard['precision_macro']:.4f}\n"
        f"  Recall (Macro)    : {metrics_hard['recall_macro']:.4f}\n"
        f"  F1-Score (Macro)  : {metrics_hard['f1_macro']:.4f}\n"
        f"  Confusion Matrix  :\n{metrics_hard['confusion_matrix']}\n"
    )
    (results_dir / "metrics_summary.txt").write_text(summary_text, encoding="utf-8")

    save_training_loss_plot(history, results_dir / "training_loss.png")
    save_feature_selection_plot(df_features, keep_threshold, results_dir / "feature_selection.png")
    save_confusion_matrix_plot(
        metrics_soft["confusion_matrix"],
        class_names,
        "Confusion Matrix (MDIB Test Set)",
        results_dir / "confusion_matrix.png",
    )
    save_confusion_matrix_plot(
        metrics_hard["confusion_matrix"],
        class_names,
        f"Confusion Matrix (Selected {len(selected_features)} Features)",
        results_dir / "confusion_matrix_selected_features.png",
    )

    print(f"\nSaved all results and plots to: {results_dir.resolve()}")


if __name__ == "__main__":
    main()
