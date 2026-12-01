import random
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from mv_mdib_model import MvMDIB, renyi_entropy_matrix


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# Three documented feature groups from the same Wine table (simulated multi-view data,
# not separate physical modalities).
WINE_VIEW_COLUMNS = [[0, 1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]
WINE_VIEW_NAMES = [
    "View 1 (Simulated: Cols 0-4)",
    "View 2 (Simulated: Cols 5-8)",
    "View 3 (Simulated: Cols 9-12)",
]


def _fit_and_predict_mv_mdib(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: list[str],
    random_state: int = 42,
    verbose: bool = False,
) -> dict:
    """Run Person 2's Mv-MDIB training loop on pre-split, pre-scaled arrays."""
    if len(feature_names) != 13:
        raise ValueError(
            f"Mv-MDIB Wine view grouping expects 13 features, got {len(feature_names)}."
        )

    set_seed(random_state)

    X_train_arr = np.asarray(X_train, dtype=np.float32)
    X_test_arr = np.asarray(X_test, dtype=np.float32)
    y_train_arr = np.asarray(y_train, dtype=np.int64)
    num_classes = int(np.max(y_train_arr)) + 1

    view_columns = WINE_VIEW_COLUMNS
    train_views = [torch.tensor(X_train_arr[:, cols]) for cols in view_columns]
    test_views = [torch.tensor(X_test_arr[:, cols]) for cols in view_columns]
    y_train_t = torch.tensor(y_train_arr, dtype=torch.long)

    model = MvMDIB([len(c) for c in view_columns], num_classes=num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    beta = 1e-3
    epochs = 150
    batch_size = 32

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(y_train_t))
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            batch_views = [v[idx] for v in train_views]
            logits, keep_probs, weights, representations = model(batch_views)
            ce = F.cross_entropy(logits, y_train_t[idx])
            entropy = sum(renyi_entropy_matrix(z) for z in representations)
            loss = ce + beta * entropy
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
        if verbose and (epoch + 1) % 25 == 0:
            print(f"Epoch {epoch+1:3d}/{epochs} | loss={total_loss/len(y_train_t):.4f}")

    model.eval()
    with torch.no_grad():
        logits, keep_probs, weights, _ = model(test_views)
        predictions = logits.argmax(dim=1).cpu().numpy()

    weights_np = weights.cpu().numpy()
    views_dict = {}
    view_weights_dict = {}
    feature_scores = {}
    selected_features = []

    for vname, cols, probs, w in zip(WINE_VIEW_NAMES, view_columns, keep_probs, weights_np):
        probs_np = probs.cpu().numpy()
        v_feats = [str(feature_names[c]) for c in cols]
        views_dict[vname] = v_feats
        view_weights_dict[vname] = float(w)
        for fname, q in zip(v_feats, probs_np):
            q_val = float(np.clip(q, 0.0, 1.0))
            feature_scores[fname] = q_val
            if q >= 0.5:
                selected_features.append(fname)

    return {
        "predictions": predictions,
        "weights": weights_np,
        "keep_probs": keep_probs,
        "views": views_dict,
        "view_weights": view_weights_dict,
        "feature_scores": feature_scores,
        "selected_features": selected_features,
    }


def train_mv_mdib(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: list[str],
    random_state: int = 42,
) -> dict:
    """Dashboard integration entry point using pre-split, pre-scaled arrays."""
    run_out = _fit_and_predict_mv_mdib(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        feature_names=list(feature_names),
        random_state=random_state,
        verbose=False,
    )
    return {
        "y_pred": [int(label) for label in run_out["predictions"].tolist()],
        "views": run_out["views"],
        "view_weights": run_out["view_weights"],
        "feature_scores": run_out["feature_scores"],
        "selected_features": run_out["selected_features"],
    }


def main():
    data = load_wine()
    X, y = data.data.astype(np.float32), data.target.astype(np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

    feature_names = list(data.feature_names)
    run_out = _fit_and_predict_mv_mdib(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        feature_names=feature_names,
        random_state=42,
        verbose=True,
    )
    predictions = run_out["predictions"]
    weights = run_out["weights"]
    keep_probs = run_out["keep_probs"]

    print("\nLearned view weights:")
    for i, weight in enumerate(weights, 1):
        print(f"View {i}: {weight:.4f}")

    print("\nSelected features (keep probability >= 0.5):")
    for i, (cols, probs) in enumerate(zip(WINE_VIEW_COLUMNS, keep_probs), 1):
        selected = [feature_names[c] for c, q in zip(cols, probs.cpu().numpy()) if q >= 0.5]
        print(f"View {i}: {selected}")

    print("\nTest metrics:")
    print(f"Accuracy : {accuracy_score(y_test, predictions):.4f}")
    print(f"Precision: {precision_score(y_test, predictions, average='macro', zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_test, predictions, average='macro', zero_division=0):.4f}")
    print(f"F1-score : {f1_score(y_test, predictions, average='macro', zero_division=0):.4f}")


if __name__ == "__main__":
    main()
