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


def main():
    set_seed()
    data = load_wine()
    X, y = data.data.astype(np.float32), data.target.astype(np.int64)

    # Three documented feature groups from the same Wine table (not separate modalities).
    view_columns = [[0, 1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

    train_views = [torch.tensor(X_train[:, cols]) for cols in view_columns]
    test_views = [torch.tensor(X_test[:, cols]) for cols in view_columns]
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    model = MvMDIB([len(c) for c in view_columns], num_classes=3)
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
        if (epoch + 1) % 25 == 0:
            print(f"Epoch {epoch+1:3d}/{epochs} | loss={total_loss/len(y_train_t):.4f}")

    model.eval()
    with torch.no_grad():
        logits, keep_probs, weights, _ = model(test_views)
        predictions = logits.argmax(dim=1).cpu().numpy()

    print("\nLearned view weights:")
    for i, weight in enumerate(weights.cpu().numpy(), 1):
        print(f"View {i}: {weight:.4f}")

    feature_names = data.feature_names
    print("\nSelected features (keep probability >= 0.5):")
    for i, (cols, probs) in enumerate(zip(view_columns, keep_probs), 1):
        selected = [feature_names[c] for c, q in zip(cols, probs.cpu().numpy()) if q >= 0.5]
        print(f"View {i}: {selected}")

    print("\nTest metrics:")
    print(f"Accuracy : {accuracy_score(y_test, predictions):.4f}")
    print(f"Precision: {precision_score(y_test, predictions, average='macro', zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_test, predictions, average='macro', zero_division=0):.4f}")
    print(f"F1-score : {f1_score(y_test, predictions, average='macro', zero_division=0):.4f}")


if __name__ == "__main__":
    main()
