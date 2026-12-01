"""Baseline model, metrics computation, lazy loading, and output validation.

This module:
1. Trains and evaluates the Logistic Regression baseline on all scaled features.
2. Computes consistent classification metrics (Accuracy, Macro Precision,
   Macro Recall, Macro F1) and confusion matrices for every model.
3. Validates outputs returned by mdib_model.py and mv_mdib_model.py.
4. Lazily imports optional student model files via importlib without requiring
   them at app startup.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import sys
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> Dict[str, Any]:
    """Compute standard multi-class classification metrics and confusion matrix."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    labels = list(range(len(class_names)))

    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "macro_precision": float(
            precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(y_true_arr, y_pred_arr, labels=labels),
    }


def run_baseline_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: Sequence[str],
    class_names: Sequence[str],
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train LogisticRegression(max_iter=1000, random_state=42) on all features."""
    clf = LogisticRegression(max_iter=1000, random_state=random_state)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    metrics = compute_classification_metrics(y_test, y_pred, class_names)
    return {
        "model_name": "Baseline (Logistic Regression)",
        "y_pred": y_pred.tolist(),
        "selected_features": list(feature_names),
        "rejected_features": [],
        "n_features_used": len(feature_names),
        **metrics,
    }


def _is_real_number(value: Any) -> bool:
    """Return True if value is a finite int/float (and explicitly not a bool)."""
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, (int, float, np.integer, np.floating)):
        return math.isfinite(float(value))
    return False


def _is_strict_int(value: Any) -> bool:
    """Return True if value is an integer (not bool, float, or string)."""
    if isinstance(value, (bool, np.bool_)):
        return False
    return isinstance(value, (int, np.integer))


def _validate_common_outputs(
    output: Any,
    n_test: int,
    feature_names: Sequence[str],
    n_classes: int,
    model_label: str,
) -> Tuple[List[int], Dict[str, float], List[str]]:
    """Validate y_pred, feature_scores, and selected_features shared by models."""
    if not isinstance(output, dict):
        raise ValueError(f"{model_label} must return a dict, got {type(output).__name__}.")

    required_keys = {"y_pred", "feature_scores", "selected_features"}
    missing = required_keys - set(output.keys())
    if missing:
        raise ValueError(f"{model_label} output is missing required keys: {sorted(missing)}.")

    # 1. Validate y_pred
    raw_y_pred = output["y_pred"]
    if isinstance(raw_y_pred, np.ndarray):
        if raw_y_pred.ndim != 1:
            raise ValueError(f"{model_label} 'y_pred' must be 1-dimensional.")
        y_pred_list = raw_y_pred.tolist()
    elif isinstance(raw_y_pred, (list, tuple)):
        y_pred_list = list(raw_y_pred)
    else:
        raise ValueError(
            f"{model_label} 'y_pred' must be a list, tuple, or 1D NumPy array."
        )

    if len(y_pred_list) != n_test:
        raise ValueError(
            f"{model_label} 'y_pred' has length {len(y_pred_list)}, expected {n_test}."
        )

    valid_labels = set(range(n_classes))
    cleaned_y_pred: List[int] = []
    for idx, label in enumerate(y_pred_list):
        if not _is_strict_int(label):
            raise ValueError(
                f"{model_label} 'y_pred[{idx}]' must be an integer class label, "
                f"got {type(label).__name__} ({label!r})."
            )
        int_label = int(label)
        if int_label not in valid_labels:
            raise ValueError(
                f"{model_label} 'y_pred[{idx}]'={int_label} is not in valid labels {sorted(valid_labels)}."
            )
        cleaned_y_pred.append(int_label)

    # 2. Validate feature_scores
    raw_scores = output["feature_scores"]
    if not isinstance(raw_scores, dict):
        raise ValueError(f"{model_label} 'feature_scores' must be a dict.")

    expected_features = set(feature_names)
    provided_features = set(raw_scores.keys())
    if provided_features != expected_features:
        missing_f = sorted(expected_features - provided_features)
        extra_f = sorted(provided_features - expected_features)
        raise ValueError(
            f"{model_label} 'feature_scores' keys do not match feature_names. "
            f"Missing: {missing_f}, Unknown: {extra_f}."
        )

    cleaned_scores: Dict[str, float] = {}
    for fname in feature_names:
        score = raw_scores[fname]
        if not _is_real_number(score):
            raise ValueError(
                f"{model_label} feature score for '{fname}' must be a finite number, "
                f"got {score!r}."
            )
        fscore = float(score)
        if fscore < 0.0 or fscore > 1.0:
            raise ValueError(
                f"{model_label} feature score for '{fname}'={fscore} must be in [0, 1]."
            )
        cleaned_scores[fname] = fscore

    # 3. Validate selected_features
    raw_selected = output["selected_features"]
    if not isinstance(raw_selected, (list, tuple)):
        raise ValueError(f"{model_label} 'selected_features' must be a list of feature names.")

    cleaned_selected: List[str] = []
    seen_selected = set()
    for fname in raw_selected:
        if not isinstance(fname, str) or fname not in expected_features:
            raise ValueError(
                f"{model_label} 'selected_features' contains unknown feature {fname!r}."
            )
        if fname in seen_selected:
            raise ValueError(
                f"{model_label} 'selected_features' contains duplicate feature '{fname}'."
            )
        seen_selected.add(fname)
        cleaned_selected.append(fname)

    return cleaned_y_pred, cleaned_scores, cleaned_selected


def validate_mdib_output(
    output: Any,
    n_test: int,
    feature_names: Sequence[str],
    n_classes: int = 3,
) -> Dict[str, Any]:
    """Validate output dictionary from mdib_model.train_mdib and return normalized copy."""
    y_pred, feature_scores, selected_features = _validate_common_outputs(
        output=output,
        n_test=n_test,
        feature_names=feature_names,
        n_classes=n_classes,
        model_label="MDIB",
    )
    selected_set = set(selected_features)
    rejected_features = [f for f in feature_names if f not in selected_set]

    return {
        "y_pred": y_pred,
        "feature_scores": feature_scores,
        "selected_features": selected_features,
        "rejected_features": rejected_features,
    }


def validate_mv_mdib_output(
    output: Any,
    n_test: int,
    feature_names: Sequence[str],
    n_classes: int = 3,
) -> Dict[str, Any]:
    """Validate output dictionary from mv_mdib_model.train_mv_mdib."""
    y_pred, feature_scores, selected_features = _validate_common_outputs(
        output=output,
        n_test=n_test,
        feature_names=feature_names,
        n_classes=n_classes,
        model_label="Mv-MDIB",
    )

    extra_keys = {"views", "view_weights"} - set(output.keys())
    if extra_keys:
        raise ValueError(f"Mv-MDIB output is missing required keys: {sorted(extra_keys)}.")

    raw_views = output["views"]
    raw_weights = output["view_weights"]
    if not isinstance(raw_views, dict) or len(raw_views) == 0:
        raise ValueError("Mv-MDIB 'views' must be a non-empty dict.")
    if not isinstance(raw_weights, dict):
        raise ValueError("Mv-MDIB 'view_weights' must be a dict.")

    if set(raw_views.keys()) != set(raw_weights.keys()):
        raise ValueError(
            "Mv-MDIB 'views' and 'view_weights' must have the exact same view names."
        )

    expected_features = set(feature_names)
    assigned_features = set()
    cleaned_views: Dict[str, List[str]] = {}

    for view_name, view_feats in raw_views.items():
        if not isinstance(view_name, str) or not view_name.strip():
            raise ValueError("Mv-MDIB view names must be non-empty strings.")
        if not isinstance(view_feats, (list, tuple)) or len(view_feats) == 0:
            raise ValueError(
                f"Mv-MDIB view '{view_name}' must map to a non-empty list of features."
            )
        cleaned_view_feats: List[str] = []
        for fname in view_feats:
            if not isinstance(fname, str) or fname not in expected_features:
                raise ValueError(
                    f"Mv-MDIB view '{view_name}' contains unknown feature {fname!r}."
                )
            if fname in assigned_features:
                raise ValueError(
                    f"Mv-MDIB feature '{fname}' appears in multiple views or is duplicated."
                )
            assigned_features.add(fname)
            cleaned_view_feats.append(fname)
        cleaned_views[view_name] = cleaned_view_feats

    if assigned_features != expected_features:
        missing_in_views = sorted(expected_features - assigned_features)
        raise ValueError(
            f"Mv-MDIB 'views' must cover all features. Missing: {missing_in_views}."
        )

    cleaned_weights: Dict[str, float] = {}
    weight_sum = 0.0
    for view_name in cleaned_views:
        w = raw_weights[view_name]
        if not _is_real_number(w):
            raise ValueError(
                f"Mv-MDIB view weight for '{view_name}' must be a finite number, got {w!r}."
            )
        fw = float(w)
        if fw < 0.0:
            raise ValueError(
                f"Mv-MDIB view weight for '{view_name}'={fw} must be non-negative."
            )
        cleaned_weights[view_name] = fw
        weight_sum += fw

    if abs(weight_sum - 1.0) > 1e-4:
        raise ValueError(
            f"Mv-MDIB 'view_weights' must sum to 1.0 (got {weight_sum:.6f})."
        )

    selected_set = set(selected_features)
    rejected_features = [f for f in feature_names if f not in selected_set]

    return {
        "y_pred": y_pred,
        "views": cleaned_views,
        "view_weights": cleaned_weights,
        "feature_scores": feature_scores,
        "selected_features": selected_features,
        "rejected_features": rejected_features,
    }


def is_model_file_present(module_name: str) -> bool:
    """Check whether an optional model module can be found without importing it."""
    importlib.invalidate_caches()
    return importlib.util.find_spec(module_name) is not None


def get_model_status(
    module_name: str,
    trained_result: Dict[str, Any] | None,
    error_message: str | None,
) -> str:
    """Return one of: 'Awaiting', 'Ready', 'Trained', or 'Error'."""
    if not is_model_file_present(module_name):
        return "Awaiting"
    if error_message:
        return "Error"
    if trained_result is not None:
        return "Trained"
    return "Ready"


def run_optional_model(
    model_key: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: Sequence[str],
    class_names: Sequence[str],
    random_state: int = 42,
) -> Dict[str, Any]:
    """Lazily import and run MDIB or Mv-MDIB, validate outputs, and compute metrics.

    Raises
    ------
    FileNotFoundError
        If the optional module file does not exist yet.
    Exception
        Any real import, runtime, or validation error if the file exists but fails.
    """
    if model_key == "mdib":
        module_name = "mdib_model"
        func_name = "train_mdib"
        validator = validate_mdib_output
        display_name = "MDIB"
    elif model_key == "mv_mdib":
        module_name = "mv_mdib_model"
        func_name = "train_mv_mdib"
        validator = validate_mv_mdib_output
        display_name = "Mv-MDIB"
    else:
        raise ValueError(f"Unknown model_key: {model_key!r}")

    if not is_model_file_present(module_name):
        raise FileNotFoundError(
            f"Optional file '{module_name}.py' is not present in the project folder."
        )

    # Import (or reload if already loaded) so newly edited model code is picked up.
    if module_name in sys.modules:
        module = importlib.reload(sys.modules[module_name])
    else:
        module = importlib.import_module(module_name)

    if not hasattr(module, func_name):
        raise AttributeError(
            f"Module '{module_name}.py' does not define required function '{func_name}'."
        )

    train_fn = getattr(module, func_name)
    raw_output = train_fn(
        X_train,
        y_train,
        X_test,
        list(feature_names),
        random_state=random_state,
    )

    validated = validator(
        output=raw_output,
        n_test=len(y_test),
        feature_names=feature_names,
        n_classes=len(class_names),
    )

    metrics = compute_classification_metrics(y_test, validated["y_pred"], class_names)
    return {
        "model_name": display_name,
        "n_features_used": len(validated["selected_features"]),
        **validated,
        **metrics,
    }


def build_comparison_dataframe(
    baseline_result: Dict[str, Any] | None,
    mdib_result: Dict[str, Any] | None,
    mv_mdib_result: Dict[str, Any] | None,
) -> pd.DataFrame:
    """Build the Results & Comparison summary table with 'Pending' for missing models."""
    rows = []
    entries = [
        ("Baseline (LogReg)", baseline_result),
        ("MDIB", mdib_result),
        ("Mv-MDIB", mv_mdib_result),
    ]

    for label, res in entries:
        if res is None:
            rows.append(
                {
                    "Method": label,
                    "Status": "Pending",
                    "Features Used": "Pending",
                    "Accuracy": "Pending",
                    "Macro Precision": "Pending",
                    "Macro Recall": "Pending",
                    "Macro F1": "Pending",
                }
            )
        else:
            rows.append(
                {
                    "Method": label,
                    "Status": "Evaluated",
                    "Features Used": int(res["n_features_used"]),
                    "Accuracy": round(float(res["accuracy"]), 4),
                    "Macro Precision": round(float(res["macro_precision"]), 4),
                    "Macro Recall": round(float(res["macro_recall"]), 4),
                    "Macro F1": round(float(res["macro_f1"]), 4),
                }
            )

    return pd.DataFrame(rows)
