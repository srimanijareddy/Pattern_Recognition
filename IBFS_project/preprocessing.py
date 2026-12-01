"""Data loading, train/test splitting, and scaling for the Wine dataset.

This module is the single source of truth for preparing the Wine dataset.
All models (Baseline, MDIB, and Mv-MDIB) receive the exact same 80:20
stratified split and StandardScaler transformation fitted only on the
training split to prevent data leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Suggested feature grouping into 3 views for the Mv-MDIB demonstration.
# Wine is originally a single-view dataset; this split is a team choice
# that Person 2 may adjust inside mv_mdib_model.py.
SUGGESTED_WINE_VIEWS: Dict[str, List[str]] = {
    "Composition": [
        "alcohol",
        "malic_acid",
        "ash",
        "alcalinity_of_ash",
        "magnesium",
        "proline",
    ],
    "Phenolics": [
        "total_phenols",
        "flavanoids",
        "nonflavanoid_phenols",
        "proanthocyanins",
        "od280/od315_of_diluted_wines",
    ],
    "Colour": [
        "color_intensity",
        "hue",
    ],
}


@dataclass
class PreparedWineData:
    """Container holding raw tables, splits, scaled arrays, and metadata."""

    X_raw_df: pd.DataFrame
    df_full: pd.DataFrame
    feature_names: List[str]
    class_names: List[str]
    y_all: np.ndarray
    X_train_raw: np.ndarray
    X_test_raw: np.ndarray
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler
    missing_counts: pd.Series
    summary_stats: pd.DataFrame
    class_distribution: pd.DataFrame


def prepare_wine_data(
    test_size: float = 0.2,
    random_state: int = 42,
) -> PreparedWineData:
    """Load sklearn's Wine dataset, split 80:20 stratified, and scale safely.

    Parameters
    ----------
    test_size : float
        Fraction of samples assigned to the test set (default 0.2 for 80:20).
    random_state : int
        Random seed for reproducible stratified splitting (default 42).

    Returns
    -------
    PreparedWineData
        Dataclass containing unscaled/scaled arrays, scaler, and summary tables.
    """
    wine = load_wine(as_frame=True)
    X_raw_df = wine.data.copy()
    y_all = wine.target.to_numpy(dtype=int)
    feature_names = list(wine.feature_names)
    class_names = [str(name) for name in wine.target_names]

    # Build a readable full DataFrame for Dataset Explorer previews.
    df_full = X_raw_df.copy()
    df_full["target"] = y_all
    df_full["class_name"] = [class_names[idx] for idx in y_all]

    missing_counts = X_raw_df.isna().sum()
    summary_stats = X_raw_df.describe().T

    # Perform an 80:20 stratified split before any scaling.
    X_values = X_raw_df.to_numpy(dtype=float)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_values,
        y_all,
        test_size=test_size,
        stratify=y_all,
        random_state=random_state,
    )

    # Fit StandardScaler ONLY on the training split to avoid test leakage.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    # Compute class counts across Full, Train, and Test splits.
    rows = []
    for idx, cname in enumerate(class_names):
        rows.append(
            {
                "Class Index": idx,
                "Class Name": cname,
                "Full Dataset": int(np.sum(y_all == idx)),
                "Train Split": int(np.sum(y_train == idx)),
                "Test Split": int(np.sum(y_test == idx)),
            }
        )
    class_distribution = pd.DataFrame(rows)

    return PreparedWineData(
        X_raw_df=X_raw_df,
        df_full=df_full,
        feature_names=feature_names,
        class_names=class_names,
        y_all=y_all,
        X_train_raw=X_train_raw,
        X_test_raw=X_test_raw,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        scaler=scaler,
        missing_counts=missing_counts,
        summary_stats=summary_stats,
        class_distribution=class_distribution,
    )
