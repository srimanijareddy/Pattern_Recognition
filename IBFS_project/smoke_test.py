r"""Automated smoke tests for the IBFS Streamlit research demo.

Run with plain Python (no pytest required):
    .\.venv\Scripts\python.exe smoke_test.py
"""

from __future__ import annotations

import numpy as np
from streamlit.testing.v1 import AppTest

from evaluation import (
    is_model_file_present,
    run_baseline_logistic_regression,
    run_optional_model,
    validate_mdib_output,
    validate_mv_mdib_output,
)
from preprocessing import SUGGESTED_WINE_VIEWS, prepare_wine_data


def _collect_all_text(at: AppTest) -> str:
    """Collect visible text across markdown, info/warning/error/success, and tables."""
    parts = []
    for elem in at.markdown:
        parts.append(str(elem.value))
    for elem in at.info:
        parts.append(str(elem.value))
    for elem in at.warning:
        parts.append(str(elem.value))
    for elem in at.error:
        parts.append(str(elem.value))
    for elem in at.success:
        parts.append(str(elem.value))
    for elem in at.title:
        parts.append(str(elem.value))
    for elem in at.subheader:
        parts.append(str(elem.value))
    for elem in at.caption:
        parts.append(str(elem.value))
    for elem in at.dataframe:
        parts.append(elem.value.to_string())
    return "\n".join(parts)


def test_preprocessing() -> None:
    """Check shapes, stratified split counts, and training-only scaling."""
    data = prepare_wine_data(test_size=0.2, random_state=42)

    assert data.X_raw_df.shape == (178, 13), f"Expected (178, 13), got {data.X_raw_df.shape}"
    assert len(data.class_names) == 3, f"Expected 3 classes, got {len(data.class_names)}"
    assert data.X_train.shape == (142, 13), f"Expected (142, 13), got {data.X_train.shape}"
    assert data.X_test.shape == (36, 13), f"Expected (36, 13), got {data.X_test.shape}"
    assert len(data.y_train) == 142
    assert len(data.y_test) == 36

    # Training data mean ~ 0 and std ~ 1 after scaling
    train_means = np.mean(data.X_train, axis=0)
    train_stds = np.std(data.X_train, axis=0)
    assert np.allclose(train_means, 0.0, atol=1e-7), f"Train means not ~0: {train_means}"
    assert np.allclose(train_stds, 1.0, atol=1e-7), f"Train stds not ~1: {train_stds}"

    # Verify scaler was fitted on training data only (not full dataset)
    raw_train_means = np.mean(data.X_train_raw, axis=0)
    raw_full_means = np.mean(data.X_raw_df.to_numpy(dtype=float), axis=0)
    assert np.allclose(data.scaler.mean_, raw_train_means, atol=1e-10), (
        "Scaler mean does not match training split mean"
    )
    assert not np.allclose(data.scaler.mean_, raw_full_means, atol=1e-6), (
        "Scaler mean unexpectedly matches full dataset mean"
    )
    print("[PASS] test_preprocessing")


def test_baseline() -> None:
    """Check Logistic Regression baseline runs and produces valid [0, 1] metrics."""
    data = prepare_wine_data(test_size=0.2, random_state=42)
    res = run_baseline_logistic_regression(
        X_train=data.X_train,
        y_train=data.y_train,
        X_test=data.X_test,
        y_test=data.y_test,
        feature_names=data.feature_names,
        class_names=data.class_names,
        random_state=42,
    )

    for metric_key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        val = res[metric_key]
        assert 0.0 <= val <= 1.0, f"{metric_key}={val} outside [0, 1]"
    assert res["n_features_used"] == 13
    assert res["confusion_matrix"].shape == (3, 3)
    print(f"[PASS] test_baseline (accuracy={res['accuracy']:.4f})")


def test_output_validation() -> None:
    """Check in-memory validation accepts valid dicts and rejects malformed ones."""
    data = prepare_wine_data(test_size=0.2, random_state=42)
    fnames = data.feature_names
    n_test = len(data.y_test)

    # Valid MDIB dictionary (in-memory only)
    valid_mdib = {
        "y_pred": [0] * n_test,
        "feature_scores": {f: 0.5 for f in fnames},
        "selected_features": fnames[:5],
    }
    validated_mdib = validate_mdib_output(valid_mdib, n_test=n_test, feature_names=fnames)
    assert len(validated_mdib["rejected_features"]) == len(fnames) - 5

    # Invalid MDIB cases
    bad_mdib_cases = [
        {**valid_mdib, "y_pred": [0] * (n_test - 1)},  # wrong length
        {**valid_mdib, "y_pred": [99] + [0] * (n_test - 1)},  # invalid class label
        {**valid_mdib, "y_pred": [0.5] + [0] * (n_test - 1)},  # non-integer label
        {**valid_mdib, "feature_scores": {**valid_mdib["feature_scores"], fnames[0]: 1.5}},  # score > 1
        {**valid_mdib, "feature_scores": {f: 0.5 for f in fnames[:-1]}},  # missing feature
        {**valid_mdib, "selected_features": ["not_a_real_feature"]},  # unknown feature
    ]
    for idx, bad in enumerate(bad_mdib_cases):
        try:
            validate_mdib_output(bad, n_test=n_test, feature_names=fnames)
            raise AssertionError(f"Expected ValueError for bad_mdib_cases[{idx}]")
        except ValueError:
            pass

    # Valid Mv-MDIB dictionary (in-memory only)
    valid_mv = {
        "y_pred": [1] * n_test,
        "views": SUGGESTED_WINE_VIEWS,
        "view_weights": {"Composition": 0.5, "Phenolics": 0.3, "Colour": 0.2},
        "feature_scores": {f: 0.6 for f in fnames},
        "selected_features": fnames[:6],
    }
    validated_mv = validate_mv_mdib_output(valid_mv, n_test=n_test, feature_names=fnames)
    assert abs(sum(validated_mv["view_weights"].values()) - 1.0) < 1e-6

    # Invalid Mv-MDIB cases
    bad_mv_cases = [
        {**valid_mv, "view_weights": {"Composition": 0.5, "Phenolics": 0.5, "Colour": 0.5}},  # sum != 1
        {**valid_mv, "view_weights": {"Composition": -0.1, "Phenolics": 0.6, "Colour": 0.5}},  # negative weight
        {**valid_mv, "view_weights": {"WrongView": 1.0}},  # mismatched view keys
    ]
    for idx, bad in enumerate(bad_mv_cases):
        try:
            validate_mv_mdib_output(bad, n_test=n_test, feature_names=fnames)
            raise AssertionError(f"Expected ValueError for bad_mv_cases[{idx}]")
        except ValueError:
            pass

    print("[PASS] test_output_validation")


def test_app_pages_and_missing_models() -> None:
    """Render all 5 pages with AppTest, click buttons, and verify missing-model messages."""
    at = AppTest.from_file("app.py", default_timeout=120)
    at.run()
    assert not at.exception, f"App raised exception on startup: {at.exception}"

    pages = [
        "Home",
        "Dataset Explorer",
        "MDIB",
        "Mv-MDIB",
        "Results and Comparison",
    ]
    mdib_present = is_model_file_present("mdib_model")
    mv_present = is_model_file_present("mv_mdib_model")

    for page in pages:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"Exception on page '{page}': {at.exception}"
        text = _collect_all_text(at)

        if page == "Home":
            assert "Information Bottleneck Feature Selection" in text
        elif page == "Dataset Explorer":
            assert "178" in text and "13" in text
        elif page == "MDIB":
            if not mdib_present:
                assert "Model awaiting integration" in text
                assert "Pending" in text
                # Clicking Train MDIB when missing should still stay clean
                at.button(key="btn_train_mdib").click().run()
                assert not at.exception
                assert "Model awaiting integration" in _collect_all_text(at)
            else:
                # Click Train MDIB with the real model integrated
                at.button(key="btn_train_mdib").click().run()
                assert not at.exception, f"MDIB training raised exception: {at.exception}"
                assert not at.error, f"MDIB page displayed error: {[e.value for e in at.error]}"
                mdib_text = _collect_all_text(at)
                assert "Selected Features" in mdib_text
                assert "Rejected Features" in mdib_text
        elif page == "Mv-MDIB":
            assert "simulated multi-view data" in text.lower()
            if not mv_present:
                assert "Model awaiting integration" in text
                assert "Pending" in text
                at.button(key="btn_train_mv_mdib").click().run()
                assert not at.exception
                assert "Model awaiting integration" in _collect_all_text(at)
            else:
                at.button(key="btn_train_mv_mdib").click().run()
                assert not at.exception, f"Mv-MDIB training raised exception: {at.exception}"
                assert not at.error, f"Mv-MDIB page displayed error: {[e.value for e in at.error]}"
                mv_text = _collect_all_text(at)
                assert "Selected and Rejected Features per View" in mv_text
                assert "Simulated" in mv_text
        elif page == "Results and Comparison":
            if not mdib_present or not mv_present:
                assert "Pending" in text
            if mdib_present and mv_present:
                # All three methods should now be Evaluated in the comparison table
                comp_df = at.dataframe[0].value
                assert list(comp_df["Status"]) == ["Evaluated", "Evaluated", "Evaluated"], (
                    f"Expected all 3 Evaluated, got {list(comp_df['Status'])}"
                )
            elif mdib_present:
                assert "MDIB" in text and "Evaluated" in text
            # Test Reset results and Run Baseline buttons
            at.sidebar.button[0].click().run()
            assert not at.exception
            assert "Baseline results were reset" in _collect_all_text(at)
            at.button(key="btn_run_baseline").click().run()
            assert not at.exception
            assert "Evaluated" in _collect_all_text(at)

    data = prepare_wine_data(test_size=0.2, random_state=42)
    if mdib_present:
        mdib_eval = run_optional_model(
            model_key="mdib",
            X_train=data.X_train,
            y_train=data.y_train,
            X_test=data.X_test,
            y_test=data.y_test,
            feature_names=data.feature_names,
            class_names=data.class_names,
            random_state=42,
        )
        assert 0.0 <= mdib_eval["accuracy"] <= 1.0
        assert mdib_eval["n_features_used"] >= 1
        assert mdib_eval["confusion_matrix"].shape == (3, 3)
        print(
            f"[PASS] real MDIB integration (accuracy={mdib_eval['accuracy']:.4f}, "
            f"features={mdib_eval['n_features_used']})"
        )

    if mv_present:
        mv_eval_1 = run_optional_model(
            model_key="mv_mdib",
            X_train=data.X_train,
            y_train=data.y_train,
            X_test=data.X_test,
            y_test=data.y_test,
            feature_names=data.feature_names,
            class_names=data.class_names,
            random_state=42,
        )
        mv_eval_2 = run_optional_model(
            model_key="mv_mdib",
            X_train=data.X_train,
            y_train=data.y_train,
            X_test=data.X_test,
            y_test=data.y_test,
            feature_names=data.feature_names,
            class_names=data.class_names,
            random_state=42,
        )
        assert 0.0 <= mv_eval_1["accuracy"] <= 1.0
        assert mv_eval_1["n_features_used"] >= 1
        assert mv_eval_1["confusion_matrix"].shape == (3, 3)
        assert abs(sum(mv_eval_1["view_weights"].values()) - 1.0) <= 1e-4
        assert mv_eval_1["y_pred"] == mv_eval_2["y_pred"], "Mv-MDIB y_pred not reproducible!"
        assert mv_eval_1["selected_features"] == mv_eval_2["selected_features"], (
            "Mv-MDIB selected_features not reproducible!"
        )
        assert mv_eval_1["view_weights"] == mv_eval_2["view_weights"], (
            "Mv-MDIB view_weights not reproducible!"
        )
        print(
            f"[PASS] real Mv-MDIB integration & reproducibility "
            f"(accuracy={mv_eval_1['accuracy']:.4f}, features={mv_eval_1['n_features_used']})"
        )

    print("[PASS] test_app_pages_and_missing_models")


def main() -> None:
    test_preprocessing()
    test_baseline()
    test_output_validation()
    test_app_pages_and_missing_models()
    print("\nALL SMOKE TESTS PASSED!")


if __name__ == "__main__":
    main()
