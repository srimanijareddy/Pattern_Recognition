"""Streamlit research demo for Information Bottleneck Feature Selection.

Paper reference:
Zhang, Lu, Yu, Xin, Chen, "An information bottleneck approach for feature
selection", Pattern Recognition 164 (2025) 111564.

This dashboard provides:
- Plain-English explanation and architecture diagrams for MDIB and Mv-MDIB
- Leakage-free Wine dataset preprocessing and exploration
- Real Logistic Regression baseline on all 13 scaled features
- Lazy integration and strict validation for mdib_model.py and mv_mdib_model.py
"""

from __future__ import annotations

import html
from typing import Any, Dict, List, Sequence

import pandas as pd
import streamlit as st

from evaluation import (
    build_comparison_dataframe,
    get_model_status,
    is_model_file_present,
    run_baseline_logistic_regression,
    run_optional_model,
)
from preprocessing import PreparedWineData, SUGGESTED_WINE_VIEWS, prepare_wine_data
from visualization import (
    METHOD_COLORS,
    PRIMARY_COLOR,
    SECONDARY_BG_COLOR,
    TEXT_COLOR,
    get_mdib_architecture_dot,
    get_mv_mdib_architecture_dot,
    plot_class_distribution,
    plot_confusion_matrix,
    plot_feature_scores,
    plot_model_comparison,
    plot_mv_feature_scores_by_view,
    plot_view_weights,
)

PAGES = [
    "Home",
    "Dataset Explorer",
    "MDIB",
    "Mv-MDIB",
    "Results and Comparison",
]

STATUS_COLORS = {
    "Awaiting": ("#64748B", "#F1F5F9"),
    "Ready": ("#2F5D8C", "#EFF6FF"),
    "Trained": ("#0F766E", "#ECFDF5"),
    "Error": ("#B91C1C", "#FEF2F2"),
}


st.set_page_config(
    page_title="IBFS Research Demo — MDIB & Mv-MDIB",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply clean academic styling for metric cards, badges, and spacing."""
    st.markdown(
        f"""
        <style>
            .block-container {{
                padding-top: 1.75rem;
                padding-bottom: 2.5rem;
                max-width: 1200px;
            }}
            h1, h2, h3 {{
                color: {TEXT_COLOR};
                font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
            }}
            .metric-card {{
                background-color: {SECONDARY_BG_COLOR};
                border-left: 4px solid {PRIMARY_COLOR};
                border-radius: 8px;
                padding: 0.9rem 1.05rem;
                margin-bottom: 0.6rem;
            }}
            .metric-card-label {{
                font-size: 0.82rem;
                font-weight: 600;
                color: #475569;
                text-transform: uppercase;
                letter-spacing: 0.03em;
                margin-bottom: 0.25rem;
            }}
            .metric-card-value {{
                font-size: 1.65rem;
                font-weight: 700;
                color: {TEXT_COLOR};
                line-height: 1.2;
            }}
            .metric-card-sub {{
                font-size: 0.80rem;
                color: #64748B;
                margin-top: 0.2rem;
            }}
            .status-row {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                padding: 0.35rem 0.55rem;
                margin-bottom: 0.35rem;
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 6px;
                font-size: 0.86rem;
            }}
            .status-pill {{
                padding: 0.12rem 0.5rem;
                border-radius: 999px;
                font-weight: 600;
                font-size: 0.76rem;
            }}
            .diagram-caption {{
                font-size: 0.85rem;
                color: #475569;
                font-style: italic;
                margin-top: -0.25rem;
                margin-bottom: 0.85rem;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_metric_cards(cards: List[Dict[str, str]]) -> None:
    """Render a responsive row of reusable academic metric cards."""
    cols = st.columns(len(cards))
    for col, card in zip(cols, cards):
        accent = card.get("accent", PRIMARY_COLOR)
        label = html.escape(str(card["label"]))
        value = html.escape(str(card["value"]))
        sub = html.escape(str(card.get("sub", "")))
        sub_html = f'<div class="metric-card-sub">{sub}</div>' if sub else ""
        with col:
            st.markdown(
                f"""
                <div class="metric-card" style="border-left-color: {accent};">
                    <div class="metric-card-label">{label}</div>
                    <div class="metric-card-value">{value}</div>
                    {sub_html}
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_pending_metrics(accent_color: str) -> None:
    """Display consistent 'Pending' metric cards when a model has not run yet."""
    render_metric_cards(
        [
            {"label": "Accuracy", "value": "Pending", "accent": accent_color},
            {"label": "Macro Precision", "value": "Pending", "accent": accent_color},
            {"label": "Macro Recall", "value": "Pending", "accent": accent_color},
            {"label": "Macro F1", "value": "Pending", "accent": accent_color},
            {"label": "Selected Features", "value": "Pending", "accent": accent_color},
        ]
    )


def render_evaluated_metrics(result: Dict[str, Any], accent_color: str) -> None:
    """Display metric cards for a trained/evaluated model result dictionary."""
    render_metric_cards(
        [
            {
                "label": "Accuracy",
                "value": f"{result['accuracy']:.4f}",
                "sub": f"{result['accuracy'] * 100:.1f}% on test split",
                "accent": accent_color,
            },
            {
                "label": "Macro Precision",
                "value": f"{result['macro_precision']:.4f}",
                "accent": accent_color,
            },
            {
                "label": "Macro Recall",
                "value": f"{result['macro_recall']:.4f}",
                "accent": accent_color,
            },
            {
                "label": "Macro F1",
                "value": f"{result['macro_f1']:.4f}",
                "accent": accent_color,
            },
            {
                "label": "Features Used",
                "value": str(result["n_features_used"]),
                "accent": accent_color,
            },
        ]
    )


@st.cache_resource
def get_prepared_data() -> PreparedWineData:
    """Load and prepare the Wine dataset once via preprocessing.py."""
    return prepare_wine_data(test_size=0.2, random_state=42)


def initialize_session_state(data: PreparedWineData) -> None:
    """Initialize st.session_state keys and run the baseline on first load."""
    if "session_initialized" not in st.session_state:
        st.session_state["session_initialized"] = True
        st.session_state["mdib_result"] = None
        st.session_state["mdib_error"] = None
        st.session_state["mv_mdib_result"] = None
        st.session_state["mv_mdib_error"] = None
        st.session_state["baseline_result"] = run_baseline_logistic_regression(
            X_train=data.X_train,
            y_train=data.y_train,
            X_test=data.X_test,
            y_test=data.y_test,
            feature_names=data.feature_names,
            class_names=data.class_names,
            random_state=42,
        )


def reset_all_results() -> None:
    """Clear stored results and errors across Baseline, MDIB, and Mv-MDIB."""
    st.session_state["baseline_result"] = None
    st.session_state["mdib_result"] = None
    st.session_state["mdib_error"] = None
    st.session_state["mv_mdib_result"] = None
    st.session_state["mv_mdib_error"] = None


def handle_train_optional_model(model_key: str, data: PreparedWineData) -> None:
    """Train MDIB or Mv-MDIB cleanly without keeping stale results on failure."""
    result_key = f"{model_key}_result"
    error_key = f"{model_key}_error"

    # Clear previous results first so a failed run never leaves stale outputs.
    st.session_state[result_key] = None
    st.session_state[error_key] = None

    try:
        result = run_optional_model(
            model_key=model_key,
            X_train=data.X_train,
            y_train=data.y_train,
            X_test=data.X_test,
            y_test=data.y_test,
            feature_names=data.feature_names,
            class_names=data.class_names,
            random_state=42,
        )
        st.session_state[result_key] = result
    except FileNotFoundError:
        # Missing file is expected before integration; handled as Awaiting.
        st.session_state[result_key] = None
        st.session_state[error_key] = None
    except Exception as exc:
        st.session_state[result_key] = None
        st.session_state[error_key] = f"{type(exc).__name__}: {exc}"


def render_sidebar() -> str:
    """Render sidebar navigation, model integration statuses, and Reset button."""
    st.sidebar.title("IBFS Research Demo")
    st.sidebar.caption("Wine Dataset Demonstration")

    selected_page = st.sidebar.radio("Navigation", PAGES, key="nav_page")

    st.sidebar.divider()
    st.sidebar.subheader("Model Status")

    baseline_status = (
        "Trained" if st.session_state.get("baseline_result") is not None else "Ready"
    )
    mdib_status = get_model_status(
        "mdib_model",
        st.session_state.get("mdib_result"),
        st.session_state.get("mdib_error"),
    )
    mv_mdib_status = get_model_status(
        "mv_mdib_model",
        st.session_state.get("mv_mdib_result"),
        st.session_state.get("mv_mdib_error"),
    )

    for label, status in [
        ("Baseline (LogReg)", baseline_status),
        ("MDIB", mdib_status),
        ("Mv-MDIB", mv_mdib_status),
    ]:
        fg, bg = STATUS_COLORS.get(status, ("#475569", "#F1F5F9"))
        st.sidebar.markdown(
            f"""
            <div class="status-row">
                <span><strong>{html.escape(label)}</strong></span>
                <span class="status-pill" style="color:{fg}; background-color:{bg};">{html.escape(status)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.sidebar.divider()
    if st.sidebar.button("Reset results", width="stretch"):
        reset_all_results()
        st.rerun()

    return selected_page


def render_home_page() -> None:
    """Page 1: Project overview, equations, and architecture diagrams."""
    st.title("Information Bottleneck Feature Selection (MDIB and Mv-MDIB)")
    st.markdown(
        '**Paper Reference:** Zhang, Lu, Yu, Xin, Chen, *"An information bottleneck '
        'approach for feature selection"*, *Pattern Recognition* 164 (2025) 111564.'
    )

    col_prob, col_obj = st.columns(2)
    with col_prob:
        st.subheader("Research Problem")
        st.markdown(
            """
            - **Noisy, redundant, and irrelevant features:** High-dimensional datasets
              often include measurements that hurt generalization and interpretability.
            - **Greedy selection misses synergy:** Classical stepwise information-theoretic
              methods evaluate features one at a time and can overlook combinations of
              features that only become informative together.
            - **Hard MI estimation:** Directly estimating high-dimensional mutual
              information $I(X; Z)$ from finite samples is numerically difficult.
            """
        )
    with col_obj:
        st.subheader("Project Objectives")
        st.markdown(
            """
            1. **Explain the method** clearly using plain English and visual diagrams.
            2. **Build a clean baseline** (Logistic Regression on all scaled features).
            3. **Integrate both models** (`mdib_model.py` and `mv_mdib_model.py`)
               under one fair, leakage-free pipeline.
            4. **Compare fairly** using identical splits and classification metrics.
            5. **Show what matters** by visualizing selected features and view weights.
            """
        )

    st.divider()
    st.subheader("From Information Bottleneck to Feature Selection")

    st.markdown(
        "The **Information Bottleneck (IB)** principle learns a compressed "
        "representation $Z$ of input $X$ that keeps as much information as possible "
        "about the target label $Y$ while discarding irrelevant details:"
    )
    st.latex(r"\max \; I(Y; Z) - \beta \, I(X; Z)")

    st.markdown(
        "For **feature selection**, we want a subset of features $X_s$ that predicts "
        "$Y$ while remaining compact. Instead of penalizing the raw feature count "
        "$|X_s|$, the paper replaces $|X_s|$ with the entropy $H(X_s)$:"
    )
    st.latex(r"\max \; I(Y; X_s) - \beta \, H(X_s)")

    loss_col1, loss_col2 = st.columns(2)
    with loss_col1:
        st.markdown("**MDIB Training Objective**")
        st.latex(
            r"\mathcal{L}_{\text{MDIB}} = \text{CrossEntropy}(\hat{Y}, Y) + \beta \, H(Z)"
        )
    with loss_col2:
        st.markdown("**Mv-MDIB Training Objective**")
        st.latex(
            r"\mathcal{L}_{\text{Mv-MDIB}} = \text{CrossEntropy}(\hat{Y}, Y) + \sum_{i} \beta_i \, H(Z_i)"
        )

    st.divider()
    st.subheader("Model Architectures")

    st.markdown("#### MDIB (Single-View)")
    st.graphviz_chart(get_mdib_architecture_dot(), width="stretch")
    st.markdown(
        '<div class="diagram-caption">Redrawn from the paper\'s description.</div>',
        unsafe_allow_html=True,
    )

    st.markdown("#### Mv-MDIB (Multi-View)")
    st.graphviz_chart(get_mv_mdib_architecture_dot(), width="stretch")
    st.markdown(
        '<div class="diagram-caption">Redrawn from the paper\'s description.</div>',
        unsafe_allow_html=True,
    )


def render_dataset_explorer_page(data: PreparedWineData) -> None:
    """Page 2: Wine dataset inspection, split details, and leakage prevention."""
    st.title("Dataset Explorer")
    st.markdown(
        "We use `sklearn.datasets.load_wine()` as a clean, fast benchmark dataset "
        "for demonstrating preprocessing, feature selection, and multi-view integration."
    )

    n_samples = int(len(data.df_full))
    n_features = int(len(data.feature_names))
    n_classes = int(len(data.class_names))
    n_train = int(len(data.X_train))
    n_test = int(len(data.X_test))

    render_metric_cards(
        [
            {"label": "Total Samples", "value": str(n_samples), "accent": PRIMARY_COLOR},
            {"label": "Features", "value": str(n_features), "accent": PRIMARY_COLOR},
            {"label": "Classes", "value": str(n_classes), "accent": PRIMARY_COLOR},
            {
                "label": "Train / Test Split",
                "value": f"{n_train} / {n_test}",
                "sub": "80:20 stratified (seed=42)",
                "accent": "#0F766E",
            },
        ]
    )

    st.subheader("Dataset Preview")
    st.dataframe(data.df_full.head(10), width="stretch")

    col_feat, col_missing = st.columns([1.2, 1])
    with col_feat:
        st.subheader("Feature Names (13 Wine Attributes)")
        feat_df = pd.DataFrame(
            {
                "Index": list(range(1, n_features + 1)),
                "Feature Name": data.feature_names,
            }
        )
        st.dataframe(feat_df, width="stretch", hide_index=True)

    with col_missing:
        st.subheader("Missing Values Check")
        total_missing = int(data.missing_counts.sum())
        if total_missing == 0:
            st.success(
                f"No missing values found across all {n_features} features "
                f"({n_samples} samples)."
            )
        else:
            st.warning(f"Detected {total_missing} missing values.")
        missing_df = data.missing_counts.rename("Missing Count").reset_index()
        missing_df.columns = ["Feature", "Missing Count"]
        st.dataframe(missing_df, width="stretch", hide_index=True)

    st.subheader("Summary Statistics (Unscaled Raw Values)")
    st.dataframe(data.summary_stats.round(3), width="stretch")

    st.divider()
    st.subheader("Class Distribution and Train/Test Split")
    col_chart, col_counts = st.columns([1.4, 1])
    with col_chart:
        st.plotly_chart(
            plot_class_distribution(data.class_distribution),
            width="stretch",
        )
    with col_counts:
        st.markdown("**Exact Sample Counts per Class**")
        st.dataframe(data.class_distribution, width="stretch", hide_index=True)
        st.info(
            "**How Data Leakage Is Prevented:**\n\n"
            "1. `preprocessing.py` splits the data 80:20 (`random_state=42`, stratified) "
            "before any transformation.\n"
            "2. `StandardScaler` is fitted **only** on the 142 training samples to learn "
            "each feature's mean and standard deviation.\n"
            "3. Those exact training parameters transform the 36 test samples, so test "
            "statistics never leak into training or model selection.\n"
            "4. All three methods (Baseline, MDIB, Mv-MDIB) receive the exact same split."
        )


def _render_feature_lists(
    selected_features: Sequence[str],
    rejected_features: Sequence[str],
) -> None:
    """Display selected and rejected feature lists in two clean columns."""
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Selected Features ({len(selected_features)})**")
        if selected_features:
            for feat in selected_features:
                st.markdown(f"- `{feat}`")
        else:
            st.caption("None selected.")
    with c2:
        st.markdown(f"**Rejected Features ({len(rejected_features)})**")
        if rejected_features:
            for feat in rejected_features:
                st.markdown(f"- `{feat}`")
        else:
            st.caption("None rejected.")


def render_mdib_page(data: PreparedWineData) -> None:
    """Page 3: MDIB explanation, architecture, training trigger, and results."""
    st.title("MDIB — Matrix-based Differentiable Information Bottleneck")

    st.subheader("How MDIB Works (Step by Step)")
    st.markdown(
        """
        1. **Learnable drop probability:** Each input feature $i$ gets a trainable
           drop probability $p_i \\in [0, 1]$.
        2. **Feature masking:** During training, features are randomly masked and
           rescaled so the expected feature magnitude stays balanced:
        """
    )
    st.latex(
        r"\tilde{x}_i = c \cdot \text{Bernoulli}(1 - p_i) \cdot x_i, \qquad "
        r"c = \frac{d}{d - \sum_{j=1}^{d} p_j}"
    )
    st.markdown(
        """
        3. **Concrete (continuous) relaxation:** Because discrete Bernoulli sampling is
           not differentiable, a continuous Concrete relaxation lets gradients flow
           back into $p_i$.
        4. **MLP + classifier:** An MLP encoder $f_\\theta$ maps the masked input
           $\\tilde{X}$ to a compact representation $Z$, and a classifier $g_\\psi$
           predicts $\\hat{Y}$.
        5. **IB Training Loss:** The network balances prediction accuracy and
           compression:
        """
    )
    st.latex(r"\mathcal{L}_{\text{MDIB}} = \text{CrossEntropy}(\hat{Y}, Y) + \beta \, H(Z)")
    st.markdown(
        """
        6. **Matrix-based Rényi $\\alpha$-order entropy:** Instead of estimating hard
           high-dimensional mutual information directly, $H(Z)$ is computed from the
           eigenvalues of a normalized Gaussian Gram matrix of $Z$ with $\\alpha = 1.01$.
        """
    )

    st.subheader("MDIB Architecture")
    st.graphviz_chart(get_mdib_architecture_dot(), width="stretch")
    st.markdown(
        '<div class="diagram-caption">Redrawn from the paper\'s description.</div>',
        unsafe_allow_html=True,
    )

    st.info(
        "**Score Convention:** Higher dashboard score means more important "
        "(`keep score = 1 - drop probability`)."
    )

    if st.button("Train MDIB", type="primary", key="btn_train_mdib"):
        with st.spinner("Running mdib_model.train_mdib..."):
            handle_train_optional_model("mdib", data)
            st.rerun()

    mdib_error = st.session_state.get("mdib_error")
    mdib_result = st.session_state.get("mdib_result")
    file_exists = is_model_file_present("mdib_model")

    st.divider()
    st.subheader("MDIB Outputs & Evaluation")

    if not file_exists:
        st.info(
            "**Model awaiting integration** (`mdib_model.py` has not been added yet). "
            "Results remain **Pending** until Person 1 integrates `train_mdib`."
        )
        render_pending_metrics(METHOD_COLORS["MDIB"])
        return

    if mdib_error:
        st.error(f"MDIB integration or training failed:\n\n`{mdib_error}`")
        render_pending_metrics(METHOD_COLORS["MDIB"])
        return

    if mdib_result is None:
        st.info("`mdib_model.py` is detected and ready. Click **Train MDIB** to run it.")
        render_pending_metrics(METHOD_COLORS["MDIB"])
        return

    render_evaluated_metrics(mdib_result, METHOD_COLORS["MDIB"])
    _render_feature_lists(
        mdib_result["selected_features"],
        mdib_result["rejected_features"],
    )

    col_scores, col_cm = st.columns([1.25, 1])
    with col_scores:
        st.plotly_chart(
            plot_feature_scores(
                mdib_result["feature_scores"],
                mdib_result["selected_features"],
                title="MDIB Feature Keep Scores (1 - Drop Probability)",
                accent_color=METHOD_COLORS["MDIB"],
            ),
            width="stretch",
        )
    with col_cm:
        st.plotly_chart(
            plot_confusion_matrix(
                mdib_result["confusion_matrix"],
                data.class_names,
                title="MDIB Confusion Matrix",
                accent_color=METHOD_COLORS["MDIB"],
            ),
            width="stretch",
        )


def render_mv_mdib_page(data: PreparedWineData) -> None:
    """Page 4: Mv-MDIB explanation, view caveats, training trigger, and results."""
    st.title("Mv-MDIB — Multi-View Information Bottleneck Feature Selection")

    st.subheader("How Mv-MDIB Extends MDIB")
    st.markdown(
        """
        - **Separate masks and extractors per view:** Each view $X_i$ has its own
          learnable feature mask $M_i$ and feature extractor $f_i$, producing a
          view-specific representation $Z_i$.
        - **Weighted fusion:** Representations are combined into one shared embedding
          using learnable non-negative weights that sum to 1:
        """
    )
    st.latex(r"Z = \sum_{i} w_i \, Z_i, \qquad \sum_{i} w_i = 1, \quad w_i \ge 0")
    st.markdown(
        """
        - **Multi-view loss:** Each view representation is compressed with its own
          regularization weight $\\beta_i$ alongside the classification cross-entropy:
        """
    )
    st.latex(
        r"\mathcal{L}_{\text{Mv-MDIB}} = \text{CrossEntropy}(\hat{Y}, Y) + \sum_{i} \beta_i \, H(Z_i)"
    )

    st.warning(
        "**Important Notes on Simulated Multi-View Data & View Weights:**\n"
        "- **Wine is originally a single-view tabular dataset.** Grouping its 13 features "
        "into 3 subsets creates **simulated multi-view data** for demonstration only — "
        "these groups are not independent real-world modalities or part of the paper.\n"
        "- A **view weight** $w_i$ shows that view's share in the linear fusion $Z$, "
        "**not** proof of causal importance."
    )

    with st.expander("Simulated Multi-View Feature Groupings (Wine Demo)", expanded=False):
        st.caption(
            "Person 2's Mv-MDIB implementation splits the 13 Wine features by column index "
            "into 3 simulated views (`[0..4]`, `[5..8]`, `[9..12]`), distinct from the "
            "earlier conceptual grouping example below."
        )
        for vname, vfeats in SUGGESTED_WINE_VIEWS.items():
            st.markdown(f"- **Reference example — {vname}** ({len(vfeats)} features): `{', '.join(vfeats)}`")

    st.subheader("Mv-MDIB Architecture")
    st.graphviz_chart(get_mv_mdib_architecture_dot(), width="stretch")
    st.markdown(
        '<div class="diagram-caption">Redrawn from the paper\'s description.</div>',
        unsafe_allow_html=True,
    )

    if st.button("Train Mv-MDIB", type="primary", key="btn_train_mv_mdib"):
        with st.spinner("Running mv_mdib_model.train_mv_mdib..."):
            handle_train_optional_model("mv_mdib", data)
            st.rerun()

    mv_error = st.session_state.get("mv_mdib_error")
    mv_result = st.session_state.get("mv_mdib_result")
    file_exists = is_model_file_present("mv_mdib_model")

    st.divider()
    st.subheader("Mv-MDIB Outputs & Evaluation")

    if not file_exists:
        st.info(
            "**Model awaiting integration** (`mv_mdib_model.py` has not been added yet). "
            "Results remain **Pending** until Person 2 integrates `train_mv_mdib`."
        )
        render_pending_metrics(METHOD_COLORS["Mv-MDIB"])
        return

    if mv_error:
        st.error(f"Mv-MDIB integration or training failed:\n\n`{mv_error}`")
        render_pending_metrics(METHOD_COLORS["Mv-MDIB"])
        return

    if mv_result is None:
        st.info(
            "`mv_mdib_model.py` is detected and ready. Click **Train Mv-MDIB** to run it."
        )
        render_pending_metrics(METHOD_COLORS["Mv-MDIB"])
        return

    render_evaluated_metrics(mv_result, METHOD_COLORS["Mv-MDIB"])

    col_w, col_cm = st.columns([1.1, 1])
    with col_w:
        st.plotly_chart(
            plot_view_weights(mv_result["view_weights"]),
            width="stretch",
        )
    with col_cm:
        st.plotly_chart(
            plot_confusion_matrix(
                mv_result["confusion_matrix"],
                data.class_names,
                title="Mv-MDIB Confusion Matrix",
                accent_color=METHOD_COLORS["Mv-MDIB"],
            ),
            width="stretch",
        )

    st.subheader("Selected and Rejected Features per View")
    selected_set = set(mv_result["selected_features"])
    view_cols = st.columns(len(mv_result["views"]))
    for col, (view_name, view_feats) in zip(view_cols, mv_result["views"].items()):
        v_selected = [f for f in view_feats if f in selected_set]
        v_rejected = [f for f in view_feats if f not in selected_set]
        weight_pct = mv_result["view_weights"][view_name] * 100.0
        with col:
            st.markdown(f"**{view_name}** (Weight: `{weight_pct:.1f}%`)")
            st.markdown(f"*Selected ({len(v_selected)}):*")
            if v_selected:
                for f in v_selected:
                    st.markdown(f"- `{f}`")
            else:
                st.caption("None")
            st.markdown(f"*Rejected ({len(v_rejected)}):*")
            if v_rejected:
                for f in v_rejected:
                    st.markdown(f"- `{f}`")
            else:
                st.caption("None")

    st.plotly_chart(
        plot_mv_feature_scores_by_view(
            mv_result["views"],
            mv_result["feature_scores"],
            mv_result["selected_features"],
        ),
        width="stretch",
    )


def render_results_page(data: PreparedWineData) -> None:
    """Page 5: Logistic Regression baseline, comparison table, chart, and caveats."""
    st.title("Results and Comparison")

    st.subheader("Logistic Regression Baseline (All 13 Scaled Features)")
    st.caption(
        "Model: `LogisticRegression(max_iter=1000, random_state=42)` trained on the "
        "142 scaled training samples and evaluated on the 36 test samples."
    )

    if st.button("Run Baseline", key="btn_run_baseline"):
        st.session_state["baseline_result"] = run_baseline_logistic_regression(
            X_train=data.X_train,
            y_train=data.y_train,
            X_test=data.X_test,
            y_test=data.y_test,
            feature_names=data.feature_names,
            class_names=data.class_names,
            random_state=42,
        )

    baseline_res = st.session_state.get("baseline_result")
    mdib_res = st.session_state.get("mdib_result")
    mv_mdib_res = st.session_state.get("mv_mdib_result")

    if baseline_res is None:
        st.info("Baseline results were reset. Click **Run Baseline** to evaluate.")
        render_pending_metrics(METHOD_COLORS["Baseline"])
    else:
        render_evaluated_metrics(baseline_res, METHOD_COLORS["Baseline"])
        st.plotly_chart(
            plot_confusion_matrix(
                baseline_res["confusion_matrix"],
                data.class_names,
                title="Baseline (Logistic Regression) Confusion Matrix",
                accent_color=METHOD_COLORS["Baseline"],
            ),
            width="stretch",
        )

    st.divider()
    st.subheader("Side-by-Side Comparison")

    comparison_df = build_comparison_dataframe(baseline_res, mdib_res, mv_mdib_res)
    display_df = comparison_df.copy()
    for col in ["Features Used", "Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]:
        display_df[col] = display_df[col].map(
            lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
        )
    st.dataframe(display_df, width="stretch", hide_index=True)

    comparison_fig = plot_model_comparison(comparison_df)
    if comparison_fig is not None:
        st.plotly_chart(comparison_fig, width="stretch")
        if mdib_res is None or mv_mdib_res is None:
            st.caption(
                "Note: Models marked as **Pending** are omitted from the bar chart "
                "until integrated and trained (they are not plotted as zeros)."
            )
    else:
        st.info("No evaluated models yet. Run the baseline or train a model to plot.")

    st.warning(
        "**Methodological Notes for Interpretation:**\n"
        "- **Small test split:** This 36-sample test split is a lightweight demo. "
        "A single misclassified sample changes accuracy by about **2.8 percentage points** "
        "($1 / 36 \\approx 2.78\\%$).\n"
        "- **Different evaluation protocol:** The paper evaluated MDIB using **10-fold "
        "cross-validation** on benchmark datasets, so numbers here are not directly "
        "comparable and do not claim to reproduce the paper's published results.\n"
        "- **Baseline choice:** Logistic Regression is our own project baseline for "
        "sanity-checking the pipeline, not one of the paper's competitor methods."
    )


def main() -> None:
    """Application entry point."""
    inject_custom_css()
    data = get_prepared_data()
    initialize_session_state(data)

    page = render_sidebar()
    if page == "Home":
        render_home_page()
    elif page == "Dataset Explorer":
        render_dataset_explorer_page(data)
    elif page == "MDIB":
        render_mdib_page(data)
    elif page == "Mv-MDIB":
        render_mv_mdib_page(data)
    elif page == "Results and Comparison":
        render_results_page(data)


if __name__ == "__main__":
    main()
