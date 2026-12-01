"""Plotly charts and Graphviz DOT architecture diagrams for the IBFS demo."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# Consistent academic light-theme palette
PRIMARY_COLOR = "#2F5D8C"
BACKGROUND_COLOR = "#FFFFFF"
SECONDARY_BG_COLOR = "#F3F6FA"
TEXT_COLOR = "#1F2933"
MUTED_GRAY = "#CBD5E1"
GRID_COLOR = "#E2E8F0"

METHOD_COLORS: Dict[str, str] = {
    "Baseline": "#64748B",
    "Baseline (LogReg)": "#64748B",
    "MDIB": "#2563EB",
    "Mv-MDIB": "#0F766E",
}

VIEW_PALETTE = ["#0F766E", "#2563EB", "#2F5D8C", "#475569", "#0369A1"]


def _apply_academic_layout(
    fig: go.Figure,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    height: int = 420,
) -> go.Figure:
    """Apply clean, consistent light-theme styling to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=TEXT_COLOR)),
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        paper_bgcolor=BACKGROUND_COLOR,
        plot_bgcolor=BACKGROUND_COLOR,
        font=dict(
            family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif",
            size=12,
            color=TEXT_COLOR,
        ),
        height=height,
        margin=dict(l=40, r=25, t=55, b=45),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
        ),
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID_COLOR, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=GRID_COLOR, zeroline=False)
    return fig


def get_mdib_architecture_dot() -> str:
    """Return Graphviz DOT string for the single-view MDIB architecture."""
    return """
    digraph MDIB {
        rankdir=LR;
        bgcolor="#FFFFFF";
        node [
            shape=box,
            style="rounded,filled",
            fillcolor="#F3F6FA",
            color="#2563EB",
            penwidth=1.5,
            fontname="Helvetica,Arial,sans-serif",
            fontsize=11,
            fontcolor="#1F2933",
            margin="0.16,0.10"
        ];
        edge [color="#2F5D8C", penwidth=1.4, fontname="Helvetica,Arial,sans-serif", fontsize=10, fontcolor="#1F2933"];

        X [label="Input X\\n(d features)"];
        Mask [label="Learnable Feature Mask\\n(drop probability p_i)", fillcolor="#EFF6FF"];
        X_tilde [label="Masked Input X_tilde\\nc * Bernoulli(1 - p) * X"];
        Extractor [label="MLP Feature Extractor\\nf_theta", fillcolor="#EFF6FF"];
        Z [label="Representation Z\\n(H(Z) penalty)"];
        Classifier [label="Classifier\\ng_psi", fillcolor="#EFF6FF"];
        Y_hat [label="Prediction Y_hat\\n(CrossEntropy loss)", fillcolor="#DBEAFE"];

        X -> Mask -> X_tilde -> Extractor -> Z -> Classifier -> Y_hat;
    }
    """


def get_mv_mdib_architecture_dot() -> str:
    """Return Graphviz DOT string for the multi-view Mv-MDIB architecture."""
    return """
    digraph MvMDIB {
        rankdir=LR;
        bgcolor="#FFFFFF";
        node [
            shape=box,
            style="rounded,filled",
            fillcolor="#F3F6FA",
            color="#0F766E",
            penwidth=1.5,
            fontname="Helvetica,Arial,sans-serif",
            fontsize=11,
            fontcolor="#1F2933",
            margin="0.14,0.09"
        ];
        edge [color="#2F5D8C", penwidth=1.4, fontname="Helvetica,Arial,sans-serif", fontsize=10, fontcolor="#1F2933"];

        subgraph cluster_view1 {
            label="View 1";
            color="#CBD5E1";
            style="rounded,dashed";
            fontname="Helvetica,Arial,sans-serif";
            fontcolor="#1F2933";
            X1 [label="X_1"];
            M1 [label="Mask M_1", fillcolor="#F0FDFA"];
            Xt1 [label="X_tilde_1"];
            F1 [label="Extractor f_1", fillcolor="#F0FDFA"];
            Z1 [label="Z_1 (beta_1 * H(Z_1))"];
            X1 -> M1 -> Xt1 -> F1 -> Z1;
        }

        subgraph cluster_viewi {
            label="View i (e.g. View 2, 3...)";
            color="#CBD5E1";
            style="rounded,dashed";
            fontname="Helvetica,Arial,sans-serif";
            fontcolor="#1F2933";
            Xi [label="X_i"];
            Mi [label="Mask M_i", fillcolor="#F0FDFA"];
            Xti [label="X_tilde_i"];
            Fi [label="Extractor f_i", fillcolor="#F0FDFA"];
            Zi [label="Z_i (beta_i * H(Z_i))"];
            Xi -> Mi -> Xti -> Fi -> Zi;
        }

        Fusion [label="Weighted Fusion\\nZ = sum_i w_i * Z_i\\n(sum_i w_i = 1)", fillcolor="#CCFBF1"];
        Classifier [label="Classifier", fillcolor="#F0FDFA"];
        Y_hat [label="Prediction Y_hat\\n(CrossEntropy loss)", fillcolor="#CCFBF1"];

        Z1 -> Fusion [label="w_1"];
        Zi -> Fusion [label="w_i"];
        Fusion -> Classifier -> Y_hat;
    }
    """


def plot_class_distribution(class_dist_df: pd.DataFrame) -> go.Figure:
    """Plot Wine class counts across Full, Train, and Test splits."""
    fig = go.Figure()
    split_styles = [
        ("Full Dataset", PRIMARY_COLOR),
        ("Train Split", "#2563EB"),
        ("Test Split", "#0F766E"),
    ]
    for col_name, color in split_styles:
        fig.add_trace(
            go.Bar(
                name=col_name,
                x=class_dist_df["Class Name"],
                y=class_dist_df[col_name],
                text=class_dist_df[col_name],
                textposition="outside",
                marker_color=color,
            )
        )

    fig.update_layout(barmode="group")
    _apply_academic_layout(
        fig,
        title="Wine Dataset Class Distribution (80:20 Stratified Split)",
        xaxis_title="Wine Class",
        yaxis_title="Number of Samples",
        height=400,
    )
    max_val = int(class_dist_df["Full Dataset"].max())
    fig.update_yaxes(range=[0, max_val * 1.2])
    return fig


def plot_feature_scores(
    feature_scores: Dict[str, float],
    selected_features: Sequence[str],
    title: str = "Feature Keep Scores (1 - Drop Probability)",
    accent_color: str = METHOD_COLORS["MDIB"],
) -> go.Figure:
    """Plot horizontal bar chart of feature keep scores highlighting selected ones."""
    selected_set = set(selected_features)
    sorted_items = sorted(feature_scores.items(), key=lambda kv: kv[1])
    features = [item[0] for item in sorted_items]
    scores = [item[1] for item in sorted_items]
    colors = [accent_color if f in selected_set else MUTED_GRAY for f in features]
    statuses = ["Selected" if f in selected_set else "Rejected" for f in features]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=features,
            orientation="h",
            marker_color=colors,
            text=[f"{s:.3f} ({st_label})" for s, st_label in zip(scores, statuses)],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Keep Score: %{x:.4f}<extra></extra>",
        )
    )
    _apply_academic_layout(
        fig,
        title=title,
        xaxis_title="Keep Score (1 - drop probability)",
        yaxis_title="Feature",
        height=max(380, 30 * len(features) + 90),
    )
    fig.update_xaxes(range=[0, 1.22])
    return fig


def plot_view_weights(view_weights: Dict[str, float]) -> go.Figure:
    """Plot fusion weights w_i for Mv-MDIB views."""
    views = list(view_weights.keys())
    weights = [view_weights[v] for v in views]
    colors = [VIEW_PALETTE[i % len(VIEW_PALETTE)] for i in range(len(views))]

    fig = go.Figure(
        go.Bar(
            x=views,
            y=weights,
            marker_color=colors,
            text=[f"{w:.3f} ({w * 100:.1f}%)" for w in weights],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Fusion Weight: %{y:.4f}<extra></extra>",
        )
    )
    _apply_academic_layout(
        fig,
        title="Mv-MDIB View Fusion Weights (Share in Z = sum_i w_i * Z_i)",
        xaxis_title="View",
        yaxis_title="Fusion Weight (w_i, sum = 1)",
        height=380,
    )
    fig.update_yaxes(range=[0, max(1.05, max(weights) * 1.25)])
    return fig


def plot_mv_feature_scores_by_view(
    views: Dict[str, Sequence[str]],
    feature_scores: Dict[str, float],
    selected_features: Sequence[str],
) -> go.Figure:
    """Plot Mv-MDIB keep scores organized by view and selection status."""
    selected_set = set(selected_features)
    rows = []
    for view_name, view_feats in views.items():
        for fname in view_feats:
            rows.append(
                {
                    "View": view_name,
                    "Feature": fname,
                    "Score": feature_scores[fname],
                    "Status": "Selected" if fname in selected_set else "Rejected",
                }
            )

    df = pd.DataFrame(rows)
    # Sort within view so highest scores sit at top when plotted bottom-up
    df = df.sort_values(["View", "Score"], ascending=[False, True])

    fig = go.Figure()
    view_names = list(views.keys())
    view_color_map = {
        v: VIEW_PALETTE[i % len(VIEW_PALETTE)] for i, v in enumerate(view_names)
    }

    for status, opacity in [("Selected", 1.0), ("Rejected", 0.38)]:
        sub = df[df["Status"] == status]
        if sub.empty:
            continue
        fig.add_trace(
            go.Bar(
                name=status,
                x=sub["Score"],
                y=[f"[{v}] {f}" for v, f in zip(sub["View"], sub["Feature"])],
                orientation="h",
                marker=dict(
                    color=[view_color_map[v] for v in sub["View"]],
                    opacity=opacity,
                    line=dict(color=TEXT_COLOR, width=0.6 if status == "Selected" else 0),
                ),
                text=[f"{s:.3f} ({status})" for s in sub["Score"]],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Keep Score: %{x:.4f}<extra></extra>",
            )
        )

    _apply_academic_layout(
        fig,
        title="Mv-MDIB Feature Keep Scores by View",
        xaxis_title="Keep Score (1 - drop probability)",
        yaxis_title="[View] Feature",
        height=max(420, 32 * len(df) + 100),
    )
    fig.update_xaxes(range=[0, 1.24])
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    title: str = "Confusion Matrix",
    accent_color: str = PRIMARY_COLOR,
) -> go.Figure:
    """Plot a labeled confusion matrix heatmap with Actual vs Predicted axes."""
    cm_array = np.asarray(cm, dtype=int)
    labels = [str(c) for c in class_names]

    colorscale = [
        [0.0, SECONDARY_BG_COLOR],
        [1.0, accent_color],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm_array,
            x=labels,
            y=labels,
            colorscale=colorscale,
            showscale=True,
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )

    max_val = max(1, int(cm_array.max()))
    annotations = []
    for row_idx in range(cm_array.shape[0]):
        for col_idx in range(cm_array.shape[1]):
            val = int(cm_array[row_idx, col_idx])
            font_color = "#FFFFFF" if val >= 0.55 * max_val else TEXT_COLOR
            annotations.append(
                dict(
                    x=labels[col_idx],
                    y=labels[row_idx],
                    text=str(val),
                    showarrow=False,
                    font=dict(color=font_color, size=14, weight="bold"),
                )
            )

    fig.update_layout(annotations=annotations)
    _apply_academic_layout(
        fig,
        title=title,
        xaxis_title="Predicted Class",
        yaxis_title="Actual Class",
        height=390,
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return fig


def plot_model_comparison(comparison_df: pd.DataFrame) -> go.Figure | None:
    """Plot grouped bar chart for evaluated models only (pending models excluded)."""
    evaluated_df = comparison_df[comparison_df["Status"] == "Evaluated"].copy()
    if evaluated_df.empty:
        return None

    metric_cols = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
    fig = go.Figure()

    for _, row in evaluated_df.iterrows():
        method_name = str(row["Method"])
        color = METHOD_COLORS.get(method_name, PRIMARY_COLOR)
        values = [float(row[col]) for col in metric_cols]
        fig.add_trace(
            go.Bar(
                name=f"{method_name} ({row['Features Used']} feat.)",
                x=metric_cols,
                y=values,
                marker_color=color,
                text=[f"{v:.3f}" for v in values],
                textposition="outside",
            )
        )

    fig.update_layout(barmode="group")
    _apply_academic_layout(
        fig,
        title="Model Performance Comparison on 36-Sample Wine Test Split",
        xaxis_title="Evaluation Metric",
        yaxis_title="Score (0 to 1)",
        height=430,
    )
    fig.update_yaxes(range=[0, 1.15])
    return fig
