"""Model Performance page displaying evaluation metrics for all 7 Notebook models."""

import json
from pathlib import Path

import dash
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, dcc, html

from utils.data_utils import MODELS_DIR, PALETTE, empty_figure, style_figure

dash.register_page(__name__, path="/model-performance", name="Model Performance")

EVAL_PATH = MODELS_DIR / "model_evaluation.json"


def _load_evaluation() -> dict:
    if not EVAL_PATH.exists():
        return {"dataset": {}, "models": {}}
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


MODEL_ORDER = [
    "stacking_ensemble",
    "voting_ensemble",
    "xgboost",
    "lightgbm",
    "random_forest",
    "logistic_regression",
    "decision_tree",
]

eval_data = _load_evaluation()
models_dict = eval_data.get("models", {})
dataset_meta = eval_data.get("dataset", {})

model_options = [
    {"label": models_dict[k]["name"], "value": k}
    for k in MODEL_ORDER
    if k in models_dict
]
default_model = model_options[0]["value"] if model_options else None

layout = html.Div(
    [
        html.Div(
            [
                html.H1("Model Performance"),
                html.P(
                    f"Evaluation across {dataset_meta.get('test_rows', 45895):,} stratified test patients "
                    f"({dataset_meta.get('encoded_features', 35)} processed features from diabetes_brfss2015_benchmark.ipynb)"
                ),
            ],
            className="page_header",
        ),
        html.Div(
            [
                html.Div(
                    [
                        html.Label("Select Model to Inspect"),
                        dcc.Dropdown(
                            id="mp_model_selector",
                            options=model_options,
                            value=default_model,
                            clearable=False,
                        ),
                    ],
                    className="filter_item",
                ),
                html.Div(
                    [
                        html.Label("Comparison Metric Focus"),
                        dcc.Dropdown(
                            id="mp_metric_selector",
                            options=[
                                {"label": "ROC-AUC", "value": "roc_auc"},
                                {"label": "PR-AUC (Average Precision)", "value": "pr_auc"},
                                {"label": "Diabetic F1-Score", "value": "f1"},
                                {"label": "Diabetic F2-Score (Clinical)", "value": "f2"},
                                {"label": "Diabetic Recall", "value": "recall"},
                                {"label": "Diabetic Precision", "value": "precision"},
                                {"label": "Accuracy", "value": "accuracy"},
                            ],
                            value="roc_auc",
                            clearable=False,
                        ),
                    ],
                    className="filter_item",
                ),
                html.Div(
                    [
                        html.Label("Train / Test Split"),
                        html.Div(
                            f"Train: {dataset_meta.get('train_rows', 183579):,} | "
                            f"Test: {dataset_meta.get('test_rows', 45895):,}",
                            className="chip",
                        ),
                    ],
                    className="filter_item",
                ),
                html.Div(
                    [
                        html.Label("Selected Model Notes"),
                        html.Div(id="mp_model_notes", className="chip"),
                    ],
                    className="filter_item",
                ),
            ],
            className="filter_panal",
        ),
        # KPI Cards for Selected Model
        html.Div(
            [
                html.Div(
                    [
                        html.P("Test ROC-AUC"),
                        html.H3(id="mp_kpi_roc_auc", children="--"),
                        html.Div(id="mp_kpi_threshold_sub", className="kpi-sub"),
                    ],
                    className="card accent-blue",
                ),
                html.Div(
                    [
                        html.P("Test PR-AUC"),
                        html.H3(id="mp_kpi_pr_auc", children="--"),
                    ],
                    className="card",
                ),
                html.Div(
                    [
                        html.P("Diabetic F1-Score"),
                        html.H3(id="mp_kpi_f1", children="--"),
                    ],
                    className="card accent-teal",
                ),
                html.Div(
                    [
                        html.P("Diabetic Recall"),
                        html.H3(id="mp_kpi_recall", children="--"),
                    ],
                    className="card accent-coral",
                ),
                html.Div(
                    [
                        html.P("Diabetic Precision"),
                        html.H3(id="mp_kpi_precision", children="--"),
                    ],
                    className="card accent-blue",
                ),
                html.Div(
                    [
                        html.P("Test Accuracy"),
                        html.H3(id="mp_kpi_accuracy", children="--"),
                    ],
                    className="card",
                ),
            ],
            className="card_container",
        ),
        # Section 1: Benchmark Comparison
        html.Div(
            [
                html.Div(
                    [
                        html.H2("All-Model Benchmark Comparison"),
                        html.Span("Comparing baseline, tuned tree models, and ensembles on X_test"),
                    ],
                    className="section_header",
                ),
                html.Div(
                    [
                        html.Div(
                            [dcc.Graph(id="mp_benchmark_bar", config={"displayModeBar": False})],
                            className="chart_card",
                        ),
                        html.Div(
                            [dcc.Graph(id="mp_class_metrics_bar", config={"displayModeBar": False})],
                            className="chart_card",
                        ),
                    ],
                    className="charts_container",
                ),
                html.Div(
                    id="mp_comparison_table",
                    className="styled-table-wrapper",
                    style={"marginTop": "18px"},
                ),
            ],
            className="analysis_section",
        ),
        # Section 2: Confusion Matrix & ROC Curve
        html.Div(
            [
                html.Div(
                    [
                        html.H2("Classification Diagnostics"),
                        html.Span("Confusion matrix and ROC discrimination across all models"),
                    ],
                    className="section_header",
                ),
                html.Div(
                    [
                        html.Div(
                            [dcc.Graph(id="mp_confusion_matrix", config={"displayModeBar": False})],
                            className="chart_card",
                        ),
                        html.Div(
                            [dcc.Graph(id="mp_roc_curves", config={"displayModeBar": False})],
                            className="chart_card",
                        ),
                    ],
                    className="charts_container",
                ),
            ],
            className="analysis_section",
        ),
        # Section 3: PR Curve, Threshold Tuning & Feature Importance
        html.Div(
            [
                html.Div(
                    [
                        html.H2("Threshold Optimization & Feature Importance"),
                        html.Span(
                            "Precision-Recall tradeoff on imbalanced data and top predictive features"
                        ),
                    ],
                    className="section_header",
                ),
                html.Div(
                    [
                        html.Div(
                            [dcc.Graph(id="mp_pr_curves", config={"displayModeBar": False})],
                            className="chart_card",
                        ),
                        html.Div(
                            [dcc.Graph(id="mp_threshold_tuning", config={"displayModeBar": False})],
                            className="chart_card",
                        ),
                        html.Div(
                            [dcc.Graph(id="mp_feature_importance", config={"displayModeBar": False})],
                            className="chart_card wide_chart",
                        ),
                    ],
                    className="charts_container",
                ),
            ],
            className="analysis_section",
        ),
    ]
)


def _build_benchmark_bar(all_models: dict, selected_key: str, metric_key: str) -> go.Figure:
    metric_labels = {
        "roc_auc": "ROC-AUC",
        "pr_auc": "PR-AUC",
        "f1": "Diabetic F1-Score",
        "f2": "Diabetic F2-Score",
        "recall": "Diabetic Recall",
        "precision": "Diabetic Precision",
        "accuracy": "Test Accuracy",
    }
    rows = []
    for k in MODEL_ORDER:
        if k not in all_models:
            continue
        m = all_models[k]
        rows.append(
            {
                "key": k,
                "Model": m["short_name"],
                "Score": m["metrics"][metric_key],
                "Highlight": "Selected" if k == selected_key else "Other",
            }
        )
    plot_df = pd.DataFrame(rows).sort_values("Score", ascending=True)
    fig = px.bar(
        plot_df,
        x="Score",
        y="Model",
        orientation="h",
        text="Score",
        color="Highlight",
        title=f"Model Ranking by {metric_labels.get(metric_key, metric_key)}",
        color_discrete_map={"Selected": PALETTE["diabetic"], "Other": PALETTE["slate_blue"]},
    )
    fig.update_traces(
        texttemplate="%{x:.4f}",
        textposition="outside",
        cliponaxis=False,
        showlegend=False,
        hovertemplate="%{y}<br>Score: %{x:.4f}<extra></extra>",
    )
    style_figure(fig)
    fig.update_layout(margin=dict(l=115, r=60, t=65, b=45))
    fig.update_xaxes(range=[0, min(1.08, max(0.5, plot_df["Score"].max() * 1.15))], title=metric_labels.get(metric_key, ""))
    fig.update_yaxes(title=None)
    return fig


def _build_class_metrics_bar(all_models: dict) -> go.Figure:
    rows = []
    for k in MODEL_ORDER:
        if k not in all_models:
            continue
        m = all_models[k]
        for metric_name, label in [
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1", "F1-Score"),
        ]:
            rows.append(
                {
                    "Model": m["short_name"],
                    "Metric": label,
                    "Score": m["metrics"][metric_name],
                }
            )
    plot_df = pd.DataFrame(rows)
    fig = px.bar(
        plot_df,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        title="Diabetic Class Performance Across Models",
        color_discrete_map={
            "Precision": "#2563EB",
            "Recall": PALETTE["diabetic"],
            "F1-Score": PALETTE["non_diabetic"],
        },
    )
    fig.update_traces(hovertemplate="%{x}<br>%{fullData.name}: %{y:.3f}<extra></extra>")
    style_figure(fig)
    fig.update_yaxes(range=[0, 0.85], title="Score")
    fig.update_xaxes(title=None, tickangle=-20)
    return fig


def _build_comparison_table(all_models: dict, selected_key: str) -> html.Table:
    best_roc = max(m["metrics"]["roc_auc"] for m in all_models.values())
    header = html.Thead(
        html.Tr(
            [
                html.Th("Model"),
                html.Th("Threshold (t)"),
                html.Th("ROC-AUC"),
                html.Th("PR-AUC"),
                html.Th("Accuracy"),
                html.Th("Precision"),
                html.Th("Recall"),
                html.Th("F1-Score"),
                html.Th("F2-Score"),
            ]
        )
    )
    body_rows = []
    for k in MODEL_ORDER:
        if k not in all_models:
            continue
        m = all_models[k]
        met = m["metrics"]
        is_best = met["roc_auc"] == best_roc
        badge = (
            html.Span("Top AUC", className="badge badge-best", style={"marginLeft": "8px"})
            if is_best
            else None
        )
        cls = "selected-row" if k == selected_key else ""
        body_rows.append(
            html.Tr(
                [
                    html.Td([m["name"], badge]),
                    html.Td(f"{m['threshold']:.2f}"),
                    html.Td(f"{met['roc_auc']:.4f}"),
                    html.Td(f"{met['pr_auc']:.4f}"),
                    html.Td(f"{met['accuracy']:.4f}"),
                    html.Td(f"{met['precision']:.4f}"),
                    html.Td(f"{met['recall']:.4f}"),
                    html.Td(f"{met['f1']:.4f}"),
                    html.Td(f"{met['f2']:.4f}"),
                ],
                className=cls,
            )
        )
    return html.Table([header, html.Tbody(body_rows)], className="metrics-table")


def _build_confusion_matrix(model_info: dict) -> go.Figure:
    cm = model_info["confusion_matrix"]
    tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]
    total = tn + fp + fn + tp
    z = [[tn, fp], [fn, tp]]
    text = [
        [f"TN: {tn:,}<br>({tn / total * 100:.1f}%)", f"FP: {fp:,}<br>({fp / total * 100:.1f}%)"],
        [f"FN: {fn:,}<br>({fn / total * 100:.1f}%)", f"TP: {tp:,}<br>({tp / total * 100:.1f}%)"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted Non-Diabetic", "Predicted Diabetic"],
            y=["Actual Non-Diabetic", "Actual Diabetic"],
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=14),
            colorscale="Blues",
            showscale=False,
            hovertemplate="%{y} | %{x}<br>Count: %{z:,}<extra></extra>",
        )
    )
    style_figure(fig, height=390)
    fig.update_layout(
        title=f"Confusion Matrix — {model_info['short_name']} (t = {model_info['threshold']:.2f})",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=140, r=30, t=65, b=55),
    )
    return fig


def _build_roc_curves(all_models: dict, selected_key: str) -> go.Figure:
    fig = go.Figure()
    colors = ["#E76F51", "#2563EB", "#2A9D8F", "#8B5CF6", "#F59E0B", "#0EA5E9", "#64748B"]
    for idx, k in enumerate(MODEL_ORDER):
        if k not in all_models:
            continue
        m = all_models[k]
        is_sel = k == selected_key
        fig.add_trace(
            go.Scatter(
                x=m["roc_curve"]["fpr"],
                y=m["roc_curve"]["tpr"],
                mode="lines",
                name=f"{m['short_name']} ({m['metrics']['roc_auc']:.4f})",
                line=dict(
                    width=3.5 if is_sel else 1.8,
                    color=PALETTE["diabetic"] if is_sel else colors[idx % len(colors)],
                ),
                opacity=1.0 if is_sel else 0.55,
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline (0.50)",
            line=dict(dash="dash", color="#94a3b8", width=1.5),
        )
    )
    style_figure(fig, height=390)
    fig.update_layout(
        title="ROC Curves (Selected Model Highlighted)",
        legend=dict(font=dict(size=11), y=0.02, x=0.52, bgcolor="rgba(255,255,255,0.85)"),
    )
    fig.update_xaxes(title="False Positive Rate")
    fig.update_yaxes(title="True Positive Rate (Recall)")
    return fig


def _build_pr_curves(all_models: dict, selected_key: str, pos_rate: float) -> go.Figure:
    fig = go.Figure()
    colors = ["#E76F51", "#2563EB", "#2A9D8F", "#8B5CF6", "#F59E0B", "#0EA5E9", "#64748B"]
    for idx, k in enumerate(MODEL_ORDER):
        if k not in all_models:
            continue
        m = all_models[k]
        is_sel = k == selected_key
        fig.add_trace(
            go.Scatter(
                x=m["pr_curve"]["recall"],
                y=m["pr_curve"]["precision"],
                mode="lines",
                name=f"{m['short_name']} ({m['metrics']['pr_auc']:.4f})",
                line=dict(
                    width=3.5 if is_sel else 1.8,
                    color=PALETTE["diabetic"] if is_sel else colors[idx % len(colors)],
                ),
                opacity=1.0 if is_sel else 0.55,
            )
        )
    baseline = pos_rate / 100.0
    fig.add_hline(
        y=baseline,
        line_dash="dash",
        line_color="#94a3b8",
        annotation_text=f"No-Skill Baseline ({baseline:.3f})",
        annotation_position="top right",
    )
    style_figure(fig, height=390)
    fig.update_layout(
        title="Precision-Recall Curves (Imbalanced Class Evaluation)",
        legend=dict(font=dict(size=11), y=0.98, x=0.52, bgcolor="rgba(255,255,255,0.85)"),
    )
    fig.update_xaxes(title="Recall")
    fig.update_yaxes(title="Precision", range=[0, 1.02])
    return fig


def _build_threshold_tuning(model_info: dict) -> go.Figure:
    sweep = pd.DataFrame(model_info["threshold_sweep"]).sort_values("threshold")
    fig = go.Figure()
    for col, label, color in [
        ("precision", "Precision", "#2563EB"),
        ("recall", "Recall", PALETTE["diabetic"]),
        ("f1", "F1-Score", PALETTE["non_diabetic"]),
        ("f2", "F2-Score (Clinical)", "#F59E0B"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=sweep["threshold"],
                y=sweep[col],
                mode="lines+markers",
                name=label,
                line=dict(width=2.5, color=color),
                marker=dict(size=6),
            )
        )
    fig.add_vline(
        x=model_info["threshold"],
        line_dash="dash",
        line_color="#172554",
        annotation_text=f"F1 Opt t={model_info['threshold']:.2f}",
        annotation_position="top right",
    )
    style_figure(fig, height=390)
    fig.update_layout(title=f"Threshold Tradeoff — {model_info['short_name']}")
    fig.update_xaxes(title="Decision Threshold (Probability Cutoff)")
    fig.update_yaxes(title="Score", range=[0, 1.0])
    return fig


def _build_feature_importance(model_info: dict) -> go.Figure:
    fi = model_info.get("feature_importance", [])
    if not fi:
        return empty_figure("Feature importance not available for this model")

    fi_df = pd.DataFrame(fi).sort_values("importance", ascending=True)
    fig = px.bar(
        fi_df,
        x="importance",
        y="feature",
        orientation="h",
        text="importance",
        title=f"Top 15 Most Influential Features — {model_info['name']}",
        color="importance",
        color_continuous_scale="Blues",
    )
    fig.update_traces(
        texttemplate="%{x:.1f}%",
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{y}<br>Relative Importance: %{x:.2f}%<extra></extra>",
    )
    style_figure(fig, height=440)
    fig.update_layout(
        coloraxis_showscale=False,
        margin=dict(l=185, r=50, t=65, b=45),
    )
    fig.update_xaxes(title="Normalized Importance (%)")
    fig.update_yaxes(title=None)
    return fig


@dash.callback(
    Output("mp_model_notes", "children"),
    Output("mp_kpi_roc_auc", "children"),
    Output("mp_kpi_threshold_sub", "children"),
    Output("mp_kpi_pr_auc", "children"),
    Output("mp_kpi_f1", "children"),
    Output("mp_kpi_recall", "children"),
    Output("mp_kpi_precision", "children"),
    Output("mp_kpi_accuracy", "children"),
    Output("mp_benchmark_bar", "figure"),
    Output("mp_class_metrics_bar", "figure"),
    Output("mp_comparison_table", "children"),
    Output("mp_confusion_matrix", "figure"),
    Output("mp_roc_curves", "figure"),
    Output("mp_pr_curves", "figure"),
    Output("mp_threshold_tuning", "figure"),
    Output("mp_feature_importance", "figure"),
    Input("mp_model_selector", "value"),
    Input("mp_metric_selector", "value"),
)
def update_model_performance(selected_key, metric_key):
    """Refresh all KPIs, comparison table, and diagnostic plots for the selected model."""
    latest = _load_evaluation()
    all_models = latest.get("models", {})
    meta = latest.get("dataset", {})

    if not all_models or selected_key not in all_models:
        empty = empty_figure("Model evaluation artifacts not found. Run train_models.py first.")
        return (
            "No evaluation data",
            "--",
            "",
            "--",
            "--",
            "--",
            "--",
            "--",
            empty,
            empty,
            html.P("No model metrics available."),
            empty,
            empty,
            empty,
            empty,
            empty,
        )

    m = all_models[selected_key]
    met = m["metrics"]
    pos_rate = meta.get("positive_rate_pct", 15.29)

    return (
        m["notes"],
        f"{met['roc_auc']:.4f}",
        f"Decision threshold t = {m['threshold']:.2f} (Clinical F2 t = {m['clinical_threshold']:.2f})",
        f"{met['pr_auc']:.4f}",
        f"{met['f1']:.4f}",
        f"{met['recall'] * 100:.1f}%",
        f"{met['precision'] * 100:.1f}%",
        f"{met['accuracy'] * 100:.1f}%",
        _build_benchmark_bar(all_models, selected_key, metric_key),
        _build_class_metrics_bar(all_models),
        _build_comparison_table(all_models, selected_key),
        _build_confusion_matrix(m),
        _build_roc_curves(all_models, selected_key),
        _build_pr_curves(all_models, selected_key, pos_rate),
        _build_threshold_tuning(m),
        _build_feature_importance(m),
    )
