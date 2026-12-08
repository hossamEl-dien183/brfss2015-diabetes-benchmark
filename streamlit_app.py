"""Streamlit build of the Diabetes Analytics & ML Dashboard.

The same dashboard as the Dash app (app.py and pages/), rebuilt for Streamlit
Community Cloud. It reads the same files the Dash app reads:
data/diabetes_dashboard_df.csv and the joblib pipelines plus
models/model_evaluation.json. No number on this page is typed in by hand.
"""

from __future__ import annotations

import json
from functools import lru_cache

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.data_utils import (
    AGE_GROUP_ORDER,
    AGE_LABELS,
    ALL_VALUE,
    BMI_CATEGORY_ORDER,
    EDUCATION_LABELS,
    GENHLTH_LABELS,
    HEALTH_STATUS_ORDER,
    INCOME_LABELS,
    MODELS_DIR,
    PALETTE,
    compute_bmi_category,
    compute_health_status,
    empty_figure,
    filter_dataframe,
    get_dataframe,
    prevalence_table,
    style_figure,
)

EVAL_PATH = MODELS_DIR / "model_evaluation.json"

MODEL_ORDER = [
    "stacking_ensemble",
    "voting_ensemble",
    "xgboost",
    "lightgbm",
    "random_forest",
    "logistic_regression",
    "decision_tree",
]

FEATURE_COLUMNS = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
    "BMI_Category",
    "AnyHealthIssue",
    "Health_Status",
    "TotalUnhealthyDays",
]

HIGH_RISK_PRESET = {
    "age": 10, "sex": 1, "bmi": 36, "genhlth": 4, "physhlth": 15, "menthlth": 5,
    "highbp": 1, "highchol": 1, "cholcheck": 1, "heart": 1, "stroke": 0, "diffwalk": 1,
    "smoker": 1, "physact": 0, "fruits": 0, "veggies": 0, "alcohol": 0, "healthcare": 1,
    "nodoc": 0, "education": 4, "income": 3,
}

LOW_RISK_PRESET = {
    "age": 3, "sex": 0, "bmi": 22, "genhlth": 1, "physhlth": 0, "menthlth": 0,
    "highbp": 0, "highchol": 0, "cholcheck": 1, "heart": 0, "stroke": 0, "diffwalk": 0,
    "smoker": 0, "physact": 1, "fruits": 1, "veggies": 1, "alcohol": 0, "healthcare": 1,
    "nodoc": 0, "education": 6, "income": 8,
}

DEFAULT_PRESET = {
    "age": 8, "sex": 0, "bmi": 28, "genhlth": 3, "physhlth": 2, "menthlth": 0,
    "highbp": 1, "highchol": 0, "cholcheck": 1, "heart": 0, "stroke": 0, "diffwalk": 0,
    "smoker": 0, "physact": 1, "fruits": 1, "veggies": 1, "alcohol": 0, "healthcare": 1,
    "nodoc": 0, "education": 5, "income": 6,
}

PRESETS = {
    "Typical patient": DEFAULT_PRESET,
    "High-risk patient": HIGH_RISK_PRESET,
    "Low-risk patient": LOW_RISK_PRESET,
}

st.set_page_config(
    page_title="Diabetes Analytics Dashboard",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.block-container {padding-top: 1.1rem; padding-bottom: 3rem; max-width: 1400px;}
.app-header {background: linear-gradient(135deg, #172554 0%, #1e3a8a 100%); color: #ffffff;
  padding: 24px 30px; border-radius: 14px; margin-bottom: 18px;}
.app-header h1 {color: #ffffff; font-size: 1.85rem; margin: 0 0 6px 0; font-weight: 700;}
.app-header p {color: #cbd5e1; margin: 0; font-size: 0.94rem;}
.kpi-grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 14px; margin: 4px 0 14px 0;}
.kpi-card {background: #ffffff; border-radius: 10px; padding: 15px 18px;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08); border-left: 4px solid #172554;}
.kpi-card.accent-coral {border-left-color: #E76F51;}
.kpi-card.accent-teal {border-left-color: #2A9D8F;}
.kpi-card.accent-blue {border-left-color: #2563EB;}
.kpi-label {color: #64748b; font-size: 0.78rem; text-transform: uppercase;
  letter-spacing: 0.06em; margin: 0 0 6px 0;}
.kpi-value {color: #172554; font-size: 1.6rem; font-weight: 700; margin: 0;}
.section-title {color: #243B64; font-size: 1.12rem; font-weight: 650; margin: 26px 0 2px 0;}
.section-sub {color: #64748b; font-size: 0.86rem; margin: 0 0 8px 0;}
.chip {display: inline-block; background: #eff6ff; color: #172554; border-radius: 999px;
  padding: 4px 12px; font-size: 0.8rem; margin: 2px 6px 2px 0;}
.chip-row {margin: 6px 0 10px 0;}
.risk-banner {border-radius: 10px; padding: 15px 20px; margin: 8px 0 12px 0;}
.risk-high {background: #fee2e2; color: #991b1b;}
.risk-moderate {background: #fef3c7; color: #92400e;}
.risk-low {background: #dcfce7; color: #166534;}
.risk-banner h3 {margin: 0 0 4px 0; font-size: 1.2rem;}
.risk-banner p {margin: 0; font-size: 0.88rem;}
.demo-note {background: #fff7ed; border: 1px solid #fed7aa; border-left: 4px solid #F59E0B;
  border-radius: 10px; padding: 14px 18px; margin: 6px 0 16px 0; color: #7c2d12;
  font-size: 0.88rem; line-height: 1.45;}
.demo-note strong {color: #9a3412;}
.form-title {color: #243B64; font-size: 1rem; font-weight: 650; margin: 18px 0 4px 0;}
</style>
"""


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    """The same dataframe the Dash pages load through utils/data_utils.py."""
    return get_dataframe()


@st.cache_data(show_spinner=False)
def load_evaluation() -> dict:
    if not EVAL_PATH.exists():
        return {"dataset": {}, "models": {}}
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner=False)
def load_pipeline(filename: str):
    return joblib.load(MODELS_DIR / filename)


def kpi_cards(items: list[tuple[str, str, str]]) -> None:
    cells = "".join(
        f'<div class="kpi-card {accent}"><p class="kpi-label">{label}</p>'
        f'<p class="kpi-value">{value}</p></div>'
        for label, value, accent in items
    )
    st.markdown(f'<div class="kpi-grid">{cells}</div>', unsafe_allow_html=True)


def section_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<p class="section-title">{title}</p><p class="section-sub">{subtitle}</p>',
        unsafe_allow_html=True,
    )


def chart(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# Overview charts
# ---------------------------------------------------------------------------
def overview_diabetes_donut(data: pd.DataFrame) -> go.Figure:
    counts = (
        data["Diabetes_Label"]
        .value_counts()
        .reindex(["Non-Diabetic", "Diabetic"], fill_value=0)
        .rename_axis("Status")
        .reset_index(name="Patients")
    )
    fig = px.pie(
        counts,
        names="Status",
        values="Patients",
        hole=0.55,
        title="Diabetes Distribution",
        color="Status",
        color_discrete_map={
            "Non-Diabetic": PALETTE["non_diabetic"],
            "Diabetic": PALETTE["diabetic"],
        },
    )
    fig.update_traces(
        textinfo="percent+label",
        marker=dict(line=dict(color="#FFFFFF", width=2)),
        hovertemplate="%{label}<br>Patients: %{value:,}<br>Share: %{percent}<extra></extra>",
    )
    return style_figure(fig)


def overview_age_bar(data: pd.DataFrame) -> go.Figure:
    age_order = list(AGE_LABELS.values())
    counts = (
        data["Age_Label"]
        .value_counts()
        .reindex(age_order, fill_value=0)
        .rename_axis("Age Bracket")
        .reset_index(name="Patients")
    )
    fig = px.bar(
        counts,
        x="Patients",
        y="Age Bracket",
        orientation="h",
        text="Patients",
        title="Patient Distribution by Age Bracket",
        color_discrete_sequence=[PALETTE["slate_blue"]],
    )
    fig.update_traces(
        texttemplate="%{x:,}",
        textposition="outside",
        cliponaxis=False,
        hovertemplate="Age %{y}<br>Patients: %{x:,}<extra></extra>",
    )
    style_figure(fig)
    fig.update_layout(
        yaxis=dict(title=None, categoryorder="array", categoryarray=age_order),
        xaxis_title="Number of Patients",
        margin=dict(l=75, r=55, t=65, b=45),
    )
    return fig


def overview_gender_bar(data: pd.DataFrame) -> go.Figure:
    counts = (
        data["Gender_Label"]
        .value_counts()
        .reindex(["Female", "Male"], fill_value=0)
        .rename_axis("Gender")
        .reset_index(name="Patients")
    )
    fig = px.bar(
        counts,
        x="Gender",
        y="Patients",
        text="Patients",
        color="Gender",
        title="Gender Distribution",
        color_discrete_map={"Female": "#4C72B0", "Male": "#2A9D8F"},
    )
    fig.update_traces(
        texttemplate="%{y:,}",
        textposition="outside",
        cliponaxis=False,
        showlegend=False,
        hovertemplate="%{x}<br>Patients: %{y:,}<extra></extra>",
    )
    style_figure(fig)
    fig.update_yaxes(title="Number of Patients")
    fig.update_xaxes(title=None)
    return fig


def overview_bmi_bar(data: pd.DataFrame) -> go.Figure:
    counts = (
        data["BMI_Category"]
        .value_counts()
        .reindex(BMI_CATEGORY_ORDER, fill_value=0)
        .rename_axis("BMI Category")
        .reset_index(name="Patients")
    )
    fig = px.bar(
        counts,
        x="BMI Category",
        y="Patients",
        text="Patients",
        title="BMI Category Distribution",
        color_discrete_sequence=["#2563EB"],
    )
    fig.update_traces(
        texttemplate="%{y:,}",
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{x}<br>Patients: %{y:,}<extra></extra>",
    )
    style_figure(fig)
    fig.update_yaxes(title="Number of Patients")
    fig.update_xaxes(title=None, tickangle=-25)
    return fig


# ---------------------------------------------------------------------------
# Patient Analysis charts
# ---------------------------------------------------------------------------
def pa_age_chart(data: pd.DataFrame) -> go.Figure:
    age_order = list(AGE_LABELS.values())
    summary = prevalence_table(data, "Age_Label", order=age_order)
    if summary.empty:
        return empty_figure()
    fig = px.bar(
        summary,
        x="Age_Label",
        y="Diabetic (%)",
        text="Diabetic (%)",
        custom_data=["Diabetic", "Patients"],
        title="Diabetes Prevalence by Age Bracket",
        labels={"Age_Label": "Age Bracket", "Diabetic (%)": "Diabetic Patients (%)"},
        color_discrete_sequence=[PALETTE["diabetic"]],
    )
    fig.update_traces(
        texttemplate="%{y:.1f}%",
        textposition="outside",
        cliponaxis=False,
        hovertemplate=(
            "Age %{x}<br>Prevalence: %{y:.1f}%<br>"
            "Diabetic: %{customdata[0]:,}<br>Total: %{customdata[1]:,}<extra></extra>"
        ),
    )
    style_figure(fig)
    fig.update_yaxes(
        title="Diabetic Patients (%)",
        ticksuffix="%",
        range=[0, max(35, summary["Diabetic (%)"].max() * 1.18)],
    )
    fig.update_xaxes(title=None)
    return fig


def pa_gender_chart(data: pd.DataFrame) -> go.Figure:
    summary = prevalence_table(data, "Gender_Label", order=["Female", "Male"])
    if summary.empty:
        return empty_figure()
    melted = summary.melt(
        id_vars=["Gender_Label", "Patients", "Diabetic"],
        value_vars=["Diabetic (%)", "Non-Diabetic (%)"],
        var_name="Status",
        value_name="Share",
    )
    melted["Status"] = melted["Status"].map(
        {"Diabetic (%)": "Diabetic", "Non-Diabetic (%)": "Non-Diabetic"}
    )
    fig = px.bar(
        melted,
        x="Gender_Label",
        y="Share",
        color="Status",
        barmode="group",
        text="Share",
        title="Diabetes Share by Gender",
        color_discrete_map={
            "Diabetic": PALETTE["diabetic"],
            "Non-Diabetic": PALETTE["non_diabetic"],
        },
        category_orders={"Status": ["Diabetic", "Non-Diabetic"]},
    )
    fig.update_traces(
        texttemplate="%{y:.1f}%",
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{x}<br>%{fullData.name}: %{y:.1f}%<extra></extra>",
    )
    style_figure(fig)
    fig.update_yaxes(title="Patients (%)", ticksuffix="%", range=[0, 112])
    fig.update_xaxes(title=None)
    return fig


def pa_conditions_chart(data: pd.DataFrame) -> go.Figure:
    work = data[["HighBP", "HighChol", "Diabetes_binary"]].copy()
    labels = {
        (0, 0): "Neither",
        (0, 1): "High Chol Only",
        (1, 0): "High BP Only",
        (1, 1): "Both (High BP & Chol)",
    }
    work["Condition Group"] = [
        labels.get((bp, ch), "Other") for bp, ch in zip(work["HighBP"], work["HighChol"])
    ]
    order = ["Neither", "High Chol Only", "High BP Only", "Both (High BP & Chol)"]
    summary = prevalence_table(work, "Condition Group", order=order)
    if summary.empty:
        return empty_figure()
    fig = px.bar(
        summary,
        x="Diabetic (%)",
        y="Condition Group",
        orientation="h",
        text="Diabetic (%)",
        custom_data=["Diabetic", "Patients"],
        title="Diabetes Prevalence by BP & Cholesterol",
        color="Diabetic (%)",
        color_continuous_scale="Oranges",
    )
    fig.update_traces(
        texttemplate="%{x:.1f}%",
        textposition="outside",
        cliponaxis=False,
        hovertemplate=(
            "%{y}<br>Prevalence: %{x:.1f}%<br>"
            "Diabetic: %{customdata[0]:,}<br>Total: %{customdata[1]:,}<extra></extra>"
        ),
    )
    style_figure(fig)
    fig.update_layout(coloraxis_showscale=False, margin=dict(l=145, r=45, t=65, b=45))
    fig.update_xaxes(
        title="Diabetic Patients (%)",
        ticksuffix="%",
        range=[0, max(40, summary["Diabetic (%)"].max() * 1.18)],
    )
    fig.update_yaxes(title=None)
    return fig


def pa_bmi_chart(data: pd.DataFrame) -> go.Figure:
    summary = prevalence_table(data, "BMI_Category", order=BMI_CATEGORY_ORDER)
    if summary.empty:
        return empty_figure()
    fig = px.line(
        summary,
        x="BMI_Category",
        y="Diabetic (%)",
        markers=True,
        custom_data=["Diabetic", "Patients"],
        title="Diabetes Prevalence Across BMI Categories",
        color_discrete_sequence=[PALETTE["diabetic"]],
    )
    fig.update_traces(
        line=dict(width=3),
        marker=dict(size=10),
        hovertemplate=(
            "%{x}<br>Prevalence: %{y:.1f}%<br>"
            "Diabetic: %{customdata[0]:,}<br>Total: %{customdata[1]:,}<extra></extra>"
        ),
    )
    style_figure(fig)
    fig.update_yaxes(title="Diabetic Patients (%)", ticksuffix="%", rangemode="tozero")
    fig.update_xaxes(title=None, tickangle=-25)
    return fig


def pa_genhlth_chart(data: pd.DataFrame) -> go.Figure:
    order = list(GENHLTH_LABELS.values())
    summary = prevalence_table(data, "GenHlth_Label", order=order)
    if summary.empty:
        return empty_figure()
    fig = px.bar(
        summary,
        x="GenHlth_Label",
        y="Diabetic (%)",
        text="Diabetic (%)",
        custom_data=["Diabetic", "Patients"],
        title="Diabetes Prevalence by Self-Reported General Health",
        color="Diabetic (%)",
        color_continuous_scale="Tealgrn",
    )
    fig.update_traces(
        texttemplate="%{y:.1f}%",
        textposition="outside",
        cliponaxis=False,
        hovertemplate=(
            "%{x}<br>Prevalence: %{y:.1f}%<br>"
            "Diabetic: %{customdata[0]:,}<br>Total: %{customdata[1]:,}<extra></extra>"
        ),
    )
    style_figure(fig)
    fig.update_layout(coloraxis_showscale=False)
    fig.update_yaxes(
        title="Diabetic Patients (%)",
        ticksuffix="%",
        range=[0, max(45, summary["Diabetic (%)"].max() * 1.18)],
    )
    fig.update_xaxes(title=None)
    return fig


def pa_lifestyle_chart(data: pd.DataFrame) -> go.Figure:
    factors = [
        ("DiffWalk", "Difficulty Walking"),
        ("HeartDiseaseorAttack", "Heart Disease / Attack"),
        ("Stroke", "Stroke History"),
        ("Smoker", "Smoker"),
        ("PhysActivity", "Physical Activity"),
        ("Veggies", "Daily Vegetables"),
        ("Fruits", "Daily Fruits"),
        ("HvyAlcoholConsump", "Heavy Alcohol"),
    ]
    rows = []
    for col, label in factors:
        for val, val_name in [(1, "Yes"), (0, "No")]:
            sub = data[data[col] == val]
            if len(sub) > 0:
                rows.append(
                    {
                        "Factor": label,
                        "Status": val_name,
                        "Diabetic (%)": sub["Diabetes_binary"].mean() * 100.0,
                        "Patients": len(sub),
                    }
                )
    if not rows:
        return empty_figure()
    plot_df = pd.DataFrame(rows)
    fig = px.bar(
        plot_df,
        x="Diabetic (%)",
        y="Factor",
        color="Status",
        barmode="group",
        orientation="h",
        custom_data=["Patients"],
        title="Diabetes Rate: Presence (Yes) vs Absence (No) of Clinical & Lifestyle Factors",
        color_discrete_map={"Yes": PALETTE["diabetic"], "No": PALETTE["non_diabetic"]},
    )
    fig.update_traces(
        hovertemplate=(
            "%{y} (%{fullData.name})<br>Prevalence: %{x:.1f}%<br>"
            "Patients: %{customdata[0]:,}<extra></extra>"
        )
    )
    style_figure(fig, height=390)
    fig.update_layout(margin=dict(l=155, r=30, t=65, b=45))
    fig.update_xaxes(title="Diabetic Patients (%)", ticksuffix="%")
    fig.update_yaxes(title=None)
    return fig


def pa_health_status_chart(data: pd.DataFrame) -> go.Figure:
    summary = prevalence_table(data, "Health_Status", order=HEALTH_STATUS_ORDER)
    if summary.empty:
        return empty_figure()
    fig = px.bar(
        summary,
        x="Health_Status",
        y="Diabetic (%)",
        text="Diabetic (%)",
        custom_data=["Diabetic", "Patients"],
        title="Diabetes Rate by Unhealthy Days Profile (Health_Status)",
        color="Health_Status",
        color_discrete_sequence=["#2A9D8F", "#3B82F6", "#F59E0B", "#E76F51"],
    )
    fig.update_traces(
        texttemplate="%{y:.1f}%",
        textposition="outside",
        cliponaxis=False,
        showlegend=False,
        hovertemplate=(
            "%{x}<br>Prevalence: %{y:.1f}%<br>"
            "Diabetic: %{customdata[0]:,}<br>Total: %{customdata[1]:,}<extra></extra>"
        ),
    )
    style_figure(fig)
    fig.update_yaxes(
        title="Diabetic Patients (%)",
        ticksuffix="%",
        range=[0, max(28, summary["Diabetic (%)"].max() * 1.2)],
    )
    fig.update_xaxes(title=None)
    return fig


def pa_income_chart(data: pd.DataFrame) -> go.Figure:
    order = list(INCOME_LABELS.values())
    summary = prevalence_table(data, "Income_Label", order=order)
    if summary.empty:
        return empty_figure()
    fig = px.line(
        summary,
        x="Income_Label",
        y="Diabetic (%)",
        markers=True,
        custom_data=["Diabetic", "Patients"],
        title="Diabetes Prevalence Across Income Brackets",
        color_discrete_sequence=[PALETTE["slate_blue"]],
    )
    fig.update_traces(
        line=dict(width=3),
        marker=dict(size=9),
        hovertemplate=(
            "Income %{x}<br>Prevalence: %{y:.1f}%<br>"
            "Diabetic: %{customdata[0]:,}<br>Total: %{customdata[1]:,}<extra></extra>"
        ),
    )
    style_figure(fig)
    fig.update_yaxes(title="Diabetic Patients (%)", ticksuffix="%", rangemode="tozero")
    fig.update_xaxes(title=None, tickangle=-20)
    return fig


def pa_correlation_heatmap(data: pd.DataFrame) -> go.Figure:
    cols = [
        "Diabetes_binary",
        "GenHlth",
        "HighBP",
        "BMI",
        "DiffWalk",
        "HighChol",
        "Age",
        "HeartDiseaseorAttack",
        "PhysHlth",
        "TotalUnhealthyDays",
        "MentHlth",
        "PhysActivity",
        "Education",
        "Income",
    ]
    available = [c for c in cols if c in data.columns]
    corr = data[available].corr(method="spearman", numeric_only=True)
    if corr.empty or corr.shape[0] < 2:
        return empty_figure("Not enough data for correlation", height=520)
    rename_map = {
        "Diabetes_binary": "Diabetes",
        "GenHlth": "GenHlth",
        "HighBP": "High BP",
        "BMI": "BMI",
        "DiffWalk": "DiffWalk",
        "HighChol": "High Chol",
        "Age": "Age",
        "HeartDiseaseorAttack": "Heart Disease",
        "PhysHlth": "PhysHlth",
        "TotalUnhealthyDays": "Unhealthy Days",
        "MentHlth": "MentHlth",
        "PhysActivity": "PhysActivity",
        "Education": "Education",
        "Income": "Income",
    }
    corr = corr.rename(index=rename_map, columns=rename_map)
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            reversescale=True,
            text=corr.round(2).values,
            texttemplate="%{text}",
            hovertemplate="%{y} vs %{x}<br>Spearman r: %{z:.2f}<extra></extra>",
            colorbar=dict(title="r"),
        )
    )
    fig.update_layout(
        title=dict(
            text="Spearman Correlation Matrix Between Health & Demographic Features",
            font=dict(size=17, color="#172554"),
            x=0.02,
        ),
        xaxis=dict(side="bottom", tickangle=-30),
        yaxis=dict(autorange="reversed"),
        height=560,
        margin=dict(l=120, r=35, t=65, b=95),
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, Arial, sans-serif", size=11.5, color="#334155"),
    )
    return fig


# ---------------------------------------------------------------------------
# Model Performance charts
# ---------------------------------------------------------------------------
METRIC_LABELS = {
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
    "f1": "Diabetic F1-Score",
    "f2": "Diabetic F2-Score",
    "recall": "Diabetic Recall",
    "precision": "Diabetic Precision",
    "accuracy": "Test Accuracy",
}


def mp_benchmark_bar(all_models: dict, selected_key: str, metric_key: str) -> go.Figure:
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
        title=f"Model Ranking by {METRIC_LABELS.get(metric_key, metric_key)}",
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
    fig.update_xaxes(
        range=[0, min(1.08, max(0.5, plot_df["Score"].max() * 1.15))],
        title=METRIC_LABELS.get(metric_key, ""),
    )
    fig.update_yaxes(title=None)
    return fig


def mp_class_metrics_bar(all_models: dict) -> go.Figure:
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


def mp_comparison_table(all_models: dict, selected_key: str) -> pd.DataFrame:
    best_roc = max(m["metrics"]["roc_auc"] for m in all_models.values())
    rows = []
    for k in MODEL_ORDER:
        if k not in all_models:
            continue
        m = all_models[k]
        met = m["metrics"]
        rows.append(
            {
                "Model": ("▶ " if k == selected_key else "") + m["name"],
                "Threshold (t)": f"{m['threshold']:.2f}",
                "ROC-AUC": f"{met['roc_auc']:.4f}",
                "PR-AUC": f"{met['pr_auc']:.4f}",
                "Accuracy": f"{met['accuracy']:.4f}",
                "Precision": f"{met['precision']:.4f}",
                "Recall": f"{met['recall']:.4f}",
                "F1-Score": f"{met['f1']:.4f}",
                "F2-Score": f"{met['f2']:.4f}",
                "Flag": "Top AUC" if met["roc_auc"] == best_roc else "",
            }
        )
    return pd.DataFrame(rows)


def mp_confusion_matrix(model_info: dict) -> go.Figure:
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


def mp_roc_curves(all_models: dict, selected_key: str) -> go.Figure:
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


def mp_pr_curves(all_models: dict, selected_key: str, pos_rate: float) -> go.Figure:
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


def mp_threshold_tuning(model_info: dict) -> go.Figure:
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


def mp_feature_importance(model_info: dict) -> go.Figure:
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
    fig.update_layout(coloraxis_showscale=False, margin=dict(l=185, r=50, t=65, b=45))
    fig.update_xaxes(title="Normalized Importance (%)")
    fig.update_yaxes(title=None)
    return fig


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------
def render_overview(df: pd.DataFrame) -> None:
    st.markdown("### Overview")
    st.caption(
        "Diabetes Data Analysis Summary — BRFSS 2015 Cleaned Dataset "
        f"({len(df):,} patients)"
    )

    f1, f2, f3 = st.columns(3)
    age_group = f1.selectbox(
        "Age Group",
        [ALL_VALUE] + AGE_GROUP_ORDER,
        format_func=lambda v: "All Ages" if v == ALL_VALUE else v,
        key="ov_age",
    )
    gender = f2.selectbox(
        "Gender",
        [ALL_VALUE, "Female", "Male"],
        format_func=lambda v: "All Genders" if v == ALL_VALUE else v,
        key="ov_gender",
    )
    diabetes_status = f3.selectbox(
        "Diabetes Status",
        [ALL_VALUE, "1", "0"],
        format_func=lambda v: {"__all__": "All", "1": "Diabetic", "0": "Non-Diabetic"}[v],
        key="ov_diabetes",
    )

    c1, c2, c3 = st.columns(3)
    highbp = c1.checkbox("High Blood Pressure", key="ov_highbp")
    highchol = c2.checkbox("High Cholesterol", key="ov_highchol")
    heart = c3.checkbox("Heart Disease / Attack", key="ov_heart")

    filtered = filter_dataframe(df, {"Age_Group": age_group, "Gender_Label": gender})
    if diabetes_status != ALL_VALUE:
        filtered = filtered[filtered["Diabetes_binary"] == int(diabetes_status)]
    if highbp:
        filtered = filtered[filtered["HighBP"] == 1]
    if highchol:
        filtered = filtered[filtered["HighChol"] == 1]
    if heart:
        filtered = filtered[filtered["HeartDiseaseorAttack"] == 1]

    total = len(filtered)
    diabetic = int(filtered["Diabetes_binary"].sum()) if total else 0
    avg_bmi = filtered["BMI"].mean() if total else float("nan")
    prevalence = (diabetic / total * 100.0) if total else 0.0

    kpi_cards(
        [
            ("Diabetes Patients", f"{diabetic:,}" if total else "--", "accent-coral"),
            ("Total Patients", f"{total:,}", ""),
            ("Average BMI", f"{avg_bmi:.2f}" if total else "--", "accent-blue"),
            ("Diabetes Prevalence", f"{prevalence:.2f}%", "accent-teal"),
        ]
    )

    if total == 0:
        st.info("No patients match the selected filters.")
        chart(empty_figure())
        return

    left, right = st.columns(2)
    with left:
        chart(overview_diabetes_donut(filtered))
    with right:
        chart(overview_age_bar(filtered))
    left, right = st.columns(2)
    with left:
        chart(overview_gender_bar(filtered))
    with right:
        chart(overview_bmi_bar(filtered))


def render_patient_analysis(df: pd.DataFrame) -> None:
    st.markdown("### Patient Analysis")
    st.caption(
        "Detailed analysis of demographics, cardiometabolic risks, lifestyle, "
        "and feature correlations"
    )

    f1, f2, f3, f4 = st.columns(4)
    age_group = f1.selectbox(
        "Age Group", [ALL_VALUE] + AGE_GROUP_ORDER,
        format_func=lambda v: "All Ages" if v == ALL_VALUE else v, key="pa_age",
    )
    gender = f2.selectbox(
        "Gender", [ALL_VALUE, "Female", "Male"],
        format_func=lambda v: "All Genders" if v == ALL_VALUE else v, key="pa_gender",
    )
    bmi_cat = f3.selectbox(
        "BMI Category", [ALL_VALUE] + BMI_CATEGORY_ORDER,
        format_func=lambda v: "All Categories" if v == ALL_VALUE else v, key="pa_bmi",
    )
    genhlth = f4.selectbox(
        "General Health", [ALL_VALUE] + list(GENHLTH_LABELS.values()),
        format_func=lambda v: "All Levels" if v == ALL_VALUE else v, key="pa_genhlth",
    )

    f5, f6, f7, f8 = st.columns(4)
    health_status = f5.selectbox(
        "Health Status", [ALL_VALUE] + HEALTH_STATUS_ORDER,
        format_func=lambda v: "All Statuses" if v == ALL_VALUE else v, key="pa_hstatus",
    )
    highbp = f6.selectbox(
        "High Blood Pressure", [ALL_VALUE, 1, 0],
        format_func=lambda v: "All" if v == ALL_VALUE else ("Yes" if v == 1 else "No"),
        key="pa_highbp",
    )
    highchol = f7.selectbox(
        "High Cholesterol", [ALL_VALUE, 1, 0],
        format_func=lambda v: "All" if v == ALL_VALUE else ("Yes" if v == 1 else "No"),
        key="pa_highchol",
    )
    physact = f8.selectbox(
        "Physical Activity", [ALL_VALUE, 1, 0],
        format_func=lambda v: "All" if v == ALL_VALUE else ("Yes" if v == 1 else "No"),
        key="pa_physact",
    )

    filtered = filter_dataframe(
        df,
        {
            "Age_Group": age_group,
            "Gender_Label": gender,
            "BMI_Category": bmi_cat,
            "GenHlth_Label": genhlth,
            "Health_Status": health_status,
            "HighBP": highbp,
            "HighChol": highchol,
            "PhysActivity": physact,
        },
    )

    if filtered.empty:
        st.info("No patients match the selected filters.")
        return

    kpi_cards(
        [
            ("Diabetes Patients", f"{int(filtered['Diabetes_binary'].eq(1).sum()):,}", "accent-coral"),
            ("Diabetes Prevalence", f"{filtered['Diabetes_binary'].mean() * 100:.2f}%", "accent-teal"),
            ("Average BMI", f"{filtered['BMI'].mean():.2f}", "accent-blue"),
            ("Avg Unhealthy Days", f"{filtered['TotalUnhealthyDays'].mean():.2f}", ""),
            ("High BP Rate", f"{filtered['HighBP'].mean() * 100:.2f}%", "accent-coral"),
            ("High Cholesterol Rate", f"{filtered['HighChol'].mean() * 100:.2f}%", "accent-blue"),
        ]
    )

    section_header("Patient Profile", "Diabetes prevalence across age brackets and sex")
    left, right = st.columns(2)
    with left:
        chart(pa_age_chart(filtered))
    with right:
        chart(pa_gender_chart(filtered))

    section_header("Risk Factors", "Cardiometabolic comorbidities and BMI risk progression")
    left, right = st.columns(2)
    with left:
        chart(pa_conditions_chart(filtered))
    with right:
        chart(pa_bmi_chart(filtered))

    section_header("Clinical & Lifestyle", "Self-reported general health, mobility, and daily habits")
    left, right = st.columns(2)
    with left:
        chart(pa_genhlth_chart(filtered))
    with right:
        chart(pa_lifestyle_chart(filtered))

    section_header(
        "Health Burden & Socioeconomic Factors",
        "Engineered health status, unhealthy days, and income trends",
    )
    left, right = st.columns(2)
    with left:
        chart(pa_health_status_chart(filtered))
    with right:
        chart(pa_income_chart(filtered))

    section_header(
        "Correlation",
        "Spearman rank correlation across key clinical & behavioral features",
    )
    chart(pa_correlation_heatmap(filtered))


def render_model_performance(eval_data: dict) -> None:
    all_models = eval_data.get("models", {})
    meta = eval_data.get("dataset", {})

    st.markdown("### Model Performance")
    st.caption(
        f"Evaluation across {meta.get('test_rows', 0):,} stratified test patients "
        f"({meta.get('encoded_features', 0)} processed features from the analysis notebook)"
    )

    if not all_models:
        st.error("Model evaluation artifacts not found. Run train_models.py first.")
        return

    available = [k for k in MODEL_ORDER if k in all_models]
    f1, f2 = st.columns(2)
    selected_key = f1.selectbox(
        "Select Model to Inspect",
        available,
        format_func=lambda k: all_models[k]["name"],
        key="mp_model",
    )
    metric_key = f2.selectbox(
        "Comparison Metric Focus",
        list(METRIC_LABELS),
        format_func=lambda k: {
            "roc_auc": "ROC-AUC",
            "pr_auc": "PR-AUC (Average Precision)",
            "f1": "Diabetic F1-Score",
            "f2": "Diabetic F2-Score (Clinical)",
            "recall": "Diabetic Recall",
            "precision": "Diabetic Precision",
            "accuracy": "Accuracy",
        }[k],
        key="mp_metric",
    )

    m = all_models[selected_key]
    met = m["metrics"]
    pos_rate = meta.get("positive_rate_pct", 15.29)

    st.markdown(
        f'<div class="chip-row"><span class="chip">Train: '
        f"{meta.get('train_rows', 0):,} | Test: {meta.get('test_rows', 0):,}</span>"
        f'<span class="chip">{m["notes"]}</span></div>',
        unsafe_allow_html=True,
    )

    kpi_cards(
        [
            ("Test ROC-AUC", f"{met['roc_auc']:.4f}", "accent-blue"),
            ("Test PR-AUC", f"{met['pr_auc']:.4f}", ""),
            ("Diabetic F1-Score", f"{met['f1']:.4f}", "accent-teal"),
            ("Diabetic Recall", f"{met['recall'] * 100:.1f}%", "accent-coral"),
            ("Diabetic Precision", f"{met['precision'] * 100:.1f}%", "accent-blue"),
            ("Test Accuracy", f"{met['accuracy'] * 100:.1f}%", ""),
        ]
    )
    st.caption(
        f"Decision threshold t = {m['threshold']:.2f} "
        f"(Clinical F2 t = {m['clinical_threshold']:.2f})"
    )

    section_header(
        "All-Model Benchmark Comparison",
        "Comparing baseline, tuned tree models, and ensembles on the held-out test set",
    )
    left, right = st.columns(2)
    with left:
        chart(mp_benchmark_bar(all_models, selected_key, metric_key))
    with right:
        chart(mp_class_metrics_bar(all_models))
    st.dataframe(
        mp_comparison_table(all_models, selected_key),
        hide_index=True,
        width="stretch",
    )

    section_header(
        "Classification Diagnostics",
        "Confusion matrix and ROC discrimination across all models",
    )
    left, right = st.columns(2)
    with left:
        chart(mp_confusion_matrix(m))
    with right:
        chart(mp_roc_curves(all_models, selected_key))

    section_header(
        "Threshold Optimization & Feature Importance",
        "Precision-Recall tradeoff on imbalanced data and top predictive features",
    )
    left, right = st.columns(2)
    with left:
        chart(mp_pr_curves(all_models, selected_key, pos_rate))
    with right:
        chart(mp_threshold_tuning(m))
    chart(mp_feature_importance(m))


def render_prediction(eval_data: dict) -> None:
    all_models = eval_data.get("models", {})
    st.markdown("### Prediction Demo")
    st.caption(
        "An interactive demo of the trained pipelines: change the survey answers and watch "
        "how the model score moves."
    )
    if not all_models:
        st.error("Models not loaded. Run train_models.py to generate trained pipelines.")
        return

    st.markdown(
        '<div class="demo-note"><strong>Educational demo, not a health check.</strong> '
        "This page runs a model trained on the 2015 BRFSS self-reported survey, where the "
        "answers were recorded independently of any clinical test. The score it prints is a "
        "model output on survey answers: it is not a medical device, not medical advice, "
        "and not a diagnosis. Please do not use it to judge your own or anyone else's "
        "health.</div>",
        unsafe_allow_html=True,
    )

    available = [k for k in MODEL_ORDER if k in all_models]
    preset_name = st.radio("Sample respondent", list(PRESETS), horizontal=True, key="pred_preset")
    preset = PRESETS[preset_name]
    sfx = preset_name.replace(" ", "_")
    yn = {0: "No (0)", 1: "Yes (1)"}

    st.markdown('<p class="form-title">1. Model & Threshold Mode</p>', unsafe_allow_html=True)
    g1, g2 = st.columns(2)
    model_key = g1.selectbox(
        "Prediction Model",
        available,
        format_func=lambda k: all_models[k]["name"],
        key="pred_model",
    )
    threshold_mode = g2.selectbox(
        "Threshold mode",
        ["f1", "f2"],
        format_func=lambda v: (
            "F1-optimised threshold (balances precision and recall)"
            if v == "f1"
            else "F2-optimised threshold (favours recall)"
        ),
        key="pred_threshold_mode",
    )

    st.markdown(
        '<p class="form-title">2. Demographics & Body Measurements</p>',
        unsafe_allow_html=True,
    )
    d1, d2, d3 = st.columns(3)
    age = d1.selectbox(
        "Age Bracket",
        list(AGE_LABELS),
        index=list(AGE_LABELS).index(preset["age"]),
        format_func=lambda c: AGE_LABELS[c],
        key=f"pred_age_{sfx}",
    )
    sex = d2.selectbox(
        "Sex",
        [0, 1],
        index=[0, 1].index(preset["sex"]),
        format_func=lambda v: "Female (0)" if v == 0 else "Male (1)",
        key=f"pred_sex_{sfx}",
    )
    bmi = d3.number_input(
        "BMI (12 - 98)", min_value=12, max_value=98, step=1,
        value=int(preset["bmi"]), key=f"pred_bmi_{sfx}",
    )
    d4, d5, _ = st.columns(3)
    education = d4.selectbox(
        "Education Level",
        list(EDUCATION_LABELS),
        index=list(EDUCATION_LABELS).index(preset["education"]),
        format_func=lambda c: EDUCATION_LABELS[c],
        key=f"pred_education_{sfx}",
    )
    income = d5.selectbox(
        "Annual Household Income",
        list(INCOME_LABELS),
        index=list(INCOME_LABELS).index(preset["income"]),
        format_func=lambda c: INCOME_LABELS[c],
        key=f"pred_income_{sfx}",
    )

    st.markdown(
        '<p class="form-title">3. Health & Survey Answers</p>',
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    genhlth = c1.selectbox(
        "General Health (GenHlth)",
        list(GENHLTH_LABELS),
        index=list(GENHLTH_LABELS).index(preset["genhlth"]),
        format_func=lambda c: f"{c} - {GENHLTH_LABELS[c]}",
        key=f"pred_genhlth_{sfx}",
    )
    physhlth = c2.number_input(
        "Poor Physical Health Days (0-30)", min_value=0, max_value=30, step=1,
        value=int(preset["physhlth"]), key=f"pred_physhlth_{sfx}",
    )
    menthlth = c3.number_input(
        "Poor Mental Health Days (0-30)", min_value=0, max_value=30, step=1,
        value=int(preset["menthlth"]), key=f"pred_menthlth_{sfx}",
    )

    def yes_no(label: str, key: str, column) -> int:
        return column.selectbox(
            label, [0, 1], index=[0, 1].index(preset[key]),
            format_func=lambda v: yn[v], key=f"pred_{key}_{sfx}",
        )

    c1, c2, c3 = st.columns(3)
    highbp = yes_no("High Blood Pressure", "highbp", c1)
    highchol = yes_no("High Cholesterol", "highchol", c2)
    cholcheck = yes_no("Cholesterol Check (5 yrs)", "cholcheck", c3)
    c1, c2, c3 = st.columns(3)
    heart = yes_no("Heart Disease or Attack", "heart", c1)
    stroke = yes_no("Stroke History", "stroke", c2)
    diffwalk = yes_no("Difficulty Walking", "diffwalk", c3)

    st.markdown('<p class="form-title">4. Lifestyle & Access</p>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    smoker = yes_no("Smoker (100+ cigarettes)", "smoker", c1)
    physact = yes_no("Physical Activity (30d)", "physact", c2)
    fruits = yes_no("Daily Fruits", "fruits", c3)
    c1, c2, c3 = st.columns(3)
    veggies = yes_no("Daily Vegetables", "veggies", c1)
    alcohol = yes_no("Heavy Alcohol Consumption", "alcohol", c2)
    healthcare = yes_no("Any Healthcare Coverage", "healthcare", c3)
    c1, _, _ = st.columns(3)
    nodoc = yes_no("Skipped Doctor (Cost)", "nodoc", c1)

    bmi_val = float(min(98, max(12, bmi)))
    phys_val = int(min(30, max(0, physhlth)))
    ment_val = int(min(30, max(0, menthlth)))
    bmi_cat = compute_bmi_category(bmi_val)
    health_status = compute_health_status(ment_val, phys_val)
    any_health_issue = 1 if (ment_val > 0 or phys_val > 0) else 0
    total_unhealthy = ment_val + phys_val

    input_row = pd.DataFrame(
        [
            {
                "HighBP": int(highbp),
                "HighChol": int(highchol),
                "CholCheck": int(cholcheck),
                "BMI": bmi_val,
                "Smoker": int(smoker),
                "Stroke": int(stroke),
                "HeartDiseaseorAttack": int(heart),
                "PhysActivity": int(physact),
                "Fruits": int(fruits),
                "Veggies": int(veggies),
                "HvyAlcoholConsump": int(alcohol),
                "AnyHealthcare": int(healthcare),
                "NoDocbcCost": int(nodoc),
                "GenHlth": int(genhlth),
                "MentHlth": ment_val,
                "PhysHlth": phys_val,
                "DiffWalk": int(diffwalk),
                "Sex": int(sex),
                "Age": int(age),
                "Education": int(education),
                "Income": int(income),
                "BMI_Category": bmi_cat,
                "AnyHealthIssue": any_health_issue,
                "Health_Status": health_status,
                "TotalUnhealthyDays": total_unhealthy,
            }
        ],
        columns=FEATURE_COLUMNS,
    )

    selected_info = all_models[model_key]
    selected_pipe = load_pipeline(selected_info["file"])
    prob = float(selected_pipe.predict_proba(input_row)[0, 1])
    threshold = (
        float(selected_info["clinical_threshold"])
        if threshold_mode == "f2"
        else float(selected_info["threshold"])
    )
    is_positive = prob >= threshold

    if prob >= max(threshold, 0.35):
        banner_cls = "risk-high"
        headline = f"High model score ({prob * 100:.1f}%)"
    elif is_positive:
        banner_cls = "risk-moderate"
        headline = f"Above the demo threshold ({prob * 100:.1f}%)"
    else:
        banner_cls = "risk-low"
        headline = f"Low model score ({prob * 100:.1f}%)"

    position_label = "above the demo threshold" if is_positive else "below the demo threshold"
    st.markdown(
        f'<div class="risk-banner {banner_cls}"><h3>{headline}</h3>'
        f"<p>Model: {selected_info['name']} | Score is {position_label} "
        f"(t = {threshold * 100:.0f}%)</p></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="chip-row">'
        f'<span class="chip">BMI Category: {bmi_cat}</span>'
        f'<span class="chip">Health Status: {health_status}</span>'
        f'<span class="chip">Total Unhealthy Days: {total_unhealthy}</span>'
        f'<span class="chip">Any Health Issue: {"Yes" if any_health_issue else "No"}</span>'
        "</div>",
        unsafe_allow_html=True,
    )

    gauge_fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=round(prob * 100, 1),
            number={"suffix": "%", "font": {"size": 36, "color": "#172554"}},
            delta={
                "reference": round(threshold * 100, 1),
                "increasing": {"color": PALETTE["diabetic"]},
                "decreasing": {"color": PALETTE["non_diabetic"]},
                "suffix": "% vs cutoff",
            },
            title={"text": "Model score (predicted probability)", "font": {"size": 16, "color": "#172554"}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": PALETTE["diabetic"] if is_positive else PALETTE["non_diabetic"]},
                "steps": [
                    {"range": [0, threshold * 100], "color": "#ecfdf5"},
                    {"range": [threshold * 100, 35], "color": "#fef3c7"},
                    {"range": [35, 100], "color": "#fee2e2"},
                ],
                "threshold": {
                    "line": {"color": "#172554", "width": 4},
                    "thickness": 0.8,
                    "value": threshold * 100,
                },
            },
        )
    )
    gauge_fig.update_layout(
        height=275,
        margin=dict(l=25, r=25, t=55, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, Arial, sans-serif"),
    )
    chart(gauge_fig)

    consensus_rows = []
    for k in MODEL_ORDER:
        if k not in all_models:
            continue
        info = all_models[k]
        p_model = float(load_pipeline(info["file"]).predict_proba(input_row)[0, 1]) * 100.0
        t_model = (
            float(info["clinical_threshold"]) if threshold_mode == "f2" else float(info["threshold"])
        ) * 100.0
        consensus_rows.append(
            {
                "Model": info["short_name"],
                "Probability (%)": round(p_model, 1),
                "Position": "Above threshold" if p_model >= t_model else "Below threshold",
            }
        )
    cons_df = pd.DataFrame(consensus_rows)
    cons_fig = px.bar(
        cons_df,
        x="Probability (%)",
        y="Model",
        orientation="h",
        color="Position",
        text="Probability (%)",
        title="All-Model Score Comparison for This Respondent",
        color_discrete_map={
            "Above threshold": PALETTE["diabetic"],
            "Below threshold": PALETTE["non_diabetic"],
        },
    )
    cons_fig.update_traces(
        texttemplate="%{x:.1f}%",
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{y}<br>Model score: %{x:.1f}%<extra></extra>",
    )
    style_figure(cons_fig, height=320)
    cons_fig.update_layout(
        margin=dict(l=110, r=45, t=55, b=40),
        yaxis=dict(autorange="reversed", title=None),
    )
    cons_fig.update_xaxes(range=[0, 105], ticksuffix="%")
    chart(cons_fig)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="app-header"><h1>Diabetes Analytics Dashboard</h1>'
        "<p>BRFSS 2015 Health Indicators — EDA & Machine Learning Pipeline</p></div>",
        unsafe_allow_html=True,
    )

    view = st.sidebar.radio(
        "View",
        ["Overview", "Patient Analysis", "Model Performance", "Prediction Demo"],
        key="nav",
    )
    st.sidebar.caption(
        "Same data, models and views as the Dash app in app.py. Numbers come from "
        "data/diabetes_dashboard_df.csv and models/model_evaluation.json."
    )

    df = load_data()
    eval_data = load_evaluation()

    if view == "Overview":
        render_overview(df)
    elif view == "Patient Analysis":
        render_patient_analysis(df)
    elif view == "Model Performance":
        render_model_performance(eval_data)
    else:
        render_prediction(eval_data)


main()
