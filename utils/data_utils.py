"""Shared data loading, label mappings, filtering, and Plotly styling helpers."""

from pathlib import Path
import pandas as pd
import plotly.graph_objects as go

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "diabetes_dashboard_df.csv"
MODELS_DIR = BASE_DIR / "models"

ALL_VALUE = "__all__"

AGE_LABELS = {
    1: "18-24",
    2: "25-29",
    3: "30-34",
    4: "35-39",
    5: "40-44",
    6: "45-49",
    7: "50-54",
    8: "55-59",
    9: "60-64",
    10: "65-69",
    11: "70-74",
    12: "75-79",
    13: "80+",
}

AGE_GROUP_MAP = {
    1: "Young Adults (18-34)",
    2: "Young Adults (18-34)",
    3: "Young Adults (18-34)",
    4: "Middle-Aged (35-54)",
    5: "Middle-Aged (35-54)",
    6: "Middle-Aged (35-54)",
    7: "Middle-Aged (35-54)",
    8: "Older Adults (55-64)",
    9: "Older Adults (55-64)",
    10: "Seniors (65+)",
    11: "Seniors (65+)",
    12: "Seniors (65+)",
    13: "Seniors (65+)",
}

AGE_GROUP_ORDER = [
    "Young Adults (18-34)",
    "Middle-Aged (35-54)",
    "Older Adults (55-64)",
    "Seniors (65+)",
]

GENDER_LABELS = {0: "Female", 1: "Male"}

GENHLTH_LABELS = {
    1: "Excellent",
    2: "Very Good",
    3: "Good",
    4: "Fair",
    5: "Poor",
}

EDUCATION_LABELS = {
    1: "Never / Kinder.",
    2: "Grades 1-8",
    3: "Grades 9-11",
    4: "High School",
    5: "Some College",
    6: "College Grad",
}

INCOME_LABELS = {
    1: "<$10k",
    2: "$10k-$15k",
    3: "$15k-$20k",
    4: "$20k-$25k",
    5: "$25k-$35k",
    6: "$35k-$50k",
    7: "$50k-$75k",
    8: "$75k+",
}

BMI_CATEGORY_ORDER = [
    "Underweight",
    "Normal",
    "Overweight",
    "Obesity I",
    "Obesity II",
    "Obesity III",
    "BMI 50-59",
    "BMI 60+",
]

HEALTH_STATUS_ORDER = [
    "No Issues",
    "Mental Only",
    "Physical Only",
    "Both",
]

PALETTE = {
    "navy": "#172554",
    "slate_blue": "#243B64",
    "non_diabetic": "#2A9D8F",
    "diabetic": "#E76F51",
    "accent": "#2563EB",
    "amber": "#F59E0B",
    "muted": "#64748B",
}

_DF_CACHE: pd.DataFrame | None = None


def get_dataframe() -> pd.DataFrame:
    """Load diabetes_dashboard_df.csv once and enrich with display labels."""
    global _DF_CACHE
    if _DF_CACHE is not None:
        return _DF_CACHE

    df = pd.read_csv(DATA_PATH)
    df["Age_Label"] = df["Age"].map(AGE_LABELS)
    df["Age_Group"] = df["Age"].map(AGE_GROUP_MAP)
    df["Gender_Label"] = df["Sex"].map(GENDER_LABELS)
    df["GenHlth_Label"] = df["GenHlth"].map(GENHLTH_LABELS)
    df["Education_Label"] = df["Education"].map(EDUCATION_LABELS)
    df["Income_Label"] = df["Income"].map(INCOME_LABELS)
    df["Diabetes_Label"] = df["Diabetes_binary"].map({0: "Non-Diabetic", 1: "Diabetic"})

    _DF_CACHE = df
    return _DF_CACHE


def build_dropdown_options(values: list, all_label: str = "All") -> list[dict]:
    """Create Dash dropdown option list with an All option first."""
    return [{"label": all_label, "value": ALL_VALUE}] + [
        {"label": str(v), "value": v} for v in values
    ]


def filter_dataframe(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """Apply active non-ALL filters to DataFrame."""
    filtered = df
    for col, val in filters.items():
        if val is not None and val != ALL_VALUE and val != "":
            filtered = filtered[filtered[col] == val]
    return filtered


def prevalence_table(data: pd.DataFrame, group_col: str, order: list | None = None) -> pd.DataFrame:
    """Aggregate patient count, diabetic count, and diabetic rate (%) per group."""
    grouped = (
        data.dropna(subset=[group_col, "Diabetes_binary"])
        .groupby(group_col, observed=True)
        .agg(
            Patients=("Diabetes_binary", "count"),
            Diabetic=("Diabetes_binary", "sum"),
        )
        .reset_index()
    )
    grouped = grouped[grouped["Patients"] > 0].copy()
    if grouped.empty:
        return grouped

    grouped["Non-Diabetic"] = grouped["Patients"] - grouped["Diabetic"]
    grouped["Diabetic (%)"] = grouped["Diabetic"] / grouped["Patients"] * 100.0
    grouped["Non-Diabetic (%)"] = grouped["Non-Diabetic"] / grouped["Patients"] * 100.0

    if order is not None:
        order_map = {label: i for i, label in enumerate(order)}
        grouped["_order"] = grouped[group_col].astype(str).map(order_map)
        grouped = grouped.sort_values(["_order", group_col], na_position="last").drop(
            columns=["_order"]
        )
    return grouped


def empty_figure(message: str = "No Data Available for Selected Filters", height: int = 360) -> go.Figure:
    """Return a clean empty Plotly figure matching the dashboard theme."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=15, color="#64748b"),
    )
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        margin=dict(l=30, r=30, t=55, b=30),
    )
    return fig


def style_figure(fig: go.Figure, height: int = 370) -> go.Figure:
    """Apply consistent layout, gridlines, typography, and hover styling."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Segoe UI, Arial, sans-serif", size=12, color="#475569"),
        title=dict(font=dict(size=17, color="#172554"), x=0.02, xanchor="left"),
        margin=dict(l=45, r=30, t=65, b=45),
        hoverlabel=dict(bgcolor="#FFFFFF", font_size=12, font_family="Segoe UI, Arial"),
        legend_title_text="",
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="#EDF1F6",
        zeroline=False,
        linecolor="#E2E8F0",
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#EDF1F6",
        zeroline=False,
        linecolor="#E2E8F0",
    )
    return fig


def compute_bmi_category(bmi: float) -> str:
    """Map numeric BMI to the exact BMI_Category bins from diabetes_brfss2015_benchmark.ipynb."""
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25:
        return "Normal"
    if bmi < 30:
        return "Overweight"
    if bmi < 35:
        return "Obesity I"
    if bmi < 40:
        return "Obesity II"
    if bmi < 50:
        return "Obesity III"
    if bmi < 60:
        return "BMI 50-59"
    return "BMI 60+"


def compute_health_status(ment_hlth: int, phys_hlth: int) -> str:
    """Compute Health_Status matching diabetes_brfss2015_benchmark.ipynb."""
    if ment_hlth == 0 and phys_hlth == 0:
        return "No Issues"
    if ment_hlth > 0 and phys_hlth == 0:
        return "Mental Only"
    if ment_hlth == 0 and phys_hlth > 0:
        return "Physical Only"
    return "Both"
