"""Patient Analysis page matching the reference structure for diabetes_dashboard_df."""

import dash
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, dcc, html

from utils.data_utils import (
    AGE_GROUP_ORDER,
    AGE_LABELS,
    ALL_VALUE,
    BMI_CATEGORY_ORDER,
    EDUCATION_LABELS,
    GENHLTH_LABELS,
    HEALTH_STATUS_ORDER,
    INCOME_LABELS,
    PALETTE,
    build_dropdown_options,
    empty_figure,
    filter_dataframe,
    get_dataframe,
    prevalence_table,
    style_figure,
)

dash.register_page(__name__, path="/patient-analysis", name="Patient Analysis")

df = get_dataframe()

BINARY_OPTIONS = [
    {"label": "All", "value": ALL_VALUE},
    {"label": "Yes", "value": 1},
    {"label": "No", "value": 0},
]

FILTER_INPUTS = [
    Input("pa_age_filter", "value"),
    Input("pa_gender_filter", "value"),
    Input("pa_bmi_filter", "value"),
    Input("pa_genhlth_filter", "value"),
    Input("pa_health_status_filter", "value"),
    Input("pa_highbp_filter", "value"),
    Input("pa_highchol_filter", "value"),
    Input("pa_physact_filter", "value"),
]

layout = html.Div(
    [
        html.Div(
            [
                html.H1("Patient Analysis"),
                html.P(
                    "Detailed analysis of demographics, cardiometabolic risks, lifestyle, and feature correlations"
                ),
            ],
            className="page_header",
        ),
        html.Div(
            [
                html.Div(
                    [
                        html.Label("Age Group"),
                        dcc.Dropdown(
                            id="pa_age_filter",
                            options=build_dropdown_options(AGE_GROUP_ORDER, "All Ages"),
                            value=ALL_VALUE,
                            clearable=False,
                        ),
                    ],
                    className="filter_item",
                ),
                html.Div(
                    [
                        html.Label("Gender"),
                        dcc.Dropdown(
                            id="pa_gender_filter",
                            options=build_dropdown_options(["Female", "Male"], "All Genders"),
                            value=ALL_VALUE,
                            clearable=False,
                        ),
                    ],
                    className="filter_item",
                ),
                html.Div(
                    [
                        html.Label("BMI Category"),
                        dcc.Dropdown(
                            id="pa_bmi_filter",
                            options=build_dropdown_options(BMI_CATEGORY_ORDER, "All Categories"),
                            value=ALL_VALUE,
                            clearable=False,
                        ),
                    ],
                    className="filter_item",
                ),
                html.Div(
                    [
                        html.Label("General Health"),
                        dcc.Dropdown(
                            id="pa_genhlth_filter",
                            options=build_dropdown_options(
                                list(GENHLTH_LABELS.values()), "All Levels"
                            ),
                            value=ALL_VALUE,
                            clearable=False,
                        ),
                    ],
                    className="filter_item",
                ),
                html.Div(
                    [
                        html.Label("Health Status"),
                        dcc.Dropdown(
                            id="pa_health_status_filter",
                            options=build_dropdown_options(HEALTH_STATUS_ORDER, "All Statuses"),
                            value=ALL_VALUE,
                            clearable=False,
                        ),
                    ],
                    className="filter_item",
                ),
                html.Div(
                    [
                        html.Label("High Blood Pressure"),
                        dcc.Dropdown(
                            id="pa_highbp_filter",
                            options=BINARY_OPTIONS,
                            value=ALL_VALUE,
                            clearable=False,
                        ),
                    ],
                    className="filter_item",
                ),
                html.Div(
                    [
                        html.Label("High Cholesterol"),
                        dcc.Dropdown(
                            id="pa_highchol_filter",
                            options=BINARY_OPTIONS,
                            value=ALL_VALUE,
                            clearable=False,
                        ),
                    ],
                    className="filter_item",
                ),
                html.Div(
                    [
                        html.Label("Physical Activity"),
                        dcc.Dropdown(
                            id="pa_physact_filter",
                            options=BINARY_OPTIONS,
                            value=ALL_VALUE,
                            clearable=False,
                        ),
                    ],
                    className="filter_item",
                ),
            ],
            className="filter_panal",
        ),
        html.Div(
            [
                html.Div(
                    [
                        html.P("Diabetes Patients"),
                        html.H3(id="pa_diabetes_count", children="--"),
                    ],
                    className="card accent-coral",
                ),
                html.Div(
                    [
                        html.P("Diabetes Prevalence"),
                        html.H3(id="pa_prevalence", children="--"),
                    ],
                    className="card accent-teal",
                ),
                html.Div(
                    [
                        html.P("Average BMI"),
                        html.H3(id="pa_avg_bmi", children="--"),
                    ],
                    className="card accent-blue",
                ),
                html.Div(
                    [
                        html.P("Avg Unhealthy Days"),
                        html.H3(id="pa_avg_unhealthy", children="--"),
                    ],
                    className="card",
                ),
                html.Div(
                    [
                        html.P("High BP Rate"),
                        html.H3(id="pa_highbp_rate", children="--"),
                    ],
                    className="card accent-coral",
                ),
                html.Div(
                    [
                        html.P("High Cholesterol Rate"),
                        html.H3(id="pa_highchol_rate", children="--"),
                    ],
                    className="card accent-blue",
                ),
            ],
            className="card_container",
        ),
        # 1. PATIENT PROFILE
        html.Div(
            [
                html.Div(
                    [
                        html.H2("Patient Profile"),
                        html.Span("Diabetes prevalence across age brackets and sex"),
                    ],
                    className="section_header",
                ),
                html.Div(
                    [
                        html.Div(
                            [dcc.Graph(id="pa_diabetes_by_age", config={"displayModeBar": False})],
                            className="chart_card",
                        ),
                        html.Div(
                            [dcc.Graph(id="pa_diabetes_by_gender", config={"displayModeBar": False})],
                            className="chart_card",
                        ),
                    ],
                    className="charts_container",
                ),
            ],
            className="analysis_section",
        ),
        # 2. RISK FACTORS
        html.Div(
            [
                html.Div(
                    [
                        html.H2("Risk Factors"),
                        html.Span("Cardiometabolic comorbidities and BMI risk progression"),
                    ],
                    className="section_header",
                ),
                html.Div(
                    [
                        html.Div(
                            [
                                dcc.Graph(
                                    id="pa_diabetes_by_conditions",
                                    config={"displayModeBar": False},
                                )
                            ],
                            className="chart_card",
                        ),
                        html.Div(
                            [dcc.Graph(id="pa_diabetes_by_bmi", config={"displayModeBar": False})],
                            className="chart_card",
                        ),
                    ],
                    className="charts_container",
                ),
            ],
            className="analysis_section",
        ),
        # 3. CLINICAL & LIFESTYLE
        html.Div(
            [
                html.Div(
                    [
                        html.H2("Clinical & Lifestyle"),
                        html.Span("Self-reported general health, mobility, and daily habits"),
                    ],
                    className="section_header",
                ),
                html.Div(
                    [
                        html.Div(
                            [
                                dcc.Graph(
                                    id="pa_diabetes_by_genhlth",
                                    config={"displayModeBar": False},
                                )
                            ],
                            className="chart_card",
                        ),
                        html.Div(
                            [
                                dcc.Graph(
                                    id="pa_diabetes_by_lifestyle",
                                    config={"displayModeBar": False},
                                )
                            ],
                            className="chart_card",
                        ),
                    ],
                    className="charts_container",
                ),
            ],
            className="analysis_section",
        ),
        # 4. HEALTH BURDEN & SOCIOECONOMIC
        html.Div(
            [
                html.Div(
                    [
                        html.H2("Health Burden & Socioeconomic Factors"),
                        html.Span("Engineered health status, unhealthy days, and income trends"),
                    ],
                    className="section_header",
                ),
                html.Div(
                    [
                        html.Div(
                            [
                                dcc.Graph(
                                    id="pa_diabetes_by_health_status",
                                    config={"displayModeBar": False},
                                )
                            ],
                            className="chart_card",
                        ),
                        html.Div(
                            [
                                dcc.Graph(
                                    id="pa_diabetes_by_income",
                                    config={"displayModeBar": False},
                                )
                            ],
                            className="chart_card",
                        ),
                    ],
                    className="charts_container",
                ),
            ],
            className="analysis_section",
        ),
        # 5. CORRELATION (LAST)
        html.Div(
            [
                html.Div(
                    [
                        html.H2("Correlation"),
                        html.Span("Spearman rank correlation across key clinical & behavioral features"),
                    ],
                    className="section_header",
                ),
                html.Div(
                    [
                        dcc.Graph(
                            id="pa_correlation_heatmap",
                            config={"displayModeBar": False},
                        )
                    ],
                    className="chart_card wide_chart",
                ),
            ],
            className="analysis_section",
        ),
    ],
    className="patient-analysis-page",
)


def _get_filtered(
    age_group, gender, bmi_cat, genhlth, health_status, highbp, highchol, physact
) -> pd.DataFrame:
    return filter_dataframe(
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


def _make_age_chart(data: pd.DataFrame) -> go.Figure:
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
    fig.update_yaxes(title="Diabetic Patients (%)", ticksuffix="%", range=[0, max(35, summary["Diabetic (%)"].max() * 1.18)])
    fig.update_xaxes(title=None)
    return fig


def _make_gender_chart(data: pd.DataFrame) -> go.Figure:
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


def _make_conditions_chart(data: pd.DataFrame) -> go.Figure:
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
    fig.update_xaxes(title="Diabetic Patients (%)", ticksuffix="%", range=[0, max(40, summary["Diabetic (%)"].max() * 1.18)])
    fig.update_yaxes(title=None)
    return fig


def _make_bmi_chart(data: pd.DataFrame) -> go.Figure:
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


def _make_genhlth_chart(data: pd.DataFrame) -> go.Figure:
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
    fig.update_yaxes(title="Diabetic Patients (%)", ticksuffix="%", range=[0, max(45, summary["Diabetic (%)"].max() * 1.18)])
    fig.update_xaxes(title=None)
    return fig


def _make_lifestyle_chart(data: pd.DataFrame) -> go.Figure:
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
        hovertemplate="%{y} (%{fullData.name})<br>Prevalence: %{x:.1f}%<br>Patients: %{customdata[0]:,}<extra></extra>"
    )
    style_figure(fig, height=390)
    fig.update_layout(margin=dict(l=155, r=30, t=65, b=45))
    fig.update_xaxes(title="Diabetic Patients (%)", ticksuffix="%")
    fig.update_yaxes(title=None)
    return fig


def _make_health_status_chart(data: pd.DataFrame) -> go.Figure:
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
    fig.update_yaxes(title="Diabetic Patients (%)", ticksuffix="%", range=[0, max(28, summary["Diabetic (%)"].max() * 1.2)])
    fig.update_xaxes(title=None)
    return fig


def _make_income_chart(data: pd.DataFrame) -> go.Figure:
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


def _make_correlation_heatmap(data: pd.DataFrame) -> go.Figure:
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


@dash.callback(
    Output("pa_diabetes_count", "children"),
    Output("pa_prevalence", "children"),
    Output("pa_avg_bmi", "children"),
    Output("pa_avg_unhealthy", "children"),
    Output("pa_highbp_rate", "children"),
    Output("pa_highchol_rate", "children"),
    FILTER_INPUTS,
)
def update_patient_kpis(
    age_group, gender, bmi_cat, genhlth, health_status, highbp, highchol, physact
):
    """Update the 6 Patient Analysis KPI cards."""
    filtered_df = _get_filtered(
        age_group, gender, bmi_cat, genhlth, health_status, highbp, highchol, physact
    )
    if filtered_df.empty:
        return "--", "--", "--", "--", "--", "--"

    diabetes_count = int(filtered_df["Diabetes_binary"].eq(1).sum())
    prevalence = filtered_df["Diabetes_binary"].mean() * 100.0
    avg_bmi = filtered_df["BMI"].mean()
    avg_unhealthy = filtered_df["TotalUnhealthyDays"].mean()
    highbp_rate = filtered_df["HighBP"].mean() * 100.0
    highchol_rate = filtered_df["HighChol"].mean() * 100.0

    return (
        f"{diabetes_count:,}",
        f"{prevalence:.2f}%",
        f"{avg_bmi:.2f}",
        f"{avg_unhealthy:.2f}",
        f"{highbp_rate:.2f}%",
        f"{highchol_rate:.2f}%",
    )


@dash.callback(
    Output("pa_diabetes_by_age", "figure"),
    Output("pa_diabetes_by_gender", "figure"),
    Output("pa_diabetes_by_conditions", "figure"),
    Output("pa_diabetes_by_bmi", "figure"),
    Output("pa_diabetes_by_genhlth", "figure"),
    Output("pa_diabetes_by_lifestyle", "figure"),
    Output("pa_diabetes_by_health_status", "figure"),
    Output("pa_diabetes_by_income", "figure"),
    Output("pa_correlation_heatmap", "figure"),
    FILTER_INPUTS,
)
def update_patient_charts(
    age_group, gender, bmi_cat, genhlth, health_status, highbp, highchol, physact
):
    """Update all Patient Analysis section charts."""
    filtered_df = _get_filtered(
        age_group, gender, bmi_cat, genhlth, health_status, highbp, highchol, physact
    )
    if filtered_df.empty:
        no_data = empty_figure()
        return (no_data,) * 8 + (empty_figure("No Data Available", height=520),)

    return (
        _make_age_chart(filtered_df),
        _make_gender_chart(filtered_df),
        _make_conditions_chart(filtered_df),
        _make_bmi_chart(filtered_df),
        _make_genhlth_chart(filtered_df),
        _make_lifestyle_chart(filtered_df),
        _make_health_status_chart(filtered_df),
        _make_income_chart(filtered_df),
        _make_correlation_heatmap(filtered_df),
    )
