"""Overview page matching the reference structure for diabetes_dashboard_df."""

import dash
import plotly.express as px
from dash import Input, Output, dcc, html

from utils.data_utils import (
    AGE_LABELS,
    AGE_GROUP_ORDER,
    ALL_VALUE,
    BMI_CATEGORY_ORDER,
    PALETTE,
    build_dropdown_options,
    empty_figure,
    filter_dataframe,
    get_dataframe,
    style_figure,
)

dash.register_page(__name__, path="/", name="Overview")

df = get_dataframe()

layout = html.Div(
    [
        html.Div(
            [
                html.H1("Overview"),
                html.P(
                    "Diabetes Data Analysis Summary — BRFSS 2015 Cleaned Dataset (229,474 patients)"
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
                            id="ov_age_filter",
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
                            id="ov_gender_filter",
                            options=build_dropdown_options(["Female", "Male"], "All Genders"),
                            value=ALL_VALUE,
                            clearable=False,
                        ),
                    ],
                    className="filter_item",
                ),
                html.Div(
                    [
                        html.Label("Diabetes Status"),
                        dcc.Dropdown(
                            id="ov_diabetes_filter",
                            options=[
                                {"label": "All", "value": ALL_VALUE},
                                {"label": "Diabetic", "value": "1"},
                                {"label": "Non-Diabetic", "value": "0"},
                            ],
                            value=ALL_VALUE,
                            clearable=False,
                        ),
                    ],
                    className="filter_item",
                ),
                html.Div(
                    [
                        html.Label("Clinical Filters"),
                        html.Div(
                            [
                                dcc.Checklist(
                                    id="ov_highbp_filter",
                                    options=[{"label": "High Blood Pressure", "value": 1}],
                                    value=[],
                                ),
                                dcc.Checklist(
                                    id="ov_highchol_filter",
                                    options=[{"label": "High Cholesterol", "value": 1}],
                                    value=[],
                                ),
                                dcc.Checklist(
                                    id="ov_heart_filter",
                                    options=[{"label": "Heart Disease / Attack", "value": 1}],
                                    value=[],
                                ),
                            ],
                            className="health_filters",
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
                        html.H4("Diabetes Patients"),
                        html.H3(id="ov_diabetes_patients", children="--"),
                    ],
                    className="card accent-coral",
                ),
                html.Div(
                    [
                        html.H4("Total Patients"),
                        html.H3(id="ov_total_patients", children="--"),
                    ],
                    className="card",
                ),
                html.Div(
                    [
                        html.H4("Average BMI"),
                        html.H3(id="ov_avg_bmi", children="--"),
                    ],
                    className="card accent-blue",
                ),
                html.Div(
                    [
                        html.H4("Diabetes Prevalence"),
                        html.H3(id="ov_diabetes_prevalence", children="--"),
                    ],
                    className="card accent-teal",
                ),
            ],
            className="card_container",
        ),
        html.Div(
            [
                html.Div(
                    [dcc.Graph(id="ov_diabetes_distribution", config={"displayModeBar": False})],
                    className="chart_card",
                ),
                html.Div(
                    [dcc.Graph(id="ov_age_distribution", config={"displayModeBar": False})],
                    className="chart_card",
                ),
                html.Div(
                    [dcc.Graph(id="ov_gender_distribution", config={"displayModeBar": False})],
                    className="chart_card",
                ),
                html.Div(
                    [dcc.Graph(id="ov_bmi_distribution", config={"displayModeBar": False})],
                    className="chart_card",
                ),
            ],
            className="charts_container",
        ),
    ]
)


@dash.callback(
    Output("ov_total_patients", "children"),
    Output("ov_diabetes_patients", "children"),
    Output("ov_avg_bmi", "children"),
    Output("ov_diabetes_prevalence", "children"),
    Output("ov_diabetes_distribution", "figure"),
    Output("ov_age_distribution", "figure"),
    Output("ov_gender_distribution", "figure"),
    Output("ov_bmi_distribution", "figure"),
    Input("ov_age_filter", "value"),
    Input("ov_gender_filter", "value"),
    Input("ov_diabetes_filter", "value"),
    Input("ov_highbp_filter", "value"),
    Input("ov_highchol_filter", "value"),
    Input("ov_heart_filter", "value"),
)
def update_overview(age_group, gender, diabetes_status, highbp, highchol, heart):
    """Filter data and refresh Overview KPIs and distribution charts."""
    filtered_df = filter_dataframe(
        df,
        {
            "Age_Group": age_group,
            "Gender_Label": gender,
        },
    )
    if diabetes_status != ALL_VALUE:
        filtered_df = filtered_df[filtered_df["Diabetes_binary"] == int(diabetes_status)]
    if 1 in (highbp or []):
        filtered_df = filtered_df[filtered_df["HighBP"] == 1]
    if 1 in (highchol or []):
        filtered_df = filtered_df[filtered_df["HighChol"] == 1]
    if 1 in (heart or []):
        filtered_df = filtered_df[filtered_df["HeartDiseaseorAttack"] == 1]

    total_patients = len(filtered_df)
    diabetes_patients = int(filtered_df["Diabetes_binary"].sum()) if total_patients else 0
    avg_bmi = filtered_df["BMI"].mean() if total_patients else float("nan")
    prevalence = (diabetes_patients / total_patients * 100.0) if total_patients else 0.0

    if total_patients == 0:
        empty = empty_figure()
        return "0", "0", "--", "0.00%", empty, empty, empty, empty

    # 1. Diabetes Distribution Donut
    diabetes_counts = (
        filtered_df["Diabetes_Label"]
        .value_counts()
        .reindex(["Non-Diabetic", "Diabetic"], fill_value=0)
        .rename_axis("Status")
        .reset_index(name="Patients")
    )
    fig_diabetes = px.pie(
        diabetes_counts,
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
    fig_diabetes.update_traces(
        textinfo="percent+label",
        marker=dict(line=dict(color="#FFFFFF", width=2)),
        hovertemplate="%{label}<br>Patients: %{value:,}<br>Share: %{percent}<extra></extra>",
    )
    style_figure(fig_diabetes)

    # 2. Age Bracket Distribution
    age_order = list(AGE_LABELS.values())
    age_counts = (
        filtered_df["Age_Label"]
        .value_counts()
        .reindex(age_order, fill_value=0)
        .rename_axis("Age Bracket")
        .reset_index(name="Patients")
    )
    fig_age = px.bar(
        age_counts,
        x="Patients",
        y="Age Bracket",
        orientation="h",
        text="Patients",
        title="Patient Distribution by Age Bracket",
        color_discrete_sequence=[PALETTE["slate_blue"]],
    )
    fig_age.update_traces(
        texttemplate="%{x:,}",
        textposition="outside",
        cliponaxis=False,
        hovertemplate="Age %{y}<br>Patients: %{x:,}<extra></extra>",
    )
    style_figure(fig_age)
    fig_age.update_layout(
        yaxis=dict(title=None, categoryorder="array", categoryarray=age_order),
        xaxis_title="Number of Patients",
        margin=dict(l=75, r=55, t=65, b=45),
    )

    # 3. Gender Distribution
    gender_counts = (
        filtered_df["Gender_Label"]
        .value_counts()
        .reindex(["Female", "Male"], fill_value=0)
        .rename_axis("Gender")
        .reset_index(name="Patients")
    )
    fig_gender = px.bar(
        gender_counts,
        x="Gender",
        y="Patients",
        text="Patients",
        color="Gender",
        title="Gender Distribution",
        color_discrete_map={"Female": "#4C72B0", "Male": "#2A9D8F"},
    )
    fig_gender.update_traces(
        texttemplate="%{y:,}",
        textposition="outside",
        cliponaxis=False,
        showlegend=False,
        hovertemplate="%{x}<br>Patients: %{y:,}<extra></extra>",
    )
    style_figure(fig_gender)
    fig_gender.update_yaxes(title="Number of Patients")
    fig_gender.update_xaxes(title=None)

    # 4. BMI Category Distribution
    bmi_counts = (
        filtered_df["BMI_Category"]
        .value_counts()
        .reindex(BMI_CATEGORY_ORDER, fill_value=0)
        .rename_axis("BMI Category")
        .reset_index(name="Patients")
    )
    fig_bmi = px.bar(
        bmi_counts,
        x="BMI Category",
        y="Patients",
        text="Patients",
        title="BMI Category Distribution",
        color_discrete_sequence=["#2563EB"],
    )
    fig_bmi.update_traces(
        texttemplate="%{y:,}",
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{x}<br>Patients: %{y:,}<extra></extra>",
    )
    style_figure(fig_bmi)
    fig_bmi.update_yaxes(title="Number of Patients")
    fig_bmi.update_xaxes(title=None, tickangle=-25)

    return (
        f"{total_patients:,}",
        f"{diabetes_patients:,}",
        f"{avg_bmi:.2f}",
        f"{prevalence:.2f}%",
        fig_diabetes,
        fig_age,
        fig_gender,
        fig_bmi,
    )
