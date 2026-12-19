"""Diabetes Prediction page using the trained ML pipelines from diabetes_brfss2015_benchmark.ipynb."""

import json
from functools import lru_cache

import dash
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, State, ctx, dcc, html

from utils.data_utils import (
    AGE_LABELS,
    EDUCATION_LABELS,
    GENHLTH_LABELS,
    INCOME_LABELS,
    MODELS_DIR,
    PALETTE,
    compute_bmi_category,
    compute_health_status,
    style_figure,
)

dash.register_page(__name__, path="/prediction", name="Diabetes Prediction")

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

YES_NO_OPTIONS = [
    {"label": "No (0)", "value": 0},
    {"label": "Yes (1)", "value": 1},
]

HIGH_RISK_PRESET = {
    "age": 10,
    "sex": 1,
    "bmi": 36,
    "genhlth": 4,
    "physhlth": 15,
    "menthlth": 5,
    "highbp": 1,
    "highchol": 1,
    "cholcheck": 1,
    "heart": 1,
    "stroke": 0,
    "diffwalk": 1,
    "smoker": 1,
    "physact": 0,
    "fruits": 0,
    "veggies": 0,
    "alcohol": 0,
    "healthcare": 1,
    "nodoc": 0,
    "education": 4,
    "income": 3,
}

LOW_RISK_PRESET = {
    "age": 3,
    "sex": 0,
    "bmi": 22,
    "genhlth": 1,
    "physhlth": 0,
    "menthlth": 0,
    "highbp": 0,
    "highchol": 0,
    "cholcheck": 1,
    "heart": 0,
    "stroke": 0,
    "diffwalk": 0,
    "smoker": 0,
    "physact": 1,
    "fruits": 1,
    "veggies": 1,
    "alcohol": 0,
    "healthcare": 1,
    "nodoc": 0,
    "education": 6,
    "income": 8,
}

DEFAULT_PRESET = {
    "age": 8,
    "sex": 0,
    "bmi": 28,
    "genhlth": 3,
    "physhlth": 2,
    "menthlth": 0,
    "highbp": 1,
    "highchol": 0,
    "cholcheck": 1,
    "heart": 0,
    "stroke": 0,
    "diffwalk": 0,
    "smoker": 0,
    "physact": 1,
    "fruits": 1,
    "veggies": 1,
    "alcohol": 0,
    "healthcare": 1,
    "nodoc": 0,
    "education": 5,
    "income": 6,
}


def _load_eval_meta() -> dict:
    if not EVAL_PATH.exists():
        return {}
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        return json.load(f).get("models", {})


@lru_cache(maxsize=8)
def _load_pipeline(filename: str):
    return joblib.load(MODELS_DIR / filename)


models_meta = _load_eval_meta()
model_dropdown_options = [
    {"label": models_meta[k]["name"], "value": k}
    for k in MODEL_ORDER
    if k in models_meta
]
default_model_key = model_dropdown_options[0]["value"] if model_dropdown_options else None

layout = html.Div(
    [
        html.Div(
            [
                html.H1("Diabetes Prediction"),
                html.P(
                    "Educational demo of the trained pipelines in diabetes_brfss2015_benchmark.ipynb"
                ),
            ],
            className="page_header",
        ),
        html.Div(
            "This page scores self-reported survey answers from the 2015 BRFSS. It is not a "
            "medical device, not medical advice and not a diagnosis; please do not use it to "
            "judge your own or anyone else's health.",
            className="demo-note",
        ),
        html.Div(
            [
                # LEFT: PATIENT INTAKE FORM
                html.Div(
                    [
                        html.Div("1. Model & Screening Mode", className="form-section-title"),
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.Label("Prediction Model"),
                                        dcc.Dropdown(
                                            id="pred_model_key",
                                            options=model_dropdown_options,
                                            value=default_model_key,
                                            clearable=False,
                                        ),
                                    ],
                                    className="input-group",
                                ),
                                html.Div(
                                    [
                                        html.Label("Decision Threshold Mode"),
                                        dcc.Dropdown(
                                            id="pred_threshold_mode",
                                            options=[
                                                {
                                                    "label": "Balanced F1 Threshold (Precision/Recall Balance)",
                                                    "value": "f1",
                                                },
                                                {
                                                    "label": "Clinical F2 Threshold (High Sensitivity Screening)",
                                                    "value": "f2",
                                                },
                                            ],
                                            value="f1",
                                            clearable=False,
                                        ),
                                    ],
                                    className="input-group",
                                ),
                            ],
                            className="form-grid-2",
                        ),
                        html.Div("2. Demographics & Body Measurements", className="form-section-title"),
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.Label("Age Bracket"),
                                        dcc.Dropdown(
                                            id="pred_age",
                                            options=[
                                                {"label": lbl, "value": code}
                                                for code, lbl in AGE_LABELS.items()
                                            ],
                                            value=DEFAULT_PRESET["age"],
                                            clearable=False,
                                        ),
                                    ],
                                    className="input-group",
                                ),
                                html.Div(
                                    [
                                        html.Label("Sex"),
                                        dcc.Dropdown(
                                            id="pred_sex",
                                            options=[
                                                {"label": "Female (0)", "value": 0},
                                                {"label": "Male (1)", "value": 1},
                                            ],
                                            value=DEFAULT_PRESET["sex"],
                                            clearable=False,
                                        ),
                                    ],
                                    className="input-group",
                                ),
                                html.Div(
                                    [
                                        html.Label("BMI (12 - 98)"),
                                        dcc.Input(
                                            id="pred_bmi",
                                            type="number",
                                            min=12,
                                            max=98,
                                            step=1,
                                            value=DEFAULT_PRESET["bmi"],
                                            className="dash-input",
                                        ),
                                    ],
                                    className="input-group",
                                ),
                                html.Div(
                                    [
                                        html.Label("Education Level"),
                                        dcc.Dropdown(
                                            id="pred_education",
                                            options=[
                                                {"label": lbl, "value": code}
                                                for code, lbl in EDUCATION_LABELS.items()
                                            ],
                                            value=DEFAULT_PRESET["education"],
                                            clearable=False,
                                        ),
                                    ],
                                    className="input-group",
                                ),
                                html.Div(
                                    [
                                        html.Label("Annual Household Income"),
                                        dcc.Dropdown(
                                            id="pred_income",
                                            options=[
                                                {"label": lbl, "value": code}
                                                for code, lbl in INCOME_LABELS.items()
                                            ],
                                            value=DEFAULT_PRESET["income"],
                                            clearable=False,
                                        ),
                                    ],
                                    className="input-group",
                                ),
                            ],
                            className="form-grid-3",
                        ),
                        html.Div("3. Clinical History & Health Status", className="form-section-title"),
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.Label("General Health (GenHlth)"),
                                        dcc.Dropdown(
                                            id="pred_genhlth",
                                            options=[
                                                {"label": f"{code} - {lbl}", "value": code}
                                                for code, lbl in GENHLTH_LABELS.items()
                                            ],
                                            value=DEFAULT_PRESET["genhlth"],
                                            clearable=False,
                                        ),
                                    ],
                                    className="input-group",
                                ),
                                html.Div(
                                    [
                                        html.Label("Poor Physical Health Days (0-30)"),
                                        dcc.Input(
                                            id="pred_physhlth",
                                            type="number",
                                            min=0,
                                            max=30,
                                            step=1,
                                            value=DEFAULT_PRESET["physhlth"],
                                            className="dash-input",
                                        ),
                                    ],
                                    className="input-group",
                                ),
                                html.Div(
                                    [
                                        html.Label("Poor Mental Health Days (0-30)"),
                                        dcc.Input(
                                            id="pred_menthlth",
                                            type="number",
                                            min=0,
                                            max=30,
                                            step=1,
                                            value=DEFAULT_PRESET["menthlth"],
                                            className="dash-input",
                                        ),
                                    ],
                                    className="input-group",
                                ),
                                html.Div(
                                    [
                                        html.Label("High Blood Pressure"),
                                        dcc.Dropdown(
                                            id="pred_highbp",
                                            options=YES_NO_OPTIONS,
                                            value=DEFAULT_PRESET["highbp"],
                                            clearable=False,
                                        ),
                                    ],
                                    className="input-group",
                                ),
                                html.Div(
                                    [
                                        html.Label("High Cholesterol"),
                                        dcc.Dropdown(
                                            id="pred_highchol",
                                            options=YES_NO_OPTIONS,
                                            value=DEFAULT_PRESET["highchol"],
                                            clearable=False,
                                        ),
                                    ],
                                    className="input-group",
                                ),
                                html.Div(
                                    [
                                        html.Label("Cholesterol Check (5 yrs)"),
                                        dcc.Dropdown(
                                            id="pred_cholcheck",
                                            options=YES_NO_OPTIONS,
                                            value=DEFAULT_PRESET["cholcheck"],
                                            clearable=False,
                                        ),
                                    ],
                                    className="input-group",
                                ),
                                html.Div(
                                    [
                                        html.Label("Heart Disease or Attack"),
                                        dcc.Dropdown(
                                            id="pred_heart",
                                            options=YES_NO_OPTIONS,
                                            value=DEFAULT_PRESET["heart"],
                                            clearable=False,
                                        ),
                                    ],
                                    className="input-group",
                                ),
                                html.Div(
                                    [
                                        html.Label("Stroke History"),
                                        dcc.Dropdown(
                                            id="pred_stroke",
                                            options=YES_NO_OPTIONS,
                                            value=DEFAULT_PRESET["stroke"],
                                            clearable=False,
                                        ),
                                    ],
                                    className="input-group",
                                ),
                                html.Div(
                                    [
                                        html.Label("Difficulty Walking"),
                                        dcc.Dropdown(
                                            id="pred_diffwalk",
                                            options=YES_NO_OPTIONS,
                                            value=DEFAULT_PRESET["diffwalk"],
                                            clearable=False,
                                        ),
                                    ],
                                    className="input-group",
                                ),
                            ],
                            className="form-grid-3",
                        ),
                        html.Div("4. Lifestyle & Healthcare Access", className="form-section-title"),
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.Label("Smoker (100+ cigarettes)"),
                                        dcc.Dropdown(
                                            id="pred_smoker",
                                            options=YES_NO_OPTIONS,
                                            value=DEFAULT_PRESET["smoker"],
                                            clearable=False,
                                        ),
                                    ],
                                    className="input-group",
                                ),
                                html.Div(
                                    [
                                        html.Label("Physical Activity (30d)"),
                                        dcc.Dropdown(
                                            id="pred_physact",
                                            options=YES_NO_OPTIONS,
                                            value=DEFAULT_PRESET["physact"],
                                            clearable=False,
                                        ),
                                    ],
                                    className="input-group",
                                ),
                                html.Div(
                                    [
                                        html.Label("Daily Fruits"),
                                        dcc.Dropdown(
                                            id="pred_fruits",
                                            options=YES_NO_OPTIONS,
                                            value=DEFAULT_PRESET["fruits"],
                                            clearable=False,
                                        ),
                                    ],
                                    className="input-group",
                                ),
                                html.Div(
                                    [
                                        html.Label("Daily Vegetables"),
                                        dcc.Dropdown(
                                            id="pred_veggies",
                                            options=YES_NO_OPTIONS,
                                            value=DEFAULT_PRESET["veggies"],
                                            clearable=False,
                                        ),
                                    ],
                                    className="input-group",
                                ),
                                html.Div(
                                    [
                                        html.Label("Heavy Alcohol Consumption"),
                                        dcc.Dropdown(
                                            id="pred_alcohol",
                                            options=YES_NO_OPTIONS,
                                            value=DEFAULT_PRESET["alcohol"],
                                            clearable=False,
                                        ),
                                    ],
                                    className="input-group",
                                ),
                                html.Div(
                                    [
                                        html.Label("Any Healthcare Coverage"),
                                        dcc.Dropdown(
                                            id="pred_healthcare",
                                            options=YES_NO_OPTIONS,
                                            value=DEFAULT_PRESET["healthcare"],
                                            clearable=False,
                                        ),
                                    ],
                                    className="input-group",
                                ),
                                html.Div(
                                    [
                                        html.Label("Skipped Doctor (Cost)"),
                                        dcc.Dropdown(
                                            id="pred_nodoc",
                                            options=YES_NO_OPTIONS,
                                            value=DEFAULT_PRESET["nodoc"],
                                            clearable=False,
                                        ),
                                    ],
                                    className="input-group",
                                ),
                            ],
                            className="form-grid-3",
                        ),
                        html.Div(
                            [
                                html.Button(
                                    "Predict Diabetes Risk",
                                    id="pred_submit_btn",
                                    n_clicks=0,
                                    className="btn-primary",
                                ),
                                html.Button(
                                    "Load High-Risk Sample",
                                    id="pred_high_risk_btn",
                                    n_clicks=0,
                                    className="btn-secondary",
                                ),
                                html.Button(
                                    "Load Low-Risk Sample",
                                    id="pred_low_risk_btn",
                                    n_clicks=0,
                                    className="btn-secondary",
                                ),
                            ],
                            className="predict-actions",
                        ),
                    ],
                    className="form-card",
                ),
                # RIGHT: PREDICTION OUTPUT PANEL
                html.Div(
                    [
                        html.Div(id="pred_result_banner"),
                        html.Div(id="pred_derived_chips", className="derived-chips"),
                        dcc.Graph(id="pred_gauge_chart", config={"displayModeBar": False}),
                        dcc.Graph(id="pred_consensus_chart", config={"displayModeBar": False}),
                    ],
                    className="result-card",
                ),
            ],
            className="prediction-grid",
        ),
    ]
)


@dash.callback(
    Output("pred_age", "value"),
    Output("pred_sex", "value"),
    Output("pred_bmi", "value"),
    Output("pred_genhlth", "value"),
    Output("pred_physhlth", "value"),
    Output("pred_menthlth", "value"),
    Output("pred_highbp", "value"),
    Output("pred_highchol", "value"),
    Output("pred_cholcheck", "value"),
    Output("pred_heart", "value"),
    Output("pred_stroke", "value"),
    Output("pred_diffwalk", "value"),
    Output("pred_smoker", "value"),
    Output("pred_physact", "value"),
    Output("pred_fruits", "value"),
    Output("pred_veggies", "value"),
    Output("pred_alcohol", "value"),
    Output("pred_healthcare", "value"),
    Output("pred_nodoc", "value"),
    Output("pred_education", "value"),
    Output("pred_income", "value"),
    Input("pred_high_risk_btn", "n_clicks"),
    Input("pred_low_risk_btn", "n_clicks"),
    prevent_initial_call=True,
)
def apply_sample_preset(_high_clicks, _low_clicks):
    """Populate form controls with either a high-risk or low-risk sample patient."""
    preset = (
        HIGH_RISK_PRESET if ctx.triggered_id == "pred_high_risk_btn" else LOW_RISK_PRESET
    )
    return (
        preset["age"],
        preset["sex"],
        preset["bmi"],
        preset["genhlth"],
        preset["physhlth"],
        preset["menthlth"],
        preset["highbp"],
        preset["highchol"],
        preset["cholcheck"],
        preset["heart"],
        preset["stroke"],
        preset["diffwalk"],
        preset["smoker"],
        preset["physact"],
        preset["fruits"],
        preset["veggies"],
        preset["alcohol"],
        preset["healthcare"],
        preset["nodoc"],
        preset["education"],
        preset["income"],
    )


@dash.callback(
    Output("pred_result_banner", "children"),
    Output("pred_derived_chips", "children"),
    Output("pred_gauge_chart", "figure"),
    Output("pred_consensus_chart", "figure"),
    Input("pred_submit_btn", "n_clicks"),
    Input("pred_model_key", "value"),
    Input("pred_threshold_mode", "value"),
    Input("pred_high_risk_btn", "n_clicks"),
    Input("pred_low_risk_btn", "n_clicks"),
    State("pred_age", "value"),
    State("pred_sex", "value"),
    State("pred_bmi", "value"),
    State("pred_genhlth", "value"),
    State("pred_physhlth", "value"),
    State("pred_menthlth", "value"),
    State("pred_highbp", "value"),
    State("pred_highchol", "value"),
    State("pred_cholcheck", "value"),
    State("pred_heart", "value"),
    State("pred_stroke", "value"),
    State("pred_diffwalk", "value"),
    State("pred_smoker", "value"),
    State("pred_physact", "value"),
    State("pred_fruits", "value"),
    State("pred_veggies", "value"),
    State("pred_alcohol", "value"),
    State("pred_healthcare", "value"),
    State("pred_nodoc", "value"),
    State("pred_education", "value"),
    State("pred_income", "value"),
)
def run_prediction(
    _submit,
    model_key,
    threshold_mode,
    _high_btn,
    _low_btn,
    age,
    sex,
    bmi,
    genhlth,
    physhlth,
    menthlth,
    highbp,
    highchol,
    cholcheck,
    heart,
    stroke,
    diffwalk,
    smoker,
    physact,
    fruits,
    veggies,
    alcohol,
    healthcare,
    nodoc,
    education,
    income,
):
    """Build feature row including engineered features and run live ML prediction."""
    latest_meta = _load_eval_meta()
    if not latest_meta or model_key not in latest_meta:
        empty = go.Figure()
        return (
            html.Div(
                [
                    html.H3("Models Not Loaded"),
                    html.P("Run train_models.py to generate trained pipelines."),
                ],
                className="risk-banner risk-moderate",
            ),
            [],
            empty,
            empty,
        )

    # If a preset button triggered this callback, use its preset values directly
    if ctx.triggered_id == "pred_high_risk_btn":
        p = HIGH_RISK_PRESET
        age, sex, bmi, genhlth = p["age"], p["sex"], p["bmi"], p["genhlth"]
        physhlth, menthlth = p["physhlth"], p["menthlth"]
        highbp, highchol, cholcheck = p["highbp"], p["highchol"], p["cholcheck"]
        heart, stroke, diffwalk = p["heart"], p["stroke"], p["diffwalk"]
        smoker, physact, fruits, veggies = p["smoker"], p["physact"], p["fruits"], p["veggies"]
        alcohol, healthcare, nodoc = p["alcohol"], p["healthcare"], p["nodoc"]
        education, income = p["education"], p["income"]
    elif ctx.triggered_id == "pred_low_risk_btn":
        p = LOW_RISK_PRESET
        age, sex, bmi, genhlth = p["age"], p["sex"], p["bmi"], p["genhlth"]
        physhlth, menthlth = p["physhlth"], p["menthlth"]
        highbp, highchol, cholcheck = p["highbp"], p["highchol"], p["cholcheck"]
        heart, stroke, diffwalk = p["heart"], p["stroke"], p["diffwalk"]
        smoker, physact, fruits, veggies = p["smoker"], p["physact"], p["fruits"], p["veggies"]
        alcohol, healthcare, nodoc = p["alcohol"], p["healthcare"], p["nodoc"]
        education, income = p["education"], p["income"]

    # Clamp numeric inputs safely
    bmi_val = float(min(98, max(12, bmi if bmi is not None else 28)))
    phys_val = int(min(30, max(0, physhlth if physhlth is not None else 0)))
    ment_val = int(min(30, max(0, menthlth if menthlth is not None else 0)))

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

    selected_info = latest_meta[model_key]
    selected_pipe = _load_pipeline(selected_info["file"])
    prob = float(selected_pipe.predict_proba(input_row)[0, 1])
    threshold = (
        float(selected_info["clinical_threshold"])
        if threshold_mode == "f2"
        else float(selected_info["threshold"])
    )
    is_positive = prob >= threshold

    if prob >= max(threshold, 0.35):
        banner_cls = "risk-banner risk-high"
        headline = f"High Diabetes Risk ({prob * 100:.1f}%)"
    elif is_positive:
        banner_cls = "risk-banner risk-moderate"
        headline = f"Elevated Risk — Positive Screening ({prob * 100:.1f}%)"
    else:
        banner_cls = "risk-banner risk-low"
        headline = f"Low Diabetes Risk ({prob * 100:.1f}%)"

    classification_label = "Diabetic (Positive)" if is_positive else "Non-Diabetic (Negative)"
    banner = html.Div(
        [
            html.H3(headline),
            html.P(
                f"Model: {selected_info['name']} | Decision: {classification_label} "
                f"(cutoff t = {threshold * 100:.0f}%)"
            ),
        ],
        className=banner_cls,
    )

    chips = [
        html.Span(f"BMI Category: {bmi_cat}", className="chip"),
        html.Span(f"Health Status: {health_status}", className="chip"),
        html.Span(f"Total Unhealthy Days: {total_unhealthy}", className="chip"),
        html.Span(f"Any Health Issue: {'Yes' if any_health_issue else 'No'}", className="chip"),
    ]

    # Gauge Chart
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
            title={"text": "Predicted Diabetes Probability", "font": {"size": 16, "color": "#172554"}},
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

    # Multi-Model Consensus Chart
    consensus_rows = []
    for k in MODEL_ORDER:
        if k not in latest_meta:
            continue
        info = latest_meta[k]
        p_model = float(_load_pipeline(info["file"]).predict_proba(input_row)[0, 1]) * 100.0
        t_model = (
            float(info["clinical_threshold"]) if threshold_mode == "f2" else float(info["threshold"])
        ) * 100.0
        consensus_rows.append(
            {
                "Model": info["short_name"],
                "Probability (%)": round(p_model, 1),
                "Outcome": "Positive" if p_model >= t_model else "Negative",
            }
        )

    cons_df = pd.DataFrame(consensus_rows)
    cons_fig = px.bar(
        cons_df,
        x="Probability (%)",
        y="Model",
        orientation="h",
        color="Outcome",
        text="Probability (%)",
        title="All-Model Risk Consensus for This Patient",
        color_discrete_map={
            "Positive": PALETTE["diabetic"],
            "Negative": PALETTE["non_diabetic"],
        },
    )
    cons_fig.update_traces(
        texttemplate="%{x:.1f}%",
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{y}<br>Risk Probability: %{x:.1f}%<extra></extra>",
    )
    style_figure(cons_fig, height=320)
    cons_fig.update_layout(
        margin=dict(l=110, r=45, t=55, b=40),
        yaxis=dict(autorange="reversed", title=None),
    )
    cons_fig.update_xaxes(range=[0, 105], ticksuffix="%")

    return banner, chips, gauge_fig, cons_fig
