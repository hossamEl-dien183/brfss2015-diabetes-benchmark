# Diabetes Risk Prediction: A Reproducible Benchmark

Kaggle notebook (runs end to end with outputs): https://www.kaggle.com/code/hossameldien183/diabetes-risk-prediction-a-reproducible-benchmark

A reproducible benchmark on a widely used public health dataset, and a direct test of what actually limits performance.

What the model does: it classifies a self-reported survey answer. The label is whether the respondent has ever been told by a health professional that they have diabetes or prediabetes. It is not a diagnostic tool, and it does not predict who will develop diabetes later. The data is a single cross-sectional survey with no laboratory measurement in it, so the model ranks risk inside a population that was already surveyed; it cannot tell an individual whether they have the condition.

Live dashboard: https://brfss2015-diabetes-benchmark.streamlit.app/

The short version: six model families land within 0.007 ROC-AUC of each other at about 0.82. The limit is the data, not the model.

![Dashboard overview](docs/dashboard/overview.png)

## The question

The starting point was a practical one. A first pass with class weighting and threshold tuning returned modest recall, precision and F1, and the obvious next move was to try harder: better models, more tuning, more resampling. This study tests whether that would help, and answers with a controlled comparison instead of a guess.

Two questions:

1. How much of the performance is model choice, and how much is the signal available in 21 self-reported survey answers?
2. How much of the result is methodology: the split, the duplicate rows, the resampling, and the threshold?

## Dataset

`diabetes_binary_health_indicators_BRFSS2015.csv`, the CDC Behavioral Risk Factor Surveillance System 2015 health indicators file.

- 253,680 survey records, 21 self-reported health and demographic variables, one binary label (diabetes or prediabetes diagnosis).
- 24,206 exact duplicate records removed before any modelling, leaving **229,474 records**. A random split that does not deduplicate first puts identical records on both sides and inflates every test score.
- Positive prevalence in the deduplicated file: **15.3%**.
- Features used: the 21 survey items plus four derived variables (BMI category, any-unhealthy-day indicator, a four-level variable combining mental and physical unhealthy days, total unhealthy days).

The file is public. It is mirrored on Kaggle as the [Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset); download `diabetes_binary_health_indicators_BRFSS2015.csv` and place it in `data/`.

## Protocol

- One stratified 80/20 split into training and test, made once.
- From the training portion, a further 20% held out as a validation set.
- Each model fitted on the inner training portion; its decision threshold chosen on the validation set as the threshold that maximises F1; the model then refitted on the full training portion.
- The test set scored **once**, after every choice had been made. It was not used for model selection, hyperparameter search, or threshold selection.
- Test set: 45,895 records, of which 7,019 are positive.
- The same protocol is implemented twice, in the notebook and in `train_models.py`, and the two agree: fit on the inner training portion, choose the F1 and F2 thresholds on the validation split, refit on the full training portion, score the test set once. The thresholds in `models/model_evaluation.json` are the ones chosen on validation, not typed-in constants.
- The threshold sweep the dashboard draws is computed on the validation split, so no published curve can be read as a threshold chosen on test data.

This ordering is the point of the repository. Selecting a threshold on the test set inflates the score, and it is easy to do by accident.

## Results

Held-out test performance, threshold selected on the validation set (test n = 45,895; 7,019 positives). Precision, recall and F1 are for the positive (diabetic) class.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| XGBoost | 0.8199 | 0.4490 | 0.39 | 0.62 | 0.48 |
| LightGBM | 0.8197 | 0.4481 | 0.39 | 0.62 | 0.48 |
| Soft-vote ensemble (XGB + LGB) | 0.8200 | 0.4488 | 0.39 | 0.62 | 0.48 |
| Stacking ensemble (XGB + LGB) | 0.8199 | 0.4488 | 0.39 | 0.61 | 0.48 |
| Random forest | 0.8155 | 0.4396 | 0.39 | 0.59 | 0.47 |
| Logistic regression | 0.8133 | 0.4304 | 0.37 | 0.63 | 0.47 |
| Decision tree (max_depth = 10) | 0.7999 | 0.4011 | 0.37 | 0.60 | 0.46 |

PR-AUC for logistic regression comes from `train_models.py`; the notebook's logistic regression cell reports ROC-AUC only.

Every row is in the repository. The notebook's saved outputs print the held-out test report and ROC-AUC for each model, and PR-AUC for the random forest, XGBoost, LightGBM and both ensembles; `models/model_evaluation.json` holds the full set for all seven models, including the logistic regression PR-AUC, exactly as the dashboard reads them.

**Reading the table.** Across the six non-tree models ROC-AUC spans 0.813 to 0.820 and F1 spans 0.47 to 0.48, and the total spread is 0.007 ROC-AUC, which is within the variation produced by changing a random seed. The pruned decision tree sits at 0.7999, about 0.02 lower, which is the usual gap between a single tree and an ensemble; it is in the table rather than dropped because it is the only model in the set that can be read as rules. Class weighting, threshold tuning, hyperparameter search, feature engineering and two forms of ensembling each moved the operating point along a single curve. None of them moved the curve.

## Dashboard

`app.py` is a Dash app that turns the study into something a non-specialist can click through, and `streamlit_app.py` is the same dashboard rebuilt in Streamlit, which is the build behind the live link. Both read the same `data/diabetes_dashboard_df.csv` and `models/model_evaluation.json`. Four pages:

- **Overview** — prevalence by age, sex, BMI, general health, education and income, with filters that redraw every chart.
- **Patient Analysis** — a filtered population broken down by risk factors, clinical and lifestyle variables, health burden, socioeconomic status, and correlations between them.
- **Model Performance** — all-model benchmark, confusion matrix, ROC and precision-recall curves, threshold sweep and feature importance for each of the seven trained models, read from `models/model_evaluation.json`.
- **Prediction** — enter a respondent profile and get a risk score from any of the trained models.

![Patient Analysis page](docs/dashboard/patient_analysis.png)

![Model Performance page](docs/dashboard/model_performance.png)

![Prediction page](docs/dashboard/prediction.png)

The prediction page is a demo of the trained pipelines, not a health check. It scores survey answers and returns a probability; it gives no advice.

## Why accuracy is not reported

| Classifier | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Predict all negative | 0.847 | 0.00 | 0.00 | 0.00 | 0.500 |
| Predict all positive | 0.153 | 0.153 | 1.00 | 0.265 | 0.500 |
| XGBoost, selected threshold | 0.80 | 0.40 | 0.61 | 0.48 | 0.820 |

A classifier that never raises an alarm scores 84.7% accuracy and detects nothing. The best model scores 0.80. Any evaluation that leads with accuracy ranks a working model below a useless one.

Read against the right baselines the result is not weak: F1 0.48 is 1.81 times the 0.265 of the all-positive classifier, and PR-AUC 0.449 is 2.9 times the 0.153 no-skill value (equal to prevalence).

## Operating points

A single threshold cannot serve both screening and triage. XGBoost on the held-out test set, thresholds chosen on validation:

| Recall target | Threshold | Precision | Recall | F1 | TP / 1,000 | FP / 1,000 | Flagged / 1,000 |
|---|---|---|---|---|---|---|---|
| 0.70 | 0.195 | 0.351 | 0.705 | 0.468 | 108 | 200 | 307 |
| 0.80 | 0.145 | 0.312 | 0.810 | 0.450 | 124 | 274 | 398 |
| 0.90 | 0.090 | 0.264 | 0.902 | 0.409 | 138 | 384 | 522 |
| max-F1 | 0.240 | 0.390 | 0.622 | 0.479 | 95 | 149 | 244 |

Raising recall from the max-F1 point to 0.90 recovers 43 more true cases per 1,000 and adds 235 false positives per 1,000. Which row is appropriate is a decision about the relative cost of a missed case and a false alarm, not a property of the model.

## The resampling experiment

SMOTE is the usual first answer, so it was tested directly rather than argued about. The same model, seed and file are run three ways. XGBoost, deduplicated file (229,474 records; 15.29% positive before resampling), SMOTE with k = 5 neighbours:

| Variant | Resampling | ROC-AUC | PR-AUC | Precision | Recall | F1 | Accuracy | Threshold |
|---|---|---|---|---|---|---|---|---|
| A | none | 0.8191 | 0.4435 | 0.369 | 0.655 | 0.472 | 0.776 | 0.22 |
| B | SMOTE, training set only | 0.8196 | 0.4473 | 0.392 | 0.600 | 0.474 | 0.797 | 0.26 |
| C | SMOTE, whole dataset before the split | 0.9325 | 0.9092 | 0.851 | 0.758 | 0.802 | 0.875 | 0.39 |

Variants A and B are valid held-out comparisons. Variant C is an invalid diagnostic comparison whose test set was itself resampled.

What it shows:

- **Resampling inside the training data does nothing to discrimination.** B moves ROC-AUC from 0.8191 to 0.8196. What it changes is the precision-recall balance: precision rises from 0.369 to 0.392 as recall falls from 0.655 to 0.600 at the corresponding threshold. That is a different operating point, not a better model.
- **Resampling before the split produces a jump of about 0.11 ROC-AUC**, to 0.9325. This is not a clean causal estimate of leakage. SMOTE interpolates synthetic points between neighbouring real rows, so variant C's test set contains synthetic positives built from training rows: it is a different sample, not the same cases scored again. Its positive prevalence is about 33% rather than 15.3%, which is why its PR-AUC, precision and F1 are not comparable to A and B.
- An invalid pipeline of this kind reaches 0.93. Higher figures need the duplicate rows kept as well.

## Limitations

The ceiling is a property of the data, not of the models.

1. **No laboratory measurements.** All 21 features are self-reported survey answers: no HbA1c, no fasting glucose, no oral glucose tolerance test, no lipid panel. The strongest single predictor available, self-rated general health, is itself a subjective judgement. The model can rank risk; it cannot detect an abnormal glucose level that was never measured.
2. **The label is a self-reported diagnosis, not a measured outcome.** Respondents with the condition who have never been diagnosed are recorded as negative, so an unknown share of the negative class is in fact positive. This caps precision from above: reported precision is an average over a negative class that contains unlabelled cases.
3. **Cross-sectional data.** There is no time dimension, so the model estimates association with current reported status, not the probability that a healthy respondent will develop diabetes. This is risk stratification of an existing population, not forecasting.
4. **The ceiling is stable across methods.** Logistic regression, random forest, XGBoost, LightGBM, soft voting and stacking all land within 0.007 ROC-AUC of each other, between 0.8133 and 0.820. A pruned decision tree is the one exception at 0.7999, about 0.02 lower, which is the usual gap between a single tree and an ensemble. When methods this different converge on one value, the limit is in the signal, not in the fitting.

Moving from a risk model to a detector requires laboratory variables, and adding them changes the task: a model that uses HbA1c to predict a label defined by HbA1c is measuring agreement with the diagnostic test, not estimating risk.

## Repository contents

```
README.md
app.py                                  Dash app entry point (multipage)
streamlit_app.py                        the same dashboard rebuilt in Streamlit
.streamlit/config.toml                  Streamlit theme and server settings
pages/overview.py                       prevalence explorer
pages/patient_analysis.py               population breakdown by risk factor
pages/model_performance.py              curves, confusion matrix, threshold sweep
pages/prediction.py                     score a respondent with any trained model
utils/data_utils.py                     data loading, label maps, chart styling
assets/style.css                        app theme
models/model_evaluation.json            metrics, curves and threshold sweeps the app reads
models/*.joblib                         the seven trained models
data/diabetes_dashboard_df.csv          prepared dataset the app reads
diabetes_brfss2015_benchmark.ipynb      the analysis: cleaning, protocol, models, resampling test
train_models.py                         trains the seven models, writes model_evaluation.json
requirements.txt
render.yaml                             free-tier deployment config
docs/dashboard/                         dashboard screenshots
```

## How to run

```bash
git clone https://github.com/hossamEl-dien183/brfss2015-diabetes-benchmark.git
cd brfss2015-diabetes-benchmark
pip install -r requirements.txt
```

Python 3.11 or newer. The pickled models were built with scikit-learn 1.9.1, which needs 3.11+, and `requirements.txt` pins that exact version: on an older release the logistic regression and stacking models will not unpickle.

### The dashboard

```bash
python app.py
```

Then open `http://127.0.0.1:8050`. The app reads `data/diabetes_dashboard_df.csv` and `models/model_evaluation.json`, both in the repo, so it starts without training anything. The prediction page loads the joblib model you pick, on first use.

The Streamlit build, which is what the live link runs:

```bash
streamlit run streamlit_app.py
```

Tested from a clean clone on Python 3.12: `pip install -r requirements.txt` resolves, both apps start, and all seven saved models load and score.

### The analysis

Download `diabetes_binary_health_indicators_BRFSS2015.csv` from the Kaggle link above and place it in `data/`, then open the notebook and run all cells. It expects the file at `data/diabetes_binary_health_indicators_BRFSS2015.csv`.

The notebook does the full search: `RandomizedSearchCV` over random forest, XGBoost and LightGBM, plus a grid search on the decision tree, so a complete run takes a long time on a laptop. Every model's held-out test scores are printed in the saved outputs, so you can read the results without re-running anything. No GPU is needed.

### Rebuilding the models

```bash
python train_models.py
```

This refits the seven models on the same split and rewrites `models/model_evaluation.json` and the joblib files.

## References

1. Centers for Disease Control and Prevention. Behavioral Risk Factor Surveillance System, 2015 survey data and documentation. Atlanta: CDC.

## Author

Hossam Eldien, December 2026.
