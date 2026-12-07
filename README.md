# Diabetes Risk Prediction: A Reproducible Benchmark

Kaggle notebook (runs end to end with outputs): https://www.kaggle.com/code/hossameldien183/diabetes-risk-prediction-a-reproducible-benchmark

A reproducible benchmark on a widely used public health dataset, and a direct test of what actually limits performance.

<!-- LIVE DEMO: add "Live dashboard: <url>" here once the free deploy is up and checked. -->

The short version: six model families land within 0.007 ROC-AUC of each other at about 0.82. The limit is the data, not the model.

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

This ordering is the point of the repository. Selecting a threshold on the test set inflates the score, and it is easy to do by accident.

## Results

Held-out test performance, threshold selected on the validation set (test n = 45,895; 7,019 positives). Precision, recall and F1 are for the positive (diabetic) class.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| XGBoost | 0.820 | 0.4487 | 0.40 | 0.61 | 0.48 |
| LightGBM | 0.8197 | 0.4481 | 0.38 | 0.64 | 0.48 |
| Soft-vote ensemble (XGB + LGB) | 0.820 | 0.4487 | 0.39 | 0.62 | 0.48 |
| Stacking ensemble (XGB + LGB) | 0.820 | 0.4488 | 0.39 | 0.61 | 0.48 |
| Random forest | 0.8155 | 0.4396 | 0.40 | 0.58 | 0.47 |
| Logistic regression | 0.8133 | not computed | 0.36 | 0.67 | 0.47 |

PR-AUC for logistic regression was not computed in the notebook; the cell is left blank rather than estimated.

Every row is in the repository. The notebook's saved outputs print the held-out test report, ROC-AUC and PR-AUC for the random forest, logistic regression, XGBoost, LightGBM and soft-vote ensemble; `models/model_evaluation.json` holds the same figures for all seven models, including the stacking ensemble, exactly as the dashboard reads them.

**Reading the table.** ROC-AUC spans 0.813 to 0.820 and F1 spans 0.47 to 0.48 across six model families, two of them ensembles. The total spread is 0.007 ROC-AUC, which is within the variation produced by changing a random seed. Class weighting, threshold tuning, hyperparameter search, feature engineering and two forms of ensembling each moved the operating point along a single curve. None of them moved the curve.
