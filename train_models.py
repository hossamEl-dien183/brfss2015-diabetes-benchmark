"""Train and evaluate the ML models from diabetes_brfss2015_benchmark.ipynb and save artifacts."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "diabetes_dashboard_df.csv"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def build_preprocessor() -> ColumnTransformer:
    """Create the ColumnTransformer matching diabetes_brfss2015_benchmark.ipynb."""
    category_features = ["BMI_Category", "Health_Status"]
    numerical_features = ["BMI", "MentHlth", "PhysHlth", "TotalUnhealthyDays"]
    return ColumnTransformer(
        transformers=[
            ("categoral", OneHotEncoder(handle_unknown="ignore"), category_features),
            ("numerical", RobustScaler(), numerical_features),
        ],
        remainder="passthrough",
    )


def clean_feature_name(raw_name: str) -> str:
    """Convert sklearn transformer feature name into a human-readable label."""
    for prefix in ("categoral__", "numerical__", "remainder__"):
        if raw_name.startswith(prefix):
            raw_name = raw_name[len(prefix) :]
            break
    return raw_name.replace("_", " ")


def select_threshold(y_true: pd.Series, proba: np.ndarray, beta: float) -> float:
    """Return the threshold that maximises F-beta on the validation split."""
    grid = np.round(np.arange(0.05, 0.6001, 0.005), 3)
    scores = [
        fbeta_score(y_true, (proba >= t).astype(int), beta=beta, zero_division=0)
        for t in grid
    ]
    return float(grid[int(np.argmax(scores))])


def downsample_curve(x_vals: np.ndarray, y_vals: np.ndarray, max_points: int = 160):
    """Downsample curve arrays uniformly while preserving endpoints."""
    if len(x_vals) <= max_points:
        return [round(float(v), 5) for v in x_vals], [round(float(v), 5) for v in y_vals]
    indices = np.unique(np.linspace(0, len(x_vals) - 1, max_points, dtype=int))
    return (
        [round(float(x_vals[i]), 5) for i in indices],
        [round(float(y_vals[i]), 5) for i in indices],
    )


def extract_feature_importance(pipeline: Pipeline, model_key: str) -> list[dict]:
    """Extract normalized top feature importances from a fitted pipeline."""
    pre = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    feature_names = [clean_feature_name(n) for n in pre.get_feature_names_out()]

    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        importances = np.abs(np.asarray(model.coef_[0], dtype=float))
    elif hasattr(model, "estimators_"):
        # VotingClassifier / StackingClassifier: average XGB and LGB normalized importances
        imp_list = []
        for est in model.estimators_:
            if hasattr(est, "feature_importances_"):
                vals = np.asarray(est.feature_importances_, dtype=float)
                if vals.sum() > 0:
                    vals = vals / vals.sum()
                imp_list.append(vals)
        if not imp_list:
            return []
        importances = np.mean(imp_list, axis=0)
    else:
        return []

    if importances.sum() > 0:
        importances = importances / importances.sum() * 100.0

    rows = [
        {"feature": name, "importance": round(float(val), 3)}
        for name, val in zip(feature_names, importances)
    ]
    rows.sort(key=lambda r: r["importance"], reverse=True)
    return rows[:15]


def main() -> None:
    print(f"Loading dataset from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["Diabetes_binary"])
    y = df["Diabetes_binary"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Validation split, used only to choose the decision thresholds. The test set is
    # scored once, at the end, after both thresholds have been fixed here.
    X_inner_train, X_val, y_inner_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )

    xgb_best = XGBClassifier(
        n_estimators=400,
        learning_rate=0.03,
        max_depth=5,
        min_child_weight=5,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=2.0,
        reg_lambda=5.0,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    lgb_best = LGBMClassifier(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=6,
        min_child_samples=30,
        subsample=0.85,
        colsample_bytree=0.7,
        reg_alpha=2.0,
        reg_lambda=5.0,
        verbose=-1,
        random_state=42,
        n_jobs=-1,
    )

    model_specs = [
        {
            "key": "stacking_ensemble",
            "name": "Stacking Ensemble (XGB + LGB)",
            "short_name": "Stacking",
            "file": "stacking_ensemble.joblib",
            "estimator": StackingClassifier(
                estimators=[
                    (
                        "xgb",
                        XGBClassifier(
                            n_estimators=400,
                            learning_rate=0.03,
                            max_depth=5,
                            min_child_weight=5,
                            subsample=0.85,
                            colsample_bytree=0.85,
                            reg_alpha=2.0,
                            reg_lambda=5.0,
                            eval_metric="logloss",
                            random_state=42,
                            n_jobs=-1,
                        ),
                    ),
                    (
                        "lgb",
                        LGBMClassifier(
                            n_estimators=250,
                            learning_rate=0.05,
                            num_leaves=31,
                            max_depth=6,
                            min_child_samples=30,
                            subsample=0.85,
                            colsample_bytree=0.7,
                            reg_alpha=2.0,
                            reg_lambda=5.0,
                            verbose=-1,
                            random_state=42,
                            n_jobs=-1,
                        ),
                    ),
                ],
                final_estimator=LogisticRegression(random_state=42),
                cv=5,
                n_jobs=-1,
            ),
            "notes": "Meta-learner (Logistic Regression) stacking tuned XGBoost and LightGBM via 5-fold CV.",
        },
        {
            "key": "voting_ensemble",
            "name": "Soft Voting Ensemble (XGB + LGB)",
            "short_name": "Soft Voting",
            "file": "voting_ensemble.joblib",
            "estimator": VotingClassifier(
                estimators=[
                    (
                        "xgb",
                        XGBClassifier(
                            n_estimators=400,
                            learning_rate=0.03,
                            max_depth=5,
                            min_child_weight=5,
                            subsample=0.85,
                            colsample_bytree=0.85,
                            reg_alpha=2.0,
                            reg_lambda=5.0,
                            eval_metric="logloss",
                            random_state=42,
                            n_jobs=-1,
                        ),
                    ),
                    (
                        "lgb",
                        LGBMClassifier(
                            n_estimators=250,
                            learning_rate=0.05,
                            num_leaves=31,
                            max_depth=6,
                            min_child_samples=30,
                            subsample=0.85,
                            colsample_bytree=0.7,
                            reg_alpha=2.0,
                            reg_lambda=5.0,
                            verbose=-1,
                            random_state=42,
                            n_jobs=-1,
                        ),
                    ),
                ],
                voting="soft",
                weights=[0.55, 0.45],
            ),
            "notes": "Weighted probability blend (55% XGBoost, 45% LightGBM).",
        },
        {
            "key": "xgboost",
            "name": "XGBoost (Tuned)",
            "short_name": "XGBoost",
            "file": "xgboost.joblib",
            "estimator": xgb_best,
            "notes": "RandomizedSearchCV tuned gradient boosted trees (400 trees, depth 5, lr 0.03).",
        },
        {
            "key": "lightgbm",
            "name": "LightGBM (Tuned)",
            "short_name": "LightGBM",
            "file": "lightgbm.joblib",
            "estimator": lgb_best,
            "notes": "RandomizedSearchCV tuned histogram gradient boosting (250 trees, 31 leaves).",
        },
        {
            "key": "random_forest",
            "name": "Random Forest (Tuned)",
            "short_name": "Random Forest",
            "file": "random_forest.joblib",
            "estimator": RandomForestClassifier(
                n_estimators=150,
                max_depth=18,
                min_samples_leaf=25,
                max_features="sqrt",
                max_samples=0.6,
                random_state=42,
                n_jobs=-1,
            ),
            "notes": "RandomizedSearchCV tuned ensemble of 150 trees (max_depth=18, min_samples_leaf=25).",
        },
        {
            "key": "logistic_regression",
            "name": "Logistic Regression",
            "short_name": "Logistic Reg.",
            "file": "logistic_regression.joblib",
            "estimator": LogisticRegression(max_iter=1000, random_state=42),
            "notes": "Linear baseline model; threshold chosen on the validation split.",
        },
        {
            "key": "decision_tree",
            "name": "Decision Tree (Pruned)",
            "short_name": "Decision Tree",
            "file": "decision_tree.joblib",
            "estimator": DecisionTreeClassifier(max_depth=10, random_state=42),
            "notes": "Depth-pruned decision tree (max_depth=10); threshold chosen on the validation split.",
        },
    ]

    evaluation_summary = {
        "dataset": {
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
            "positive_rate_pct": round(float(y.mean() * 100), 2),
            "test_non_diabetic": int((y_test == 0).sum()),
            "test_diabetic": int((y_test == 1).sum()),
            "raw_features": int(X.shape[1]),
            "encoded_features": 35,
        },
        "models": {},
    }

    sweep_thresholds = [round(t, 2) for t in np.linspace(0.10, 0.50, 9)]

    for spec in model_specs:
        key = spec["key"]
        print(f"Training {spec['name']}...")

        # 1. Fit on the inner training portion and choose both thresholds on validation.
        tuning_pipe = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", clone(spec["estimator"])),
        ])
        tuning_pipe.fit(X_inner_train, y_inner_train)
        val_proba = tuning_pipe.predict_proba(X_val)[:, 1]
        t = select_threshold(y_val, val_proba, beta=1.0)
        clinical_threshold = select_threshold(y_val, val_proba, beta=2.0)

        # 2. Refit on the full training portion, with both thresholds now locked.
        pipe = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", clone(spec["estimator"])),
        ])
        pipe.fit(X_train, y_train)

        # Save model pipeline
        joblib.dump(pipe, MODELS_DIR / spec["file"], compress=3)

        # 3. Score the test set once.
        y_proba = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= t).astype(int)

        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = [int(v) for v in cm.ravel()]

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_x, roc_y = downsample_curve(fpr, tpr)

        prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_proba)
        pr_x, pr_y = downsample_curve(rec_curve[::-1], prec_curve[::-1])

        # Threshold sweep from the validation split, not the test set, so no published
        # curve can be read as a threshold chosen on test data.
        thresh_rows = []
        all_t = sorted(set(sweep_thresholds + [t, clinical_threshold]))
        for th in all_t:
            preds_th = (val_proba >= th).astype(int)
            thresh_rows.append({
                "threshold": th,
                "precision": round(float(precision_score(y_val, preds_th, zero_division=0)), 4),
                "recall": round(float(recall_score(y_val, preds_th, zero_division=0)), 4),
                "f1": round(float(f1_score(y_val, preds_th, zero_division=0)), 4),
                "f2": round(float(fbeta_score(y_val, preds_th, beta=2, zero_division=0)), 4),
                "accuracy": round(float(accuracy_score(y_val, preds_th)), 4),
            })

        metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "f2": round(float(fbeta_score(y_test, y_pred, beta=2, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
            "pr_auc": round(float(average_precision_score(y_test, y_proba)), 4),
        }

        evaluation_summary["models"][key] = {
            "key": key,
            "name": spec["name"],
            "short_name": spec["short_name"],
            "file": spec["file"],
            "threshold": t,
            "clinical_threshold": clinical_threshold,
            "notes": spec["notes"],
            "metrics": metrics,
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "roc_curve": {"fpr": roc_x, "tpr": roc_y},
            "pr_curve": {"recall": pr_x, "precision": pr_y},
            "threshold_sweep": thresh_rows,
            "feature_importance": extract_feature_importance(pipe, key),
        }
        print(
            f"  -> Test ROC-AUC={metrics['roc_auc']:.4f} | PR-AUC={metrics['pr_auc']:.4f} | "
            f"F1={metrics['f1']:.4f} | Recall={metrics['recall']:.4f} | Acc={metrics['accuracy']:.4f}"
        )

    out_json = MODELS_DIR / "model_evaluation.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(evaluation_summary, f, indent=2)
    print(f"Saved evaluation summary to {out_json}")


if __name__ == "__main__":
    main()
