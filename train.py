# AI-assisted (Copilot); review each line before submission.
import json
import os

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from prep import clean_customers, load_raw


NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m",
]
CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


def split_data(df, features=FEATURES):
    """Create the reproducible stratified train/test split."""
    return train_test_split(
        df[features],
        df[TARGET],
        test_size=0.25,
        stratify=df[TARGET],
        random_state=42,
    )


def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """Build preprocessing and estimator into one leakage-safe pipeline."""
    numeric_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    preprocessing = ColumnTransformer(
        [
            ("numbers", numeric_pipeline, numeric),
            (
                "categories",
                OneHotEncoder(handle_unknown="ignore"),
                categorical,
            ),
        ]
    )
    return Pipeline([("preprocess", preprocessing), ("model", model)])


def evaluate(pipe, X_test, y_test):
    """Return rounded classification metrics and a fixed-label confusion matrix."""
    pred = pipe.predict(X_test)
    return {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "precision": round(precision_score(y_test, pred, zero_division=0), 3),
        "recall": round(recall_score(y_test, pred, zero_division=0), 3),
        "f1": round(f1_score(y_test, pred, zero_division=0), 3),
        "confusion": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
    }


def group_report(y_true, y_pred, groups):
    """Summarize actual and predicted churn and recall for each group."""
    frame = pd.DataFrame(
        {
            "actual": list(y_true),
            "predicted": list(y_pred),
            "group": list(groups),
        }
    )
    rows = []
    for group, values in frame.groupby("group", sort=True):
        actual = values["actual"]
        predicted = values["predicted"]
        churners = int(actual.sum())
        rows.append(
            {
                "group": group,
                "customers": len(values),
                "actual_churn_pct": round(actual.mean() * 100, 1),
                "predicted_churn_pct": round(predicted.mean() * 100, 1),
                "recall": round(
                    ((actual == 1) & (predicted == 1)).sum() / churners
                    if churners
                    else 0.0,
                    3,
                ),
            }
        )
    return pd.DataFrame(rows).set_index("group")


def _report_line(name, result):
    print(
        f"{name}: accuracy={result['accuracy']:.3f}, "
        f"precision={result['precision']:.3f}, recall={result['recall']:.3f}, "
        f"f1={result['f1']:.3f}, confusion={result['confusion']}"
    )


def main():
    df = clean_customers(load_raw("data/customers.csv"))
    X_train, X_test, y_train, y_test = split_data(df)
    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(
            max_iter=1000, class_weight="balanced"
        ),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }
    metrics = {}
    fitted = {}
    for name, estimator in models.items():
        pipe = build_pipeline(estimator)
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        metrics[name] = evaluate(pipe, X_test, y_test)
        _report_line(name, metrics[name])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(
        build_pipeline(
            LogisticRegression(max_iter=1000, class_weight="balanced")
        ),
        X_train,
        y_train,
        cv=cv,
        scoring="f1",
    )
    print(f"logistic_balanced 5-fold CV F1: {scores.mean():.3f} ± {scores.std():.3f}")

    leak_features = FEATURES + ["final_bill_raised"]
    leak_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        numeric=NUMERIC,
        categorical=CATEGORICAL + ["final_bill_raised"],
    )
    leak_pipe.fit(X_train.join(df.loc[X_train.index, ["final_bill_raised"]]), y_train)
    leak_test = X_test.join(df.loc[X_test.index, ["final_bill_raised"]])
    metrics["leakage"] = evaluate(leak_pipe, leak_test[leak_features], y_test)
    _report_line("leakage", metrics["leakage"])

    balanced = fitted["logistic_balanced"]
    groups = df.loc[X_test.index, "area_type"]
    print("Fairness by area_type:")
    print(group_report(y_test, balanced.predict(X_test), groups).to_string())
    os.makedirs("out", exist_ok=True)
    with open("out/metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
