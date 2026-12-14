# AI-assisted (Copilot); review each line before submission.
import numpy as np
import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


def test_encode_labels_strips_and_ignores_case():
    assert ml_utils.encode_labels(["Yes", " no ", "YES"]) == [1, 0, 1]


def test_encode_labels_rejects_unknown_answer():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])


def test_split_and_scale_fits_training_rows_only():
    X = np.array([[0.0], [1.0], [2.0], [3.0], [1000.0], [4.0], [5.0], [6.0]])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    X_train, _, _, _, scaler = ml_utils.split_and_scale(X, y, test_size=0.25)
    assert scaler.mean_[0] == np.mean(X_train * scaler.scale_ + scaler.mean_)


def test_threshold_includes_equal_value():
    assert ml_utils.apply_threshold([0.49, 0.5, 0.51]) == [0, 1, 1]


def test_confusion_counts_order():
    assert ml_utils.confusion_counts([0, 0, 1, 1], [0, 1, 0, 1]) == (1, 1, 1, 1)


def test_precision_recall_zero_denominators():
    assert ml_utils.precision_recall([0, 0], [0, 0]) == (0.0, 0.0)


def test_f1_harmonic_mean():
    assert ml_utils.f1(0.5, 1.0) == 0.667
    assert ml_utils.f1(0.0, 0.0) == 0.0


def test_clean_customers_rules_and_input_unchanged():
    raw = pd.DataFrame(
        {
            "customer_id": [" MFN1 ", "MFN2", "MFN3", "MFN4"],
            "area": ["Town"] * 4,
            "area_type": [" rural ", "Urban", "Urban", "Urban"],
            "plan": [" PLUS ", "Basic", "Pro", "Basic"],
            "monthly_fee": ["Rs 1,099", "499", "799", "500"],
            "tenure_months": ["2", "0", "3", "4"],
            "avg_speed_mbps": ["", "1", "2.5", "3"],
            "outages_last_3m": ["1"] * 4,
            "support_calls_last_3m": ["0"] * 4,
            "late_payments_last_6m": ["0"] * 4,
            "payment_mode": ["UPI"] * 4,
            "final_bill_raised": ["No"] * 4,
            "churned": [" YES ", "No", "unknown", "yes"],
        }
    )
    original = raw.copy(deep=True)
    clean = prep.clean_customers(raw)
    assert raw.equals(original)
    assert clean["customer_id"].tolist() == ["MFN1", "MFN4"]
    assert clean.loc[0, "plan"] == "Plus"
    assert clean.loc[0, "monthly_fee"] == 1099
    assert pd.isna(clean.loc[0, "avg_speed_mbps"])
    assert clean["churned"].tolist() == [1, 1]


def test_churn_rate_by_sorted_and_rounded():
    frame = pd.DataFrame({"group": ["B", "A", "A"], "churned": [1, 0, 1]})
    result = prep.churn_rate_by(frame, "group")
    assert result.index.tolist() == ["A", "B"]
    assert result.tolist() == [50.0, 100.0]


def test_split_data_sizes_and_stratifies():
    df = pd.DataFrame(
        {
            "x": range(40),
            "churned": [0] * 30 + [1] * 10,
        }
    )
    X_train, X_test, y_train, y_test = train.split_data(df, features=["x"])
    assert (len(X_train), len(X_test)) == (30, 10)
    assert int(y_test.sum()) == 2


def test_build_pipeline_predicts_and_handles_unknown_category():
    X = pd.DataFrame({"x": [1, 2, 3, 4], "kind": ["a", "b", "a", "b"]})
    model = train.build_pipeline(
        train.DummyClassifier(strategy="most_frequent"),
        numeric=["x"],
        categorical=["kind"],
    ).fit(X, [0, 0, 1, 1])
    assert model.predict(pd.DataFrame({"x": [5], "kind": ["new"]})).tolist() == [0]


def test_evaluate_returns_required_shapes():
    estimator = train.DummyClassifier(strategy="most_frequent").fit(
        pd.DataFrame({"x": [0, 1]}), [0, 1]
    )
    assert train.evaluate(estimator, pd.DataFrame({"x": [0, 1]}), [0, 1]) == {
        "accuracy": 0.5,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "confusion": [[1, 0], [1, 0]],
    }


def test_group_report_sorted_and_zero_churn_group():
    report = train.group_report([1, 0, 0, 1, 1], [1, 1, 0, 0, 1], ["B", "A", "A", "B", "B"])
    assert report.index.tolist() == ["A", "B"]
    assert report.loc["A"].to_dict() == {
        "customers": 2.0,
        "actual_churn_pct": 0.0,
        "predicted_churn_pct": 50.0,
        "recall": 0.0,
    }


def test_clean_text_normalizes_punctuation_and_case():
    assert tickets.clean_text(" NET not working!!! Since 9AM... ") == (
        "net not working since 9am"
    )
    assert tickets.clean_text("Bill: Rs.1,250??") == "bill rs 1 250"


def test_text_model_pipeline_steps():
    model = tickets.build_text_model()
    assert list(model.named_steps) == ["tfidf", "nb"]
    assert model.named_steps["tfidf"].ngram_range == (1, 2)
    assert model.named_steps["nb"].alpha == 0.1


def test_predict_ticket_sends_low_confidence_to_human():
    frame = pd.DataFrame(
        {
            "text": ["bill payment", "internet not working", "slow speed", "new setup"],
            "category": ["billing", "no_connection", "slow_speed", "installation"],
        }
    )
    model = tickets.build_text_model().fit(frame["text"], frame["category"])
    category, probability = tickets.predict_ticket(model, "hello")
    assert category == "needs_human"
    assert isinstance(probability, float)


def test_tickets_usage_without_text(capsys):
    assert tickets.main([]) == 1
    captured = capsys.readouterr()
    assert 'Usage: python tickets.py "<ticket text>"' in captured.err
    assert captured.out == ""
