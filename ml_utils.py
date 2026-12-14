# AI-assisted (Copilot); review each line before submission.
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


LABELS = {"yes": 1, "no": 0}


def encode_labels(values):
    """Turn yes/no answers into labels, ignoring surrounding spaces and case."""
    return [LABELS[value.strip().lower()] for value in values]


def split_and_scale(X, y, test_size=0.25, seed=42):
    """Split first, then fit the scaler on training rows only."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    return (
        scaler.transform(X_train),
        scaler.transform(X_test),
        y_train,
        y_test,
        scaler,
    )


def apply_threshold(probabilities, threshold=0.5):
    """Return one when probability is at least the threshold."""
    return [1 if probability >= threshold else 0 for probability in probabilities]


def confusion_counts(y_true, y_pred):
    """Return true negatives, false positives, false negatives, true positives."""
    tn = fp = fn = tp = 0
    for actual, predicted in zip(y_true, y_pred):
        if actual == 1 and predicted == 1:
            tp += 1
        elif actual == 0 and predicted == 0:
            tn += 1
        elif actual == 0 and predicted == 1:
            fp += 1
        else:
            fn += 1
    return tn, fp, fn, tp


def precision_recall(y_true, y_pred):
    """Return precision and recall, using zero when a denominator is zero."""
    _, fp, fn, tp = confusion_counts(y_true, y_pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return round(precision, 3), round(recall, 3)


def f1(precision, recall):
    """Return the harmonic mean of precision and recall."""
    if precision + recall == 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 3)
