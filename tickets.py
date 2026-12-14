# AI-assisted (Copilot); review each line before submission.
import re
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


CATEGORIES = ["billing", "installation", "no_connection", "slow_speed"]


def clean_text(text):
    """Normalize text to lowercase ASCII letters, digits, and single spaces."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_text_model():
    """Return the specified TF-IDF and Naive Bayes text pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    ngram_range=(1, 2),
                ),
            ),
            ("nb", MultinomialNB(alpha=0.1)),
        ]
    )


def train_and_evaluate(df):
    """Split, train and evaluate using the fixed stratified split."""
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["category"],
        test_size=0.25,
        stratify=df["category"],
        random_state=42,
    )
    model = build_text_model()
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    metrics = {
        "accuracy": round(accuracy_score(y_test, prediction), 3),
        "macro_f1": round(
            f1_score(y_test, prediction, average="macro", zero_division=0), 3
        ),
    }
    return model, metrics, X_test, y_test


def top_words(model, category, n=5):
    """Return highest-weight terms for a class, breaking ties alphabetically."""
    classes = list(model.named_steps["nb"].classes_)
    class_index = classes.index(category)
    terms = model.named_steps["tfidf"].get_feature_names_out()
    weights = model.named_steps["nb"].feature_log_prob_[class_index]
    ranked = sorted(zip(terms, weights), key=lambda item: (-item[1], item[0]))
    return [term for term, _ in ranked[:n]]


def predict_ticket(model, text, min_confidence=0.5):
    """Predict a ticket category or refer low-confidence text to a person."""
    probabilities = model.predict_proba([text])[0]
    best_index = probabilities.argmax()
    category = str(model.named_steps["nb"].classes_[best_index])
    probability = round(float(probabilities[best_index]), 2)
    if probability < min_confidence:
        category = "needs_human"
    return category, probability


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print('Usage: python tickets.py "<ticket text>"', file=sys.stderr)
        return 1
    df = pd.read_csv("data/tickets.csv")
    model = build_text_model().fit(df["text"], df["category"])
    category, probability = predict_ticket(model, " ".join(argv))
    if category == "needs_human":
        print(f"{category} ({probability:.2f}) - send to a support agent")
    else:
        print(f"{category} ({probability:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
