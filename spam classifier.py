
"""
Train a logistic regression spam classifier on `spam_or_not_spam.csv`.

Usage:
  python "spam classifier.py" --data PATH_TO_CSV --save-model model.joblib

Defaults to the dataset path provided in the IDE context.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DEFAULT_DATA = Path(
    r"c:\Users\Rasir\AppData\Local\Temp\436df3eb-9843-49b7-ad24-0d8aa78595fb_archive (8).zip.5fb\spam_or_not_spam.csv"
)


def load_data(path: Path) -> pd.DataFrame:
    """Load the CSV and drop rows with missing text/labels."""
    df = pd.read_csv(path)
    df = df.dropna(subset=["email", "label"])
    df["email"] = df["email"].astype(str)
    return df


def build_pipeline() -> Pipeline:
    """Vectorize text with TF-IDF and fit a balanced logistic regression."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=20000,
                    ngram_range=(1, 2),
                    lowercase=True,
                    stop_words="english",
                    min_df=2,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000, class_weight="balanced", solver="lbfgs"
                ),
            ),
        ]
    )


def train(
    data_path: Path,
    test_size: float = 0.2,
    seed: int = 42,
    model_out: Optional[Path] = None,
) -> None:
    df = load_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        df["email"],
        df["label"],
        test_size=test_size,
        random_state=seed,
        stratify=df["label"],
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"Test accuracy: {acc:.3f}")
    print("Classification report:")
    print(classification_report(y_test, y_pred, digits=3))

    if model_out:
        try:
            import joblib  # type: ignore
        except ModuleNotFoundError:
            raise SystemExit(
                "joblib is required to save the model. Install with `pip install joblib`."
            )
        else:
            joblib.dump(pipeline, model_out)
            print(f"Saved model to {model_out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a logistic regression spam classifier."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="Path to spam_or_not_spam.csv (default: dataset from IDE context).",
    )
    parser.add_argument(
        "--save-model",
        type=Path,
        default=None,
        help="Optional path to write the trained model with joblib.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test split fraction (default: 0.2).",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        data_path=args.data,
        test_size=args.test_size,
        seed=args.seed,
        model_out=args.save_model,
    )