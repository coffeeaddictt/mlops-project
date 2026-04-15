from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from src.utils import clean_text

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "mbti_1.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "model.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df[["type", "posts"]].dropna().copy()
    df["posts_clean"] = df["posts"].apply(clean_text)
    df["label"] = df["type"].apply(lambda x: "introvert" if str(x).startswith("I") else "extrovert")
    df = df[df["posts_clean"].str.len() > 20].reset_index(drop=True)
    return df


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(max_features=12000, ngram_range=(1, 2), stop_words="english")),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42, solver="liblinear")),
        ]
    )


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df["posts_clean"],
        df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    metrics = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "f1_macro": round(float(f1_score(y_test, preds, average="macro")), 4),
        "labels": sorted(df["label"].unique().tolist()),
        "classification_report": classification_report(y_test, preds),
    }
    joblib.dump(pipeline, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print("Dataset loaded:", len(df), "rows")
    print("Train rows:", len(X_train))
    print("Test rows:", len(X_test))
    print("Accuracy:", metrics["accuracy"])
    print("F1 macro:", metrics["f1_macro"])
    print("\nClassification report:\n")
    print(metrics["classification_report"])
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Metrics saved to: {METRICS_PATH}")

if __name__ == "__main__":
    main()
