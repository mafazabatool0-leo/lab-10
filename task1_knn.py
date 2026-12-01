"""
Task 1 - KNN Subscription Classifier
CS-402L Data Science Lab 10

"""
from pathlib import Path
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score,
    f1_score, roc_auc_score
)

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "bank.csv"


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "bank.csv was not found. Download the UCI Bank Marketing dataset "
            "and place bank.csv beside this Python file."
        )

    df = pd.read_csv(DATA_FILE, sep=";")
    numeric = ["age", "balance"]
    categorical = ["job", "housing"]
    X = df[numeric + categorical]
    y = df["y"].map({"no": 0, "yes": 1})

    if y.isna().any():
        raise ValueError("Unexpected target values found in column 'y'.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessing = ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])

    model = Pipeline([
        ("prepare", preprocessing),
        ("model", KNeighborsClassifier(n_neighbors=3))
    ])
    model.fit(X_train, y_train)

    predicted = model.predict(X_test)
    probability = model.predict_proba(X_test)[:, 1]

    lines = [
        "TASK 1 - KNN SUBSCRIPTION CLASSIFIER",
        f"Dataset rows: {len(df)}",
        f"Train/test rows: {len(X_train)} / {len(X_test)}",
        "Features: age, balance, job, housing",
        "Classifier: KNeighborsClassifier(n_neighbors=3)",
        "Confusion matrix (rows=actual, columns=predicted; 0=no, 1=yes):",
        str(confusion_matrix(y_test, predicted)),
        f"Precision: {precision_score(y_test, predicted, zero_division=0):.3f}",
        f"Recall: {recall_score(y_test, predicted, zero_division=0):.3f}",
        f"F1-score: {f1_score(y_test, predicted, zero_division=0):.3f}",
        f"ROC-AUC: {roc_auc_score(y_test, probability):.3f}",
        "",
        "False positive (FP): The model predicts that a customer will subscribe (yes),",
        "but the customer actually does not subscribe (no).",
        "False negative (FN): The model predicts that a customer will not subscribe (no),",
        "but the customer actually subscribes (yes).",
    ]
    output = "\n".join(lines)
    print(output)

if __name__ == "__main__":
    main()
