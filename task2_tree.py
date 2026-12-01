"""
Task 2 - Decision Tree Client Classifier
CS-402L Data Science Lab 10

"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score,
    f1_score, roc_auc_score
)

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "bank.csv"


def evaluate_depth(depth, X_train, X_test, y_train, y_test, numeric, categorical):
    preprocessing = ColumnTransformer([
        ("numbers", StandardScaler(), numeric),                         
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])
    model = Pipeline([
        ("prepare", preprocessing),
        ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))
    ])
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    probability = model.predict_proba(X_test)[:, 1]

    scores = {
        "precision": precision_score(y_test, predicted, zero_division=0),
        "recall": recall_score(y_test, predicted, zero_division=0),
        "f1": f1_score(y_test, predicted, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probability),
    }
    return confusion_matrix(y_test, predicted), scores

def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "bank.csv was not found. Download the UCI Bank Marketing dataset "
            "and place bank.csv beside this Python file."
        )

    df = pd.read_csv(DATA_FILE, sep=";")
    numeric = ["balance", "campaign"]
    categorical = ["education", "marital"]
    X = df[numeric + categorical]
    y = df["y"].map({"no": 0, "yes": 1})

    if y.isna().any():
        raise ValueError("Unexpected target values found in column 'y'.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    results = {}
    output = [
        "TASK 2 - DECISION TREE CLIENT CLASSIFIER",
        f"Dataset rows: {len(df)}",
        f"Train/test rows: {len(X_train)} / {len(X_test)}",
        "Features: balance, campaign, education, marital",
    ]

    for depth in (4, 8):
        matrix, scores = evaluate_depth(
            depth, X_train, X_test, y_train, y_test, numeric, categorical
        )
        results[depth] = scores
        output.extend([
            "",
            f"DECISION TREE - max_depth={depth}",
            "Confusion matrix (rows=actual, columns=predicted; 0=no, 1=yes):",
            str(matrix),
            f"Precision: {scores['precision']:.3f}",
            f"Recall: {scores['recall']:.3f}",
            f"F1-score: {scores['f1']:.3f}",
            f"ROC-AUC: {scores['roc_auc']:.3f}",
        ])

    better_depth = max(results, key=lambda d: results[d]["f1"])
    output.extend([
        "",
        "COMPARISON",
        "Depth | F1-score | ROC-AUC",
        "------|----------|--------",
        f"4     | {results[4]['f1']:.3f}    | {results[4]['roc_auc']:.3f}",
        f"8     | {results[8]['f1']:.3f}    | {results[8]['roc_auc']:.3f}",
        "",
        f"Depth {better_depth} has the better test F1-score "
        f"({results[better_depth]['f1']:.3f})."
    ])

    text = "\n".join(output)
    print(text)


if __name__ == "__main__":
    main()
