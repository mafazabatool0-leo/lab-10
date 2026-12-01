"""
Task 3 - Fair comparison of KNN and Decision Tree
CS-402L Data Science Lab 10

"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score,
    f1_score, roc_auc_score
)

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "bank.csv"


def make_preprocessing(numeric, categorical):
    return ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])

def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "bank.csv was not found. Download the UCI Bank Marketing dataset "
            "and place bank.csv beside this Python file."
        )

    df = pd.read_csv(DATA_FILE, sep=";")
    numeric = ["age", "balance", "campaign", "previous"]
    categorical = ["job", "education", "housing", "loan"]
    X = df[numeric + categorical]
    y = df["y"].map({"no": 0, "yes": 1})

    if y.isna().any():
        raise ValueError("Unexpected target values found in column 'y'.")

    # First split: 60% training and 40% temporary data.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, random_state=42, stratify=y
    )
    # Second split: divide the temporary 40% equally into validation and test.
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    candidates = []
    output = [
        "TASK 3 - FAIR CLASSIFIER COMPARISON",
        f"Dataset rows: {len(df)}",
        f"Train/validation/test rows: {len(X_train)} / {len(X_val)} / {len(X_test)}",
        "Features: age, balance, campaign, previous, job, education, housing, loan",
        "",
        "VALIDATION RESULTS (all six candidates)",
        "Classifier | Setting | Validation F1-score",
        "-----------|---------|--------------------",
    ]

    # Fit each candidate on training data only; choose using validation F1.
    for k in (3, 5, 9):
        pipeline = Pipeline([
            ("prepare", make_preprocessing(numeric, categorical)),
            ("model", KNeighborsClassifier(n_neighbors=k))
        ])
        pipeline.fit(X_train, y_train)
        val_prediction = pipeline.predict(X_val)
        val_f1 = f1_score(y_val, val_prediction, zero_division=0)
        candidates.append((val_f1, "KNN", k, pipeline))
        output.append(f"KNN        | n_neighbors={k:<2} | {val_f1:.3f}")

    for depth in (3, 5, 8):
        pipeline = Pipeline([
            ("prepare", make_preprocessing(numeric, categorical)),
            ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))
        ])
        pipeline.fit(X_train, y_train)
        val_prediction = pipeline.predict(X_val)
        val_f1 = f1_score(y_val, val_prediction, zero_division=0)
        candidates.append((val_f1, "Decision Tree", depth, pipeline))
        output.append(f"Decision Tree | max_depth={depth:<2} | {val_f1:.3f}")

    best_f1, best_name, best_setting, best_pipeline = max(
        candidates, key=lambda item: item[0]
    )

    # The test set is used only once, after model selection is complete.
    test_prediction = best_pipeline.predict(X_test)
    test_probability = best_pipeline.predict_proba(X_test)[:, 1]
    matrix = confusion_matrix(y_test, test_prediction)
    precision = precision_score(y_test, test_prediction, zero_division=0)
    recall = recall_score(y_test, test_prediction, zero_division=0)
    test_f1 = f1_score(y_test, test_prediction, zero_division=0)
    roc_auc = roc_auc_score(y_test, test_probability)

    if best_name == "KNN":
        selected_description = f"KNN with n_neighbors={best_setting}"
    else:
        selected_description = f"Decision Tree with max_depth={best_setting}"

    output.extend([
        "",
        f"Chosen classifier: {selected_description}",
        f"Best validation F1-score: {best_f1:.3f}",
        "",
        "FINAL TEST RESULTS (chosen pipeline only)",
        "Confusion matrix (rows=actual, columns=predicted; 0=no, 1=yes):",
        str(matrix),
        f"Precision: {precision:.3f}",
        f"Recall: {recall:.3f}",
        f"F1-score: {test_f1:.3f}",
        f"ROC-AUC: {roc_auc:.3f}",
        "",
        "CONCLUSION",
        "False negatives are customers who actually subscribe but are predicted as not subscribing.",
        "A higher recall means the classifier identifies a larger proportion of actual subscribers,",
        "which reduces false negatives. Recall should therefore be considered alongside precision."
    ])

    text = "\n".join(output)
    print(text)


if __name__ == "__main__":
    main()
