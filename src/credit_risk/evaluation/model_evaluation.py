import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)


def evaluate_model():

    # STEP 1: Load processed dataset
    df = pd.read_csv(
        "data/processed/creditcard_processed.csv"
    )

    X = df.drop("Class", axis=1)
    y = df["Class"]

    # STEP 2: Split dataset (same random state as training)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # STEP 3: Load trained model
    model = joblib.load(
        "models/trained/model.pkl"
    )

    print("Model loaded successfully!")

    # STEP 4: Make predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # STEP 5: Calculate evaluation metrics
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    # STEP 6: Print results
    print("\nModel Evaluation Results")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # STEP 7: Save evaluation metrics
    os.makedirs("reports", exist_ok=True)

    with open("reports/metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    print("\nEvaluation metrics saved successfully!")


if __name__ == "__main__":
    evaluate_model()