
import os
import yaml
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier


def train_model():

    # STEP 1: Load YAML parameters
    with open("params.yaml", "r") as file:
        params = yaml.safe_load(file)

    model_params = params["model"]

    # STEP 2: Load processed dataset
    df = pd.read_csv(
        "data/processed/creditcard_processed.csv"
    )

    print("Dataset shape:", df.shape)

    # STEP 3: Separate features and target
    X = df.drop("Class", axis=1)
    y = df["Class"]

    # STEP 4: Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=model_params["random_state"],
        stratify=y
    )

    # STEP 5: Initialize model
    model = XGBClassifier(
        max_depth=model_params["max_depth"],
        learning_rate=model_params["learning_rate"],
        n_estimators=model_params["n_estimators"],
        random_state=model_params["random_state"],
        eval_metric="logloss"
    )

    # STEP 6: Train model
    print("Training XGBoost model...")
    model.fit(X_train, y_train)

    # STEP 7: Prediction
    y_pred = model.predict(X_test)

    # STEP 8: Evaluation
    print("\nAccuracy:", accuracy_score(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # STEP 9: Save model
    os.makedirs("models/trained", exist_ok=True)

    joblib.dump(model, "models/trained/model.pkl")

    print("Model saved successfully!")


if __name__ == "__main__":
    train_model()
