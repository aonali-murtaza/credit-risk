
import os
import joblib
import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

import pandas as pd

from sklearn.model_selection import train_test_split

# Load processed dataset
df = pd.read_csv("data/processed/creditcard_processed.csv")

# Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
# MLflow configuration
mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment(
    "Credit Card Fraud Detection - Random Forest"
)

# Use the same processed dataset and existing train/test split
# Replace these variables with your project's actual data-loading code.
# X_train, X_test, y_train, y_test = ...

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

with mlflow.start_run(run_name="RandomForest_Experiment_01"):

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Log parameters
    mlflow.log_param("algorithm", "Random Forest")
    mlflow.log_param("n_estimators", 200)
    mlflow.log_param("max_depth", 10)
    mlflow.log_param("class_weight", "balanced")

    # Log metrics
    mlflow.log_metric("accuracy", accuracy_score(y_test, y_pred))
    mlflow.log_metric("precision", precision_score(y_test, y_pred, zero_division=0))
    mlflow.log_metric("recall", recall_score(y_test, y_pred, zero_division=0))
    mlflow.log_metric("f1_score", f1_score(y_test, y_pred, zero_division=0))
    mlflow.log_metric("roc_auc", roc_auc_score(y_test, y_prob))

    # Log model in MLflow
    mlflow.sklearn.log_model(
        model,
        name="random_forest_model",
        skops_trusted_types=["sklearn.tree._tree.Tree"]
    )
    # Save model separately
    os.makedirs("models/trained", exist_ok=True)

    joblib.dump(
        model,
        "models/trained/random_forest_model.pkl"
    )

    print("Random Forest experiment completed.")
