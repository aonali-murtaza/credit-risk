
import os
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# ------------------------------------------------
# 1. MLflow Configuration
# ------------------------------------------------

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment(
    "Credit Card Fraud Detection - Decision Tree"
)

# ------------------------------------------------
# 2. Load Dataset
# ------------------------------------------------

df = pd.read_csv("data/processed/creditcard_processed.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

# ------------------------------------------------
# 3. Train-Test Split
# ------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ------------------------------------------------
# 4. Initialize Decision Tree
# ------------------------------------------------

model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42
)

# ------------------------------------------------
# 5. Train and Track Experiment
# ------------------------------------------------

with mlflow.start_run(run_name="DecisionTree_Experiment_01"):

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Log parameters
    mlflow.log_param("algorithm", "Decision Tree")
    mlflow.log_param("criterion", "gini")
    mlflow.log_param("max_depth", 10)
    mlflow.log_param("min_samples_split", 10)
    mlflow.log_param("min_samples_leaf", 5)
    mlflow.log_param("class_weight", "balanced")

    # Calculate metrics
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    # Log metrics
    mlflow.log_metrics(metrics)

    # Log confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    os.makedirs("reports", exist_ok=True)

    cm_df = pd.DataFrame(
        cm,
        index=["Actual_0", "Actual_1"],
        columns=["Predicted_0", "Predicted_1"]
    )

    cm_path = "reports/decision_tree_confusion_matrix.csv"
    cm_df.to_csv(cm_path)

    mlflow.log_artifact(cm_path)

    # Log model
    mlflow.sklearn.log_model(
        model,
        name="decision_tree_model",
        skops_trusted_types=["sklearn.tree._tree.Tree"]
    )

    # Save independent model artifact
    os.makedirs("models/trained", exist_ok=True)

    joblib.dump(
        model,
        "models/trained/decision_tree_model.pkl"
    )

    print("\nDecision Tree Experiment Completed")
    print("Metrics:", metrics)
    print("Confusion Matrix:\n", cm)
