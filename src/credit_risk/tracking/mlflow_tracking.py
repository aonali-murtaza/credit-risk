import mlflow
import mlflow.sklearn
import mlflow.xgboost

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


def track_model(model, X_train, y_train,
                X_test, y_test):

    mlflow.set_experiment(
        "CreditRisk_Prediction"
    )

    with mlflow.start_run():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        probabilities = model.predict_proba(X_test)[:, 1]

        mlflow.log_param(
            "algorithm",
            model.__class__.__name__
        )

        mlflow.log_metric(
            "accuracy",
            accuracy_score(y_test, predictions)
        )

        mlflow.log_metric(
            "precision",
            precision_score(y_test, predictions)
        )

        mlflow.log_metric(
            "recall",
            recall_score(y_test, predictions)
        )

        mlflow.log_metric(
            "f1_score",
            f1_score(y_test, predictions)
        )

        mlflow.log_metric(
            "roc_auc",
            roc_auc_score(y_test, probabilities)
        )

        mlflow.sklearn.log_model(
            model,
            name="credit_risk_model"
        )

    return model