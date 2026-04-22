import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import os
import yaml

from src.data_prep import load_and_split
from src.evaluate import compute_metrics


def load_params():
    with open("params.yaml", "r") as f:
        return yaml.safe_load(f)


def plot_actual_vs_predicted(y_true, y_pred, split_name, run_id):
    """
    Scatter plot of actual vs predicted values.
    A perfect model would have all dots on the red diagonal line.
    """
    fig, ax = plt.subplots(figsize=(7, 7))

    ax.scatter(y_true, y_pred, alpha=0.4, s=18, color="steelblue")

    # Draw the perfect prediction line
    lo = min(float(np.min(y_true)), float(np.min(y_pred)))
    hi = max(float(np.max(y_true)), float(np.max(y_pred)))
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.5, label="Perfect prediction")

    ax.set_xlabel("Actual Quality Score", fontsize=12)
    ax.set_ylabel("Predicted Quality Score", fontsize=12)
    ax.set_title(f"Actual vs Predicted — {split_name}", fontsize=13)
    ax.legend()
    plt.tight_layout()

    os.makedirs("reports", exist_ok=True)
    path = f"reports/pred_{split_name}_{run_id[:6]}.png"
    fig.savefig(path, dpi=120)
    plt.close()
    return path


def plot_feature_importance(model, feature_names, run_id):
    """
    Bar chart of feature importances.
    Only works for tree-based models (RandomForest, GradientBoosting).
    Shows which wine properties matter most for predicting quality.
    """
    if not hasattr(model, "feature_importances_"):
        return None  # Linear models do not have this

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]  # Sort descending

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(
        range(len(importances)),
        importances[indices],
        color="steelblue",
        alpha=0.8
    )
    ax.set_xticks(range(len(importances)))
    ax.set_xticklabels(
        [feature_names[i] for i in indices],
        rotation=45, ha="right", fontsize=10
    )
    ax.set_title("Feature Importances", fontsize=13)
    ax.set_ylabel("Importance Score")
    plt.tight_layout()

    os.makedirs("reports", exist_ok=True)
    path = f"reports/fi_{run_id[:6]}.png"
    fig.savefig(path, dpi=120)
    plt.close()
    return path


def train_and_log(model, run_name: str, params: dict, tags: dict = None):
    """
    Train a model and log everything to MLflow.

    What gets logged:
    - Parameters: every hyperparameter (n_estimators, max_depth, etc.)
    - Metrics: rmse, mae, r2, within_1 for BOTH val and test sets
    - Artifacts: actual vs predicted plot, feature importance plot,
                 the trained model itself, the scaler, params.yaml
    - Tags: model class name, dataset name, any custom tags passed in
    """
    cfg = load_params()["mlflow"]

    # Point MLflow at the local mlruns/ folder
    mlflow.set_tracking_uri(cfg["tracking_uri"])

    # Create the experiment if it does not exist yet
    mlflow.set_experiment(cfg["experiment_name"])

    # Load and split the data fresh for every run
    (X_train, X_val, X_test,
     y_train, y_val, y_test,
     feature_names, scaler) = load_and_split()

    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id

        # ── Log parameters ──────────────────────────────────────────────────
        mlflow.log_params(params)

        # ── Log tags ────────────────────────────────────────────────────────
        mlflow.set_tag("model_class", model.__class__.__name__)
        mlflow.set_tag("dataset", "UCI Wine Quality Red")
        mlflow.set_tag("n_train_samples", len(X_train))
        if tags:
            for k, v in tags.items():
                mlflow.set_tag(k, str(v))

        # ── Train ───────────────────────────────────────────────────────────
        model.fit(X_train, y_train)

        # ── Evaluate on validation set ──────────────────────────────────────
        val_preds  = model.predict(X_val)
        val_metrics = compute_metrics(y_val, val_preds)

        for metric_name, value in val_metrics.items():
            mlflow.log_metric(f"val_{metric_name}", value)

        # ── Evaluate on test set ────────────────────────────────────────────
        test_preds  = model.predict(X_test)
        test_metrics = compute_metrics(y_test, test_preds)

        for metric_name, value in test_metrics.items():
            mlflow.log_metric(f"test_{metric_name}", value)

        # ── Log plots ───────────────────────────────────────────────────────
        val_plot_path = plot_actual_vs_predicted(y_val, val_preds, "val", run_id)
        mlflow.log_artifact(val_plot_path, artifact_path="plots")

        fi_path = plot_feature_importance(model, feature_names, run_id)
        if fi_path:
            mlflow.log_artifact(fi_path, artifact_path="plots")

        # ── Log params.yaml so this run is fully reproducible ───────────────
        mlflow.log_artifact("params.yaml")

        # ── Log the trained model ────────────────────────────────────────────
        # This saves the model in MLflow format so you can load it later
        # with mlflow.pyfunc.load_model() — used in Phase 3 serving
        input_example = pd.DataFrame(X_val[:3], columns=feature_names)

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            input_example=input_example,
            registered_model_name=f"wine-{run_name.lower().replace(' ', '-').replace('_', '-')}",
        )

        # ── Save the scaler as an artifact too ───────────────────────────────
        # The scaler MUST be saved with the model — at serving time
        # you need to apply the same scaling that training used
        os.makedirs("models", exist_ok=True)
        scaler_path = f"models/scaler_{run_id[:6]}.pkl"
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)
        mlflow.log_artifact(scaler_path, artifact_path="model")

        # ── Print a one-line summary ─────────────────────────────────────────
        print(
            f"  [{run_name:25s}] "
            f"val_rmse={val_metrics['rmse']:.4f}  "
            f"test_r2={test_metrics['r2']:.4f}  "
            f"within_1={test_metrics['within_1']:.1f}%  "
            f"run_id={run_id[:8]}"
        )

        return run