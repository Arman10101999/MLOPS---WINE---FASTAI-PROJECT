"""
10 experiments:
  1  RF Baseline       — standard random forest
  2  RF Deep           — no depth limit, more trees
  3  RF Shallow        — constrained depth, regularised
  4  RF Large          — 500 trees
  5  GB Standard       — gradient boosting, default settings
  6  GB Slow Learner   — low learning rate, more trees
  7  Ridge             — linear model, L2 regularisation
  8  Lasso             — linear model, L1 regularisation
  9  ElasticNet        — linear model, L1 + L2 combined
  10 RF Optuna         — automated hyperparameter search (30 trials)

Why these 10?
  Experiments 1-4 show the effect of depth and tree count on RF.
  Experiments 5-6 show the effect of learning rate on GB.
  Experiments 7-9 establish linear baselines — any tree model that
    does not beat Ridge is not worth deploying.
  Experiment 10 finds the best RF hyperparameters automatically.
"""

import warnings
warnings.filterwarnings("ignore")

import optuna
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error

from src.train import train_and_log
from src.data_prep import load_and_split

# Suppress Optuna's progress output — we print our own
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ── Experiments 1–4: Random Forest variants ────────────────────────────────

def exp1_rf_baseline():
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    params = {
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_split": 2,
    }
    return train_and_log(model, "RF-baseline", params)


def exp2_rf_deep():
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,    # No limit — trees grow until pure leaves
        random_state=42,
        n_jobs=-1
    )
    params = {
        "n_estimators": 200,
        "max_depth": "none",
        "min_samples_split": 2,
    }
    return train_and_log(model, "RF-deep", params)


def exp3_rf_shallow():
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=5,       # Shallow trees = more regularisation
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    params = {
        "n_estimators": 100,
        "max_depth": 5,
        "min_samples_split": 5,
    }
    return train_and_log(model, "RF-shallow", params)


def exp4_rf_large():
    model = RandomForestRegressor(
        n_estimators=500,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    )
    params = {
        "n_estimators": 500,
        "max_depth": 15,
        "min_samples_split": 2,
    }
    return train_and_log(model, "RF-large", params)


# ── Experiments 5–6: Gradient Boosting variants ────────────────────────────

def exp5_gb_standard():
    model = GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=42
    )
    params = {
        "n_estimators": 100,
        "learning_rate": 0.1,
        "max_depth": 5,
    }
    return train_and_log(model, "GB-standard", params)


def exp6_gb_slow_learner():
    # Lower learning rate = each tree corrects less aggressively
    # Needs more trees to compensate, but often generalises better
    model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=4,
        random_state=42
    )
    params = {
        "n_estimators": 300,
        "learning_rate": 0.03,
        "max_depth": 4,
    }
    return train_and_log(model, "GB-slow-learner", params)


# ── Experiments 7–9: Linear baselines ─────────────────────────────────────

def exp7_ridge():
    # If tree models do not beat this, something is wrong
    model = Ridge(alpha=1.0)
    params = {"alpha": 1.0, "model_family": "linear"}
    return train_and_log(model, "Ridge", params, tags={"category": "linear-baseline"})


def exp8_lasso():
    # L1 regularisation — tends to zero out weak features
    model = Lasso(alpha=0.01, max_iter=10000)
    params = {"alpha": 0.01, "max_iter": 10000, "model_family": "linear"}
    return train_and_log(model, "Lasso", params, tags={"category": "linear-baseline"})


def exp9_elasticnet():
    # Combines L1 and L2 — l1_ratio=0.5 means 50/50 mix
    model = ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=10000)
    params = {"alpha": 0.01, "l1_ratio": 0.5, "max_iter": 10000}
    return train_and_log(model, "ElasticNet", params, tags={"category": "linear-baseline"})


# ── Experiment 10: Optuna hyperparameter search ────────────────────────────

def exp10_optuna_rf():
    """
    Optuna runs 30 trials, each trying a different combination of
    hyperparameters. It uses Bayesian optimization — each trial
    learns from the previous ones to search smarter, not randomly.

    The best set of params found is then trained and logged as
    a full MLflow run.
    """
    print("  [Optuna] Running 30 trials to find best RF hyperparameters...")

    # Load data once for all trials
    X_train, X_val, _, y_train, y_val, _, _, _ = load_and_split()

    def objective(trial):
        # Optuna suggests a value for each hyperparameter
        params = {
            "n_estimators":      trial.suggest_int("n_estimators", 50, 500),
            "max_depth":         trial.suggest_int("max_depth", 3, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features":      trial.suggest_categorical(
                                     "max_features", ["sqrt", "log2", 0.5, 0.8]
                                 ),
        }
        model = RandomForestRegressor(**params, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        val_preds = model.predict(X_val)
        # Return RMSE — Optuna minimises this
        return float(np.sqrt(mean_squared_error(y_val, val_preds)))

    study = optuna.create_study(
        direction="minimize",
        study_name="rf-optuna-search"
    )
    study.optimize(objective, n_trials=30)

    best_params = study.best_params
    print(f"  [Optuna] Best val_rmse: {study.best_value:.4f}")
    print(f"  [Optuna] Best params: {best_params}")

    # Now train the best model and log it as a full MLflow run
    best_model = RandomForestRegressor(
        **best_params,
        random_state=42,
        n_jobs=-1
    )
    return train_and_log(
        best_model,
        "RF-optuna",
        best_params,
        tags={
            "category": "optuna",
            "optuna_trials": 30,
            "optuna_best_val_rmse": round(study.best_value, 4)
        }
    )


# ── Run all 10 experiments ──────────────────────────────────────────────────

if __name__ == "__main__":
    experiments = [
        ("1/10  RF Baseline",    exp1_rf_baseline),
        ("2/10  RF Deep",        exp2_rf_deep),
        ("3/10  RF Shallow",     exp3_rf_shallow),
        ("4/10  RF Large",       exp4_rf_large),
        ("5/10  GB Standard",    exp5_gb_standard),
        ("6/10  GB Slow Learner",exp6_gb_slow_learner),
        ("7/10  Ridge",          exp7_ridge),
        ("8/10  Lasso",          exp8_lasso),
        ("9/10  ElasticNet",     exp9_elasticnet),
        ("10/10 Optuna RF",      exp10_optuna_rf),
    ]

    print("\n" + "="*65)
    print("  Running 10 MLflow experiments on UCI Wine Quality dataset")
    print("="*65 + "\n")

    for label, fn in experiments:
        print(f"[{label}]")
        fn()
        print()

    print("="*65)
    print("  All experiments complete.")
    print("  Open MLflow UI with:  mlflow ui --port 5000")
    print("  Then go to:           http://localhost:5000")
    print("="*65 + "\n")