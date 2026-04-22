import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import yaml


def load_params():
    with open("params.yaml", "r") as f:
        return yaml.safe_load(f)


def load_and_split():
    params = load_params()
    p = params["data"]

    # Load the dataset — note the semicolon separator, not comma
    df = pd.read_csv("data/raw/winequality-red.csv", sep=";")

    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Target column: {p['target_column']}")
    print(f"Target range: {df[p['target_column']].min()} to {df[p['target_column']].max()}")
    print(f"Target distribution:\n{df[p['target_column']].value_counts().sort_index()}\n")

    # Separate features from target
    X = df.drop(columns=[p["target_column"]])
    y = df[p["target_column"]]

    feature_names = X.columns.tolist()

    # First split: hold out the test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=p["test_size"],
        random_state=p["random_seed"]
    )


    val_ratio = p["val_size"] / (1 - p["test_size"])

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_ratio,
        random_state=p["random_seed"]
    )

    print(f"Split sizes:")
    print(f"  Train: {len(X_train)} rows ({len(X_train)/len(df)*100:.0f}%)")
    print(f"  Val:   {len(X_val)} rows  ({len(X_val)/len(df)*100:.0f}%)")
    print(f"  Test:  {len(X_test)} rows  ({len(X_test)/len(df)*100:.0f}%)")


    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled   = scaler.transform(X_val)
    X_test_scaled  = scaler.transform(X_test)

    return (
        X_train_scaled,
        X_val_scaled,
        X_test_scaled,
        y_train.values,
        y_val.values,
        y_test.values,
        feature_names,
        scaler
    )


if __name__ == "__main__":
    load_and_split()

