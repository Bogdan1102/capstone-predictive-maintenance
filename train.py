"""Train the final model for the Predictive Maintenance capstone project.

Replicates the winning pipeline from notebook.ipynb:
  - load data/ai4i2020.csv, rename columns to snake_case
  - drop identifiers (udi, product_id) and leakage columns (twf/hdf/pwf/osf/rnf)
  - engineer temp_diff, power_kw, strain
  - train the tuned Random Forest (best params from RandomizedSearchCV)
  - save the fitted pipeline + operating threshold to model.bin

Usage:
    python train.py
"""

import pickle

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_PATH = "data/ai4i2020.csv"
OUTPUT_FILE = "model.bin"
OPERATING_THRESHOLD = 0.40  # selected on validation set (max-F1 fallback)
MODEL_VERSION = "1.0.0"

RENAME = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temperature",
    "Process temperature [K]": "process_temperature",
    "Rotational speed [rpm]": "rotational_speed",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
    "Machine failure": "machine_failure",
    "TWF": "twf",
    "HDF": "hdf",
    "PWF": "pwf",
    "OSF": "osf",
    "RNF": "rnf",
}
ID_COLS = ["udi", "product_id"]
LEAKAGE_COLS = ["twf", "hdf", "pwf", "osf", "rnf"]
TARGET = "machine_failure"


def load_and_prepare(path: str) -> pd.DataFrame:
    """Load the raw CSV and apply cleaning + feature engineering."""
    df = pd.read_csv(path).rename(columns=RENAME)
    df = df.drop(columns=ID_COLS + LEAKAGE_COLS)

    # Engineered features (identical to the notebook)
    df["temp_diff"] = df["process_temperature"] - df["air_temperature"]
    df["power_kw"] = (
        df["torque"] * df["rotational_speed"] * (2 * np.pi / 60) / 1000
    )
    df["strain"] = df["tool_wear"] * df["torque"]
    return df


def build_pipeline() -> Pipeline:
    """Final model: tuned Random Forest inside a preprocessing pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                [
                    "air_temperature", "process_temperature",
                    "rotational_speed", "torque", "tool_wear",
                    "temp_diff", "power_kw", "strain",
                ],
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["type"]),
        ]
    )
    model = RandomForestClassifier(
        n_estimators=500,
        max_features=0.5,
        max_depth=None,
        min_samples_leaf=1,
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=-1,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def main() -> None:
    df = load_and_prepare(DATA_PATH)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    print(f"Data: {X.shape[0]} rows, {X.shape[1]} features, {y.sum()} failures")

    pipeline = build_pipeline()
    pipeline.fit(X, y)

    # Sanity check: in-sample ranking quality (informational only)
    prob = pipeline.predict_proba(X)[:, 1]
    print(f"In-sample ROC-AUC: {roc_auc_score(y, prob):.4f}")

    with open(OUTPUT_FILE, "wb") as f_out:
        pickle.dump(
            {
                "pipeline": pipeline,
                "threshold": OPERATING_THRESHOLD,
                "model_version": MODEL_VERSION,
            },
            f_out,
        )
    print(f"Saved {OUTPUT_FILE} (threshold={OPERATING_THRESHOLD})")

    # Round-trip check: reload and predict on 3 training rows
    with open(OUTPUT_FILE, "rb") as f_in:
        loaded = pickle.load(f_in)
    print("Round-trip check:", loaded["pipeline"].predict_proba(X.head(3))[:, 1].round(4))


if __name__ == "__main__":
    main()