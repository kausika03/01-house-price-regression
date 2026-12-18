from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["GrLivArea", "BedroomAbvGr", "FullBath"]
TARGET = "SalePrice"


def generate_synthetic_housing_data(n_samples: int = 1460, random_state: int = 42) -> pd.DataFrame:
    """Generate realistic synthetic housing data matching Ames/Kaggle schema."""
    rng = np.random.default_rng(random_state)
    sqft = rng.normal(1515, 500, n_samples).clip(500, 4500).round(0)
    bedrooms = rng.integers(1, 6, n_samples)
    bathrooms = rng.integers(1, 4, n_samples)
    noise = rng.normal(0, 22000, n_samples)
    price = (45000 + 105 * sqft + 8500 * bedrooms + 18000 * bathrooms + noise).clip(35000, 750000).round(0)
    return pd.DataFrame({
        "GrLivArea": sqft,
        "BedroomAbvGr": bedrooms,
        "FullBath": bathrooms,
        "SalePrice": price,
    })


def train_and_save(
    data_path: Path | None = None,
    artifact_path: Path = Path(__file__).resolve().parent.parent / "artifacts" / "house_price_model.joblib",
) -> Tuple[Pipeline, Dict[str, float]]:
    """Train LinearRegression pipeline and persist artifact."""
    if data_path and data_path.exists():
        df = pd.read_csv(data_path)
    else:
        df = generate_synthetic_housing_data()

    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ])
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    metrics = {
        "r2": float(r2_score(y_test, preds)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
        "mae": float(mean_absolute_error(y_test, preds)),
    }

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "metrics": metrics, "features": FEATURES}, artifact_path)
    return pipeline, metrics


def load_artifact(
    artifact_path: Path = Path(__file__).resolve().parent.parent / "artifacts" / "house_price_model.joblib",
) -> dict | None:
    if artifact_path.exists():
        return joblib.load(artifact_path)
    return None


def predict_price(sqft: float, bedrooms: int, bathrooms: int, artifact: dict | None = None) -> float:
    if artifact is None:
        artifact = load_artifact()
    if artifact is None:
        pipeline, _ = train_and_save()
    else:
        pipeline = artifact["pipeline"]
    X = pd.DataFrame([[sqft, bedrooms, bathrooms]], columns=FEATURES)
    return float(pipeline.predict(X)[0])


if __name__ == "__main__":
    _, m = train_and_save()
    print(f"House Price Model -> R2: {m['r2']:.4f} ({m['r2']*100:.2f}%), RMSE: ${m['rmse']:,.2f}, MAE: ${m['mae']:,.2f}")
