from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mechanics import LOADING_FACTORS, STRAIN_GRID, build_dataset, ensure_data_dir


FEATURE_COLUMNS = [
    "youngs_modulus_gpa",
    "yield_strength_mpa",
    "poisson_ratio",
    "force_kn",
    "area_mm2",
    "constraint_factor",
    "equivalent_applied_stress_mpa",
]


def one_hot_loading(values: pd.Series) -> np.ndarray:
    return np.column_stack([(values == name).astype(float) for name in LOADING_FACTORS])


def design_matrix(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    numeric = frame[FEATURE_COLUMNS].to_numpy(dtype=float)
    loading = one_hot_loading(frame["loading_type"])
    interactions = np.column_stack(
        [
            frame["youngs_modulus_gpa"] * frame["poisson_ratio"],
            frame["yield_strength_mpa"] / frame["youngs_modulus_gpa"],
            frame["force_kn"] / frame["area_mm2"],
            frame["constraint_factor"] * frame["equivalent_applied_stress_mpa"],
        ]
    )
    names = (
        FEATURE_COLUMNS
        + [f"loading_{name.lower()}" for name in LOADING_FACTORS]
        + ["e_times_nu", "yield_to_modulus", "force_area_ratio", "constraint_stress"]
    )
    return np.column_stack([numeric, loading, interactions]), names


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float = 0.08) -> np.ndarray:
    x_aug = np.column_stack([np.ones(len(x)), x])
    penalty = np.eye(x_aug.shape[1]) * alpha
    penalty[0, 0] = 0.0
    return np.linalg.solve(x_aug.T @ x_aug + penalty, x_aug.T @ y)


def predict(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    x_aug = np.column_stack([np.ones(len(x)), x])
    return x_aug @ weights


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_path = ensure_data_dir() / "stress_strain_dataset.csv"
    if data_path.exists():
        data = pd.read_csv(data_path)
    else:
        data = build_dataset(rows=1800, seed=42)
        data.to_csv(data_path, index=False)

    stress_columns = [col for col in data.columns if col.startswith("stress_at_")]
    train = data.sample(frac=0.82, random_state=7)
    test = data.drop(train.index)

    x_train_raw, feature_names = design_matrix(train)
    x_test_raw, _ = design_matrix(test)
    y_train = train[stress_columns].to_numpy(dtype=float)
    y_test = test[stress_columns].to_numpy(dtype=float)

    x_mean = x_train_raw.mean(axis=0)
    x_std = x_train_raw.std(axis=0)
    x_std[x_std == 0.0] = 1.0
    y_mean = y_train.mean(axis=0)
    y_std = y_train.std(axis=0)
    y_std[y_std == 0.0] = 1.0

    x_train = (x_train_raw - x_mean) / x_std
    x_test = (x_test_raw - x_mean) / x_std
    y_train_scaled = (y_train - y_mean) / y_std

    weights = fit_ridge(x_train, y_train_scaled)
    y_pred = predict(x_test, weights) * y_std + y_mean

    mae = float(np.mean(np.abs(y_pred - y_test)))
    rmse = float(np.sqrt(np.mean((y_pred - y_test) ** 2)))
    ss_res = float(np.sum((y_test - y_pred) ** 2))
    ss_tot = float(np.sum((y_test - y_test.mean(axis=0)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot)

    model = {
        "model_type": "standardized_multioutput_ridge_regression",
        "feature_names": feature_names,
        "loading_types": list(LOADING_FACTORS),
        "strain_grid": [float(x) for x in STRAIN_GRID],
        "x_mean": x_mean.tolist(),
        "x_std": x_std.tolist(),
        "y_mean": y_mean.tolist(),
        "y_std": y_std.tolist(),
        "weights": weights.tolist(),
        "metrics": {"mae_mpa": mae, "rmse_mpa": rmse, "r2": r2, "test_samples": int(len(test))},
    }

    assets_dir = project_root / "assets"
    assets_dir.mkdir(exist_ok=True)
    model_path = assets_dir / "model.json"
    model_path.write_text(json.dumps(model, indent=2), encoding="utf-8")
    print(f"Saved model to {model_path}")
    print(f"MAE: {mae:.2f} MPa | RMSE: {rmse:.2f} MPa | R2: {r2:.4f}")


if __name__ == "__main__":
    main()
