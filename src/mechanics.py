from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


STRAIN_GRID = np.linspace(0.0, 0.08, 81)

LOADING_FACTORS = {
    "Tensile": 1.00,
    "Compression": 0.94,
    "Bending": 1.18,
    "Torsion": 0.72,
}


@dataclass(frozen=True)
class MaterialLoadCase:
    youngs_modulus_gpa: float
    yield_strength_mpa: float
    poisson_ratio: float
    force_kn: float
    area_mm2: float
    constraint_factor: float
    loading_type: str


def equivalent_applied_stress(case: MaterialLoadCase) -> float:
    load_factor = LOADING_FACTORS[case.loading_type]
    nominal_stress = case.force_kn * 1000.0 / case.area_mm2
    return nominal_stress * case.constraint_factor * load_factor


def reference_stress_curve(case: MaterialLoadCase, strain_grid: np.ndarray = STRAIN_GRID) -> np.ndarray:
    elastic_modulus_mpa = case.youngs_modulus_gpa * 1000.0
    yield_strain = case.yield_strength_mpa / elastic_modulus_mpa
    load_stress = equivalent_applied_stress(case)
    max_stress = max(case.yield_strength_mpa * 0.45, load_stress)

    elastic = elastic_modulus_mpa * strain_grid
    plastic_strain = np.maximum(strain_grid - yield_strain, 0.0)
    hardening_exponent = 0.32 + (0.35 - case.poisson_ratio) * 0.6
    hardening = case.yield_strength_mpa + 820.0 * np.power(plastic_strain, hardening_exponent)
    raw_curve = np.where(strain_grid <= yield_strain, elastic, hardening)

    utilization = np.clip(max_stress / case.yield_strength_mpa, 0.35, 2.8)
    nonlinear_boost = 1.0 + 0.08 * (case.constraint_factor - 1.0) + 0.05 * (utilization - 1.0)
    stress = raw_curve * nonlinear_boost

    failure_softening_start = 0.055 + 0.018 * np.clip(1.0 - utilization / 2.8, 0.0, 1.0)
    softening = np.where(
        strain_grid > failure_softening_start,
        1.0 - 0.18 * (strain_grid - failure_softening_start) / (strain_grid[-1] - failure_softening_start),
        1.0,
    )
    return np.maximum(stress * softening, 0.0)


def random_case(rng: np.random.Generator) -> MaterialLoadCase:
    loading_type = rng.choice(list(LOADING_FACTORS))
    return MaterialLoadCase(
        youngs_modulus_gpa=float(rng.uniform(68.0, 215.0)),
        yield_strength_mpa=float(rng.uniform(160.0, 950.0)),
        poisson_ratio=float(rng.uniform(0.24, 0.36)),
        force_kn=float(rng.uniform(5.0, 120.0)),
        area_mm2=float(rng.uniform(80.0, 1200.0)),
        constraint_factor=float(rng.uniform(0.75, 1.45)),
        loading_type=str(loading_type),
    )


def build_dataset(rows: int = 1800, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []
    for _ in range(rows):
        case = random_case(rng)
        curve = reference_stress_curve(case)
        noise = rng.normal(0.0, np.maximum(curve * 0.015, 1.5))
        noisy_curve = np.maximum(curve + noise, 0.0)
        record = case.__dict__.copy()
        record["equivalent_applied_stress_mpa"] = equivalent_applied_stress(case)
        for strain, stress in zip(STRAIN_GRID, noisy_curve):
            record[f"stress_at_{strain:.3f}"] = float(stress)
        records.append(record)
    return pd.DataFrame.from_records(records)


def ensure_data_dir() -> Path:
    data_dir = Path(__file__).resolve().parents[1] / "data"
    data_dir.mkdir(exist_ok=True)
    return data_dir
