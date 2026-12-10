"""Data loader for PhysioNet / CinC Challenge 2019 `.psv` patient directories.

Works seamlessly with official PhysioNet `training_setA` / `training_setB` folders
as well as the synthetic `.psv` generator. Enforces strict patient-level stratified
train/validation/test splitting so hours from the same ICU stay never leak across splits.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import ALL_COLUMNS, DEFAULT_SEED, FEATURE_COLS, LABEL_COL, SAMPLE_PSV_DIR
from src.synthetic_data import generate_synthetic_cohort


@dataclass
class PatientRecord:
    """In-memory representation of a single ICU patient's hourly time series."""

    patient_id: str
    df: pd.DataFrame
    has_sepsis: bool
    first_positive_hour: Optional[int]  # 0-based row index where SepsisLabel first == 1
    onset_hour: Optional[int]           # Clinical onset t_sepsis (= first_positive_hour + 6)
    source_path: Optional[Path] = None

    @property
    def n_hours(self) -> int:
        return len(self.df)


def load_patient_psv(file_path: Path) -> PatientRecord:
    """Load a single PhysioNet `.psv` file into a validated `PatientRecord`."""
    df = pd.read_csv(file_path, sep="|", na_values=["NaN", "nan", ""])

    # Ensure all expected feature columns exist (fill missing columns with NaN for robustness)
    missing_cols = [col for col in FEATURE_COLS if col not in df.columns]
    for col in missing_cols:
        df[col] = np.nan

    if LABEL_COL not in df.columns:
        df[LABEL_COL] = 0

    df = df[ALL_COLUMNS].copy()
    for col in FEATURE_COLS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if not pd.api.types.is_numeric_dtype(df[LABEL_COL]):
        df[LABEL_COL] = pd.to_numeric(df[LABEL_COL], errors="coerce")
    df[LABEL_COL] = df[LABEL_COL].fillna(0).astype(int)

    # Guarantee ICULOS is populated
    if df["ICULOS"].isna().all():
        df["ICULOS"] = np.arange(1, len(df) + 1, dtype=float)
    else:
        df["ICULOS"] = df["ICULOS"].ffill().bfill()

    pos_indices = np.where(df[LABEL_COL].to_numpy() == 1)[0]
    has_sepsis = len(pos_indices) > 0
    first_pos = int(pos_indices[0]) if has_sepsis else None
    onset_hour = int(first_pos + 6) if first_pos is not None else None

    return PatientRecord(
        patient_id=file_path.stem,
        df=df,
        has_sepsis=has_sepsis,
        first_positive_hour=first_pos,
        onset_hour=onset_hour,
        source_path=file_path,
    )


def load_psv_directory(
    data_dirs: Optional[Sequence[Path] | Path] = None,
    max_patients: Optional[int] = None,
    auto_generate_synthetic: bool = True,
    synthetic_n_patients: int = 320,
    seed: int = DEFAULT_SEED,
) -> List[PatientRecord]:
    """Load `.psv` files from one or more directories (e.g. PhysioNet setA + setB).

    If `data_dirs` is None or empty and `auto_generate_synthetic=True`, automatically
    generates a realistic synthetic PhysioNet cohort in `data/sample_psv/`.
    """
    if data_dirs is None:
        dirs = [SAMPLE_PSV_DIR]
    elif isinstance(data_dirs, (str, Path)):
        dirs = [Path(data_dirs)]
    else:
        dirs = [Path(d) for d in data_dirs]

    psv_files: List[Path] = []
    for d in dirs:
        if d.exists():
            psv_files.extend(sorted(d.rglob("*.psv")))

    if not psv_files and auto_generate_synthetic:
        gen_dir = generate_synthetic_cohort(
            output_dir=dirs[0],
            n_patients=synthetic_n_patients,
            seed=seed,
            overwrite=False,
        )
        psv_files = sorted(gen_dir.glob("*.psv"))

    if not psv_files:
        raise FileNotFoundError(
            f"No .psv files found in {[str(d) for d in dirs]}. "
            "Place PhysioNet 2019 .psv files there or enable synthetic generation."
        )

    if max_patients is not None and len(psv_files) > max_patients:
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(len(psv_files), size=max_patients, replace=False))
        psv_files = [psv_files[i] for i in indices]

    if len(psv_files) >= 200:
        workers = min(12, max(4, (os.cpu_count() or 4)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            patients = list(pool.map(load_patient_psv, psv_files, chunksize=64))
    else:
        patients = [load_patient_psv(p) for p in psv_files]
    return patients


def split_patients(
    patients: List[PatientRecord],
    val_size: float = 0.15,
    test_size: float = 0.20,
    seed: int = DEFAULT_SEED,
) -> Tuple[List[PatientRecord], List[PatientRecord], List[PatientRecord]]:
    """Patient-level stratified train / validation / test split (zero leakage)."""
    labels = np.array([1 if p.has_sepsis else 0 for p in patients])
    indices = np.arange(len(patients))

    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        stratify=labels,
        random_state=seed,
    )

    val_fraction_of_remaining = val_size / (1.0 - test_size)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_fraction_of_remaining,
        stratify=labels[train_val_idx],
        random_state=seed,
    )

    train_patients = [patients[i] for i in train_idx]
    val_patients = [patients[i] for i in val_idx]
    test_patients = [patients[i] for i in test_idx]
    return train_patients, val_patients, test_patients


def cohort_summary(patients: List[PatientRecord]) -> Dict[str, float]:
    """Compute descriptive summary statistics for a patient cohort."""
    n_patients = len(patients)
    n_sepsis = sum(1 for p in patients if p.has_sepsis)
    total_hours = sum(p.n_hours for p in patients)
    positive_hours = sum(int(p.df[LABEL_COL].sum()) for p in patients)
    return {
        "n_patients": n_patients,
        "n_sepsis_patients": n_sepsis,
        "sepsis_patient_rate": n_sepsis / max(1, n_patients),
        "total_patient_hours": total_hours,
        "positive_hours": positive_hours,
        "positive_hour_rate": positive_hours / max(1, total_hours),
        "mean_los_hours": total_hours / max(1, n_patients),
    }
