"""Physiologically grounded synthetic ICU data generator in exact PhysioNet 2019 .psv format.

Produces one pipe-separated `.psv` file per patient (`p000001.psv`, ...) with all 41
PhysioNet / CinC Challenge 2019 columns, realistic hourly vital-sign trajectories, sparse
laboratory sampling, non-sepsis clinical distractors, and multi-phenotype sepsis onset
trajectories labeled using the official 6-hour-early PhysioNet convention (`SepsisLabel = 1`
for `t >= t_sepsis - 6`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from config import ALL_COLUMNS, DEFAULT_SEED, SAMPLE_PSV_DIR


def _ar1_series(rng: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
    """Generate a zero-mean AR(1) autocorrelated process."""
    eps = rng.normal(0.0, sigma, size=n)
    out = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        out[t] = phi * out[t - 1] + eps[t]
    return out


def _sigmoid_ramp(t: np.ndarray, t_mid: float, steepness: float) -> np.ndarray:
    """Smooth progression curve from ~0 to ~1 centered at `t_mid`."""
    z = np.clip(steepness * (t - t_mid), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _generate_single_patient(
    rng: np.random.Generator,
    is_sepsis: bool,
    min_hours: int = 24,
    max_hours: int = 72,
) -> pd.DataFrame:
    """Simulate a single ICU patient stay with 40 clinical features + SepsisLabel."""
    n_hours = int(rng.integers(min_hours, max_hours + 1))
    hours = np.arange(n_hours, dtype=np.float64)

    # Demographics
    age = float(np.clip(rng.normal(63.0 if not is_sepsis else 67.5, 14.5), 18.0, 92.0))
    gender = float(rng.integers(0, 2))
    unit1 = float(rng.choice([0.0, 1.0], p=[0.45, 0.55]))
    unit2 = 1.0 - unit1
    hosp_adm_time = float(-np.round(rng.exponential(24.0), 2))
    iculos = np.arange(1, n_hours + 1, dtype=np.float64)

    # Patient-specific baseline vitals
    hr_base = rng.normal(78.0 + 0.08 * (age - 60.0), 9.5)
    o2_base = np.clip(rng.normal(97.6, 1.2), 93.0, 100.0)
    temp_base = rng.normal(36.85, 0.28)
    sbp_base = rng.normal(122.0 + 0.12 * (age - 60.0), 13.0)
    dbp_base = sbp_base * rng.uniform(0.50, 0.60)
    resp_base = rng.normal(16.8, 2.2)
    etco2_base = rng.normal(36.0, 3.0)

    # Circadian modulation + AR(1) stochastic dynamics
    phase = rng.uniform(0.0, 2.0 * np.pi)
    circ = np.sin(2.0 * np.pi * hours / 24.0 + phase)

    hr = hr_base + 3.0 * circ + _ar1_series(rng, n_hours, 0.78, 3.2)
    o2 = o2_base + 0.3 * circ + _ar1_series(rng, n_hours, 0.72, 0.65)
    temp = temp_base + 0.22 * circ + _ar1_series(rng, n_hours, 0.85, 0.14)
    sbp = sbp_base + 4.0 * circ + _ar1_series(rng, n_hours, 0.78, 4.8)
    dbp = dbp_base + 2.0 * circ + _ar1_series(rng, n_hours, 0.76, 3.0)
    resp = resp_base + 0.8 * circ + _ar1_series(rng, n_hours, 0.74, 1.15)
    etco2 = etco2_base + _ar1_series(rng, n_hours, 0.75, 1.4)

    # Patient-specific baseline labs
    lactate = np.clip(rng.normal(1.25, 0.35), 0.5, 2.5) + _ar1_series(rng, n_hours, 0.85, 0.12)
    wbc = np.clip(rng.normal(8.8, 2.2), 4.0, 14.0) + _ar1_series(rng, n_hours, 0.88, 0.45)
    creatinine = np.clip(rng.normal(0.95, 0.28), 0.5, 2.0) + _ar1_series(rng, n_hours, 0.90, 0.05)
    platelets = np.clip(rng.normal(230.0, 52.0), 110.0, 400.0) + _ar1_series(rng, n_hours, 0.90, 6.0)
    bili_total = np.clip(rng.normal(0.70, 0.25), 0.2, 1.6) + _ar1_series(rng, n_hours, 0.90, 0.05)
    bili_direct = bili_total * rng.uniform(0.25, 0.40)
    bun = np.clip(rng.normal(16.0, 5.0), 6.0, 32.0) + _ar1_series(rng, n_hours, 0.90, 0.8)
    ph = np.clip(rng.normal(7.40, 0.03), 7.32, 7.47) + _ar1_series(rng, n_hours, 0.85, 0.01)
    base_excess = (ph - 7.40) * 55.0 + _ar1_series(rng, n_hours, 0.80, 0.6)
    hco3 = 24.0 + 0.6 * base_excess + _ar1_series(rng, n_hours, 0.85, 0.5)
    fio2 = np.clip(rng.normal(0.38, 0.08), 0.21, 0.65) + _ar1_series(rng, n_hours, 0.82, 0.02)
    paco2 = np.clip(rng.normal(39.0, 4.0), 28.0, 52.0) + _ar1_series(rng, n_hours, 0.82, 1.1)
    sao2 = np.clip(o2 - rng.uniform(0.0, 1.2), 80.0, 100.0)
    ast = np.clip(rng.normal(30.0, 12.0), 10.0, 90.0) + _ar1_series(rng, n_hours, 0.90, 2.0)
    alkphos = np.clip(rng.normal(82.0, 22.0), 35.0, 160.0) + _ar1_series(rng, n_hours, 0.90, 2.5)
    calcium = np.clip(rng.normal(8.7, 0.45), 7.2, 10.2) + _ar1_series(rng, n_hours, 0.85, 0.1)
    chloride = np.clip(rng.normal(104.0, 3.5), 95.0, 114.0) + _ar1_series(rng, n_hours, 0.85, 0.7)
    glucose = np.clip(rng.normal(118.0, 22.0), 75.0, 210.0) + _ar1_series(rng, n_hours, 0.80, 7.0)
    magnesium = np.clip(rng.normal(2.0, 0.22), 1.4, 2.7) + _ar1_series(rng, n_hours, 0.85, 0.05)
    phosphate = np.clip(rng.normal(3.4, 0.55), 2.0, 5.2) + _ar1_series(rng, n_hours, 0.85, 0.12)
    potassium = np.clip(rng.normal(4.1, 0.35), 3.1, 5.2) + _ar1_series(rng, n_hours, 0.85, 0.1)
    troponin = np.clip(rng.exponential(0.03), 0.01, 0.25) + np.abs(_ar1_series(rng, n_hours, 0.80, 0.005))
    hct = np.clip(rng.normal(33.5, 4.0), 23.0, 46.0) + _ar1_series(rng, n_hours, 0.90, 0.4)
    hgb = hct / 3.0 + rng.normal(0.0, 0.15, size=n_hours)
    ptt = np.clip(rng.normal(31.5, 4.5), 22.0, 50.0) + _ar1_series(rng, n_hours, 0.88, 0.8)
    fibrinogen = np.clip(rng.normal(320.0, 65.0), 150.0, 550.0) + _ar1_series(rng, n_hours, 0.88, 8.0)

    sepsis_label = np.zeros(n_hours, dtype=np.int64)

    if is_sepsis:
        # Clinical sepsis onset happens with at least 14h of prior ICU data and at least 2h after onset
        t_sepsis = int(rng.integers(max(14, int(n_hours * 0.42)), max(15, n_hours - 2)))
        # PhysioNet 2019 convention: label=1 starting 6 hours before clinical onset
        label_start = max(0, t_sepsis - 6)
        sepsis_label[label_start:] = 1

        # Subclinical physiological deterioration begins ~10-14h before t_sepsis
        prodrome_mid = t_sepsis - rng.uniform(5.5, 8.5)
        steepness = rng.uniform(0.32, 0.55)
        prog = _sigmoid_ramp(hours, prodrome_mid, steepness)
        late_prog = _sigmoid_ramp(hours, t_sepsis - 2.0, steepness * 1.1)

        # Phenotype weighting so sepsis cases are clinically diverse (including subtle presentations)
        phenotype = rng.choice(["hyperdynamic", "hypotensive", "respiratory", "metabolic", "subtle"])
        severity = rng.uniform(0.50, 1.15) if phenotype != "subtle" else rng.uniform(0.38, 0.72)

        w_hemo = 1.25 if phenotype == "hypotensive" else 0.85
        w_resp = 1.25 if phenotype == "respiratory" else 0.85
        w_meta = 1.25 if phenotype == "metabolic" else 0.85
        w_infl = 1.20 if phenotype == "hyperdynamic" else 0.80

        # Progressive cardiovascular & autonomic deterioration
        hr += severity * w_infl * rng.uniform(11.0, 24.0) * prog
        sbp -= severity * w_hemo * rng.uniform(10.0, 24.0) * prog
        dbp -= severity * w_hemo * rng.uniform(6.0, 13.0) * prog

        # Fever (75%) or hypothermia (25% — classic elderly/severe sepsis presentation)
        if rng.random() < 0.75:
            temp += severity * w_infl * rng.uniform(0.6, 1.5) * prog
        else:
            temp -= severity * rng.uniform(0.5, 1.2) * prog

        # Respiratory compensation & hypoxemia
        resp += severity * w_resp * rng.uniform(3.5, 8.5) * prog
        o2 -= severity * w_resp * rng.uniform(1.5, 4.5) * prog
        fio2 += severity * w_resp * rng.uniform(0.08, 0.24) * late_prog
        etco2 -= severity * w_resp * rng.uniform(2.0, 5.0) * prog

        # Organ dysfunction & inflammatory biomarkers
        lactate += severity * w_meta * rng.uniform(0.8, 2.6) * prog
        if rng.random() < 0.82:
            wbc += severity * w_infl * rng.uniform(2.8, 7.5) * prog
        else:
            wbc -= severity * rng.uniform(2.0, 4.2) * prog  # leukopenia
        creatinine += severity * w_meta * rng.uniform(0.25, 0.95) * late_prog
        bun += severity * w_meta * rng.uniform(5.0, 15.0) * late_prog
        platelets -= severity * rng.uniform(28.0, 75.0) * late_prog
        bili_total += severity * rng.uniform(0.3, 1.2) * late_prog
        bili_direct = bili_total * rng.uniform(0.35, 0.55)
        ph -= severity * w_meta * rng.uniform(0.03, 0.09) * late_prog
        base_excess -= severity * w_meta * rng.uniform(2.0, 5.5) * late_prog
        hco3 -= severity * w_meta * rng.uniform(1.5, 4.5) * late_prog
        glucose += severity * rng.uniform(18.0, 55.0) * prog
        ptt += severity * rng.uniform(2.5, 9.0) * late_prog
    else:
        # Realistic non-sepsis ICU acuity & sepsis mimics (~55% of non-sepsis ICU patients)
        if rng.random() < 0.55:
            t_evt = rng.uniform(8.0, max(9.0, n_hours - 6.0))
            width = rng.uniform(3.0, 7.5)
            bump = np.exp(-0.5 * ((hours - t_evt) / width) ** 2)
            event_type = rng.choice(["postop_sirs", "pain_tachy", "cardiogenic_dip", "copd_resp", "chronic_aki"])
            if event_type == "postop_sirs":
                temp += rng.uniform(0.7, 1.5) * bump
                hr += rng.uniform(10.0, 20.0) * bump
                wbc += rng.uniform(2.5, 5.5) * bump
                resp += rng.uniform(2.0, 5.0) * bump
            elif event_type == "pain_tachy":
                hr += rng.uniform(14.0, 26.0) * bump
                sbp += rng.uniform(6.0, 16.0) * bump
                resp += rng.uniform(3.0, 6.5) * bump
            elif event_type == "cardiogenic_dip":
                sbp -= rng.uniform(12.0, 24.0) * bump
                dbp -= rng.uniform(6.0, 12.0) * bump
                hr += rng.uniform(8.0, 18.0) * bump
                lactate += rng.uniform(0.6, 1.6) * bump
            elif event_type == "copd_resp":
                resp += rng.uniform(5.0, 10.0) * bump
                o2 -= rng.uniform(2.0, 5.0) * bump
                hr += rng.uniform(6.0, 14.0) * bump
            else:
                creatinine += rng.uniform(0.4, 1.1) * bump
                bun += rng.uniform(6.0, 16.0) * bump
                lactate += rng.uniform(0.4, 1.1) * bump

    # Enforce physiological bounds and derive consistent MAP
    hr = np.clip(hr, 38.0, 185.0)
    o2 = np.clip(o2, 72.0, 100.0)
    temp = np.clip(temp, 34.2, 41.2)
    sbp = np.clip(sbp, 58.0, 215.0)
    dbp = np.clip(dbp, 30.0, np.minimum(sbp - 14.0, 130.0))
    map_val = np.clip((sbp + 2.0 * dbp) / 3.0 + rng.normal(0.0, 1.5, size=n_hours), 40.0, 155.0)
    resp = np.clip(resp, 8.0, 48.0)
    etco2 = np.clip(etco2, 18.0, 60.0)
    lactate = np.clip(lactate, 0.3, 14.0)
    wbc = np.clip(wbc, 1.2, 38.0)
    creatinine = np.clip(creatinine, 0.3, 8.5)
    platelets = np.clip(platelets, 25.0, 600.0)
    bili_total = np.clip(bili_total, 0.1, 12.0)
    bili_direct = np.clip(bili_direct, 0.05, bili_total)
    bun = np.clip(bun, 4.0, 110.0)
    ph = np.clip(ph, 7.05, 7.58)
    fio2 = np.clip(fio2, 0.21, 1.0)
    glucose = np.clip(glucose, 45.0, 420.0)
    sao2 = np.clip(o2 - rng.uniform(0.0, 1.0), 72.0, 100.0)

    data: Dict[str, np.ndarray] = {
        "HR": np.round(hr, 1),
        "O2Sat": np.round(o2, 1),
        "Temp": np.round(temp, 2),
        "SBP": np.round(sbp, 1),
        "MAP": np.round(map_val, 1),
        "DBP": np.round(dbp, 1),
        "Resp": np.round(resp, 1),
        "EtCO2": np.round(etco2, 1),
        "BaseExcess": np.round(base_excess, 1),
        "HCO3": np.round(hco3, 1),
        "FiO2": np.round(fio2, 2),
        "pH": np.round(ph, 2),
        "PaCO2": np.round(paco2, 1),
        "SaO2": np.round(sao2, 1),
        "AST": np.round(ast, 1),
        "BUN": np.round(bun, 1),
        "Alkalinephos": np.round(alkphos, 1),
        "Calcium": np.round(calcium, 2),
        "Chloride": np.round(chloride, 1),
        "Creatinine": np.round(creatinine, 2),
        "Bilirubin_direct": np.round(bili_direct, 2),
        "Glucose": np.round(glucose, 1),
        "Lactate": np.round(lactate, 2),
        "Magnesium": np.round(magnesium, 2),
        "Phosphate": np.round(phosphate, 2),
        "Potassium": np.round(potassium, 2),
        "Bilirubin_total": np.round(bili_total, 2),
        "TroponinI": np.round(troponin, 3),
        "Hct": np.round(hct, 1),
        "Hgb": np.round(hgb, 1),
        "PTT": np.round(ptt, 1),
        "WBC": np.round(wbc, 2),
        "Fibrinogen": np.round(fibrinogen, 1),
        "Platelets": np.round(platelets, 1),
        "Age": np.full(n_hours, np.round(age, 2)),
        "Gender": np.full(n_hours, gender),
        "Unit1": np.full(n_hours, unit1),
        "Unit2": np.full(n_hours, unit2),
        "HospAdmTime": np.full(n_hours, hosp_adm_time),
        "ICULOS": iculos,
        "SepsisLabel": sepsis_label,
    }

    df = pd.DataFrame(data)[ALL_COLUMNS]

    # Apply realistic ICU measurement sparsity (matching PhysioNet missingness patterns)
    # Continuous bedside vitals: observed ~88-96% of hours
    vital_obs_prob = {
        "HR": 0.95,
        "O2Sat": 0.92,
        "SBP": 0.88,
        "MAP": 0.90,
        "DBP": 0.85,
        "Resp": 0.90,
        "Temp": 0.36,
        "EtCO2": 0.14,
    }
    for col, p_obs in vital_obs_prob.items():
        mask = rng.random(n_hours) > p_obs
        # Ensure first hour usually has baseline HR/MAP/O2Sat/Resp
        if col in ("HR", "MAP", "O2Sat", "Resp"):
            mask[0] = False
        df.loc[mask, col] = np.nan

    # Lab panels: drawn on periodic clinical schedules (e.g., admission + every 6-12h)
    cbc_cadence = int(rng.integers(6, 13))
    bmp_cadence = int(rng.integers(6, 11))
    abg_cadence = int(rng.integers(5, 11))
    lft_cadence = int(rng.integers(10, 19))

    cbc_mask = np.ones(n_hours, dtype=bool)
    cbc_mask[np.arange(0, n_hours, cbc_cadence)] = False
    for col in ["WBC", "Platelets", "Hct", "Hgb"]:
        df.loc[cbc_mask, col] = np.nan

    bmp_mask = np.ones(n_hours, dtype=bool)
    bmp_mask[np.arange(0, n_hours, bmp_cadence)] = False
    for col in ["BUN", "Creatinine", "Glucose", "Potassium", "Chloride", "Calcium", "Magnesium", "Phosphate", "HCO3"]:
        df.loc[bmp_mask, col] = np.nan

    abg_mask = np.ones(n_hours, dtype=bool)
    abg_hours = np.arange(0, n_hours, abg_cadence)
    abg_mask[abg_hours] = False
    # Occasional extra unscheduled ABG draw whenever vitals look unstable (independent of label)
    unstable_hours = np.where((hr > 110.0) | (map_val < 65.0) | (resp > 24.0))[0]
    if len(unstable_hours) > 0:
        extra_draws = rng.choice(unstable_hours, size=min(2, len(unstable_hours)), replace=False)
        abg_mask[extra_draws] = False
    for col in ["Lactate", "pH", "BaseExcess", "PaCO2", "SaO2", "FiO2"]:
        df.loc[abg_mask, col] = np.nan

    lft_mask = np.ones(n_hours, dtype=bool)
    lft_mask[np.arange(0, n_hours, lft_cadence)] = False
    for col in ["Bilirubin_total", "Bilirubin_direct", "AST", "Alkalinephos", "PTT", "Fibrinogen", "TroponinI"]:
        df.loc[lft_mask, col] = np.nan

    return df


def generate_synthetic_cohort(
    output_dir: Optional[Path] = None,
    n_patients: int = 320,
    sepsis_prevalence: float = 0.16,
    seed: int = DEFAULT_SEED,
    overwrite: bool = False,
) -> Path:
    """Generate a directory of PhysioNet-2019-formatted `.psv` patient files.

    Args:
        output_dir: Destination folder for `pXXXXXX.psv` files.
        n_patients: Total number of ICU patient stays to generate.
        sepsis_prevalence: Fraction of patients who develop sepsis.
        seed: Random seed for reproducibility.
        overwrite: If True, regenerate existing files; otherwise reuse if non-empty.

    Returns:
        Path to the directory containing `.psv` files.
    """
    out_path = Path(output_dir) if output_dir is not None else SAMPLE_PSV_DIR
    out_path.mkdir(parents=True, exist_ok=True)

    existing = sorted(out_path.glob("*.psv"))
    if existing and not overwrite:
        return out_path

    for old_file in existing:
        old_file.unlink()

    rng = np.random.default_rng(seed)
    n_sepsis = max(4, int(round(n_patients * sepsis_prevalence)))
    flags = np.array([True] * n_sepsis + [False] * (n_patients - n_sepsis))
    rng.shuffle(flags)

    for idx, is_sepsis in enumerate(flags, start=1):
        patient_df = _generate_single_patient(rng, is_sepsis=bool(is_sepsis))
        file_path = out_path / f"p{idx:06d}.psv"
        patient_df.to_csv(file_path, sep="|", index=False, na_rep="NaN")

    return out_path


if __name__ == "__main__":
    dest = generate_synthetic_cohort(overwrite=True)
    files = list(dest.glob("*.psv"))
    print(f"Generated {len(files)} PhysioNet-format .psv files in {dest}")
