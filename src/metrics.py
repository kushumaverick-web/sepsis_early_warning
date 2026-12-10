"""Official PhysioNet / CinC Challenge 2019 Utility Score and clinical lead-time metrics."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _patient_utility_weights(
    y_true: np.ndarray,
    dt_early: int = -12,
    dt_optimal: int = -6,
    dt_late: int = 3,
    max_u_tp: float = 1.0,
    min_u_fn: float = -2.0,
    u_fp: float = -0.05,
    u_tn: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-hour utility values `(u_pos, u_neg)` for predicting 1 vs 0 on one patient.

    Follows Reyna et al., *Early Prediction of Sepsis from Clinical Data: The PhysioNet /
    Computing in Cardiology Challenge 2019* (Critical Care Medicine, 2020).
    """
    n = len(y_true)
    pos_idx = np.where(y_true == 1)[0]
    u_pos = np.full(n, u_fp, dtype=np.float64)
    u_neg = np.full(n, u_tn, dtype=np.float64)

    if len(pos_idx) == 0:
        return u_pos, u_neg

    # In PhysioNet 2019, SepsisLabel turns 1 at t_sepsis - 6 (i.e. t_sepsis + dt_optimal)
    t_sepsis = int(pos_idx[0]) - dt_optimal
    t = np.arange(n, dtype=np.float64)
    rel = t - t_sepsis

    # Slope for early detection reward: dt_early (-12) -> u_fp (-0.05), dt_optimal (-6) -> +1.0
    m_1 = (max_u_tp - u_fp) / float(dt_optimal - dt_early)
    b_1 = max_u_tp - m_1 * dt_optimal

    # Slope for decaying detection reward: dt_optimal (-6) -> +1.0, dt_late (+3) -> 0.0
    m_2 = -max_u_tp / float(dt_late - dt_optimal)
    b_2 = -m_2 * dt_late

    # Slope for missed sepsis penalty: dt_optimal (-6) -> 0.0, dt_late (+3) -> -2.0
    m_3 = min_u_fn / float(dt_late - dt_optimal)
    b_3 = -m_3 * dt_optimal

    # Prediction == 1
    early_mask = (rel >= dt_early) & (rel <= dt_optimal)
    late_mask = (rel > dt_optimal) & (rel <= dt_late)
    post_mask = rel > dt_late

    u_pos[early_mask] = m_1 * rel[early_mask] + b_1
    u_pos[late_mask] = m_2 * rel[late_mask] + b_2
    u_pos[post_mask] = 0.0

    # Prediction == 0
    fn_mask = (rel >= dt_optimal) & (rel <= dt_late)
    u_neg[fn_mask] = m_3 * rel[fn_mask] + b_3

    return u_pos, u_neg


def compute_physionet_utility(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    patient_slices: List[Tuple[int, int]],
) -> float:
    """Compute the official normalized PhysioNet 2019 clinical utility score.

    Returns a scalar where `1.0` is an oracle optimal predictor and `0.0` is an all-zero
    inaction baseline (negative values indicate worse clinical utility than doing nothing).
    """
    observed_u = 0.0
    optimal_u = 0.0
    inaction_u = 0.0

    for start, end in patient_slices:
        yt = y_true[start:end]
        yp = y_pred[start:end]
        u_pos, u_neg = _patient_utility_weights(yt)

        observed_u += float(np.sum(np.where(yp == 1, u_pos, u_neg)))
        optimal_u += float(np.sum(np.maximum(u_pos, u_neg)))
        inaction_u += float(np.sum(u_neg))

    denom = optimal_u - inaction_u
    if abs(denom) < 1e-12:
        return 0.0
    return float((observed_u - inaction_u) / denom)


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    patient_slices: List[Tuple[int, int]],
    grid: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """Select the probability threshold maximizing PhysioNet 2019 Utility Score.

    Uses a clinically meaningful minimum probability floor (0.15) to avoid excessive
    low-probability bedside alarm fatigue while optimizing official clinical utility.
    """
    if grid is None:
        grid = np.linspace(0.15, 0.90, 76)

    # Precompute utility weights once per patient, then flatten for vectorized threshold sweep
    patient_weights = [_patient_utility_weights(y_true[s:e]) for s, e in patient_slices]
    all_u_pos = np.concatenate([up for up, _ in patient_weights])
    all_u_neg = np.concatenate([un for _, un in patient_weights])
    optimal_u = float(np.sum(np.maximum(all_u_pos, all_u_neg)))
    inaction_u = float(np.sum(all_u_neg))
    denom = max(optimal_u - inaction_u, 1e-12)

    best_thresh = 0.5
    best_util = -1e9

    for thr in grid:
        obs_u = float(np.sum(np.where(y_prob >= thr, all_u_pos, all_u_neg)))
        norm_u = (obs_u - inaction_u) / denom
        if norm_u > best_util:
            best_util = norm_u
            best_thresh = float(thr)

    return best_thresh, float(best_util)


def compute_lead_time_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    patient_slices: List[Tuple[int, int]],
) -> Dict[str, float]:
    """Compute patient-level early-warning recall, false alarm rate, and lead time (hours)."""
    n_sepsis = 0
    n_non_sepsis = 0
    detected_in_window = 0
    detected_before_onset = 0
    false_alarm_patients = 0
    lead_times: List[float] = []

    for start, end in patient_slices:
        yt = y_true[start:end]
        yp = y_pred[start:end]
        pos_idx = np.where(yt == 1)[0]
        pred_idx = np.where(yp == 1)[0]

        if len(pos_idx) > 0:
            n_sepsis += 1
            t_sepsis = int(pos_idx[0]) + 6  # Clinical onset hour (0-based)
            # First alert within clinically actionable window [t_sepsis - 12, t_sepsis + 3]
            valid_alerts = pred_idx[(pred_idx >= t_sepsis - 12) & (pred_idx <= t_sepsis + 3)]
            if len(valid_alerts) > 0:
                detected_in_window += 1
                first_alert = int(valid_alerts[0])
                lead = float(t_sepsis - first_alert)  # Positive = hours BEFORE clinical onset
                lead_times.append(lead)
                if lead > 0:
                    detected_before_onset += 1
        else:
            n_non_sepsis += 1
            if len(pred_idx) > 0:
                false_alarm_patients += 1

    return {
        "patient_sensitivity": detected_in_window / max(1, n_sepsis),
        "early_warning_sensitivity": detected_before_onset / max(1, n_sepsis),
        "false_alarm_patient_rate": false_alarm_patients / max(1, n_non_sepsis),
        "median_lead_time_hours": float(np.median(lead_times)) if lead_times else 0.0,
        "mean_lead_time_hours": float(np.mean(lead_times)) if lead_times else 0.0,
        "n_sepsis_patients": float(n_sepsis),
        "n_non_sepsis_patients": float(n_non_sepsis),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    patient_slices: List[Tuple[int, int]],
    threshold: float,
) -> Dict[str, float]:
    """Compute comprehensive hourly + patient-level + PhysioNet 2019 clinical metrics."""
    y_pred = (y_prob >= threshold).astype(np.int64)
    has_both = len(np.unique(y_true)) == 2

    auroc = float(roc_auc_score(y_true, y_prob)) if has_both else 0.0
    auprc = float(average_precision_score(y_true, y_prob)) if has_both else 0.0
    utility = compute_physionet_utility(y_true, y_pred, patient_slices)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / max(1, tn + fp))

    metrics: Dict[str, float] = {
        "threshold": float(threshold),
        "utility_score": utility,
        "auroc": auroc,
        "auprc": auprc,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": specificity,
    }
    metrics.update(compute_lead_time_metrics(y_true, y_pred, patient_slices))
    return metrics
