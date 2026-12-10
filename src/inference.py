"""Unified ICU inference engine combining XGBoost, LSTM, GRU, Ensemble, and TreeSHAP."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from config import ARTIFACTS_DIR, CLINICAL_RANGES, FEATURE_COLS, LABEL_COL
from src.models.ensemble import SepsisEnsemble
from src.models.rnn_models import RNNSepsisModel
from src.models.xgb_model import XGBSepsisModel
from src.preprocessing import SepsisPreprocessor, compute_clinical_scores


@dataclass
class PatientScoringResult:
    """Complete hourly prediction, clinical score, alert, and explanation payload."""

    patient_id: str
    hours: np.ndarray
    probs: Dict[str, np.ndarray]          # Raw hourly probabilities per model
    active_prob: np.ndarray               # Active selected model probability (after optional smoothing)
    alerts: np.ndarray                    # Binary alert vector (0/1)
    threshold: float
    risk_tiers: List[str]                 # Per-hour: LOW / WATCH / HIGH / CRITICAL
    clinical_scores: pd.DataFrame         # ShockIndex, SIRS, qSOFA, NEWS2, SOFA_proxy
    imputed_df: pd.DataFrame              # Causally forward-filled vitals/labs
    shap_explanations: List[List[Tuple[str, float, float]]]  # Top XGBoost TreeSHAP drivers per hour
    first_alert_hour: Optional[int]       # 0-based index of first alert
    first_positive_hour: Optional[int]    # 0-based index where SepsisLabel first == 1
    onset_hour: Optional[int]             # Clinical onset t_sepsis (= first_positive_hour + 6)
    lead_time_hours: Optional[float]      # onset_hour - first_alert_hour (positive = advance warning)


def _apply_causal_smoothing(probs: np.ndarray, window: int) -> np.ndarray:
    """Apply causal trailing moving average to dampen single-hour vital noise."""
    if window <= 1:
        return probs.copy()
    return pd.Series(probs).rolling(window=window, min_periods=1).mean().to_numpy(dtype=np.float32)


def _apply_sustained_alert_rule(probs: np.ndarray, threshold: float, sustain_hours: int) -> np.ndarray:
    """Trigger alert only when risk stays >= threshold for `sustain_hours` consecutive hours."""
    raw = (probs >= threshold).astype(np.int64)
    if sustain_hours <= 1:
        return raw
    alerts = np.zeros_like(raw)
    streak = 0
    for i, flag in enumerate(raw):
        if flag == 1:
            streak += 1
        else:
            streak = 0
        if streak >= sustain_hours:
            alerts[i] = 1
    return alerts


def classify_risk_tier(prob: float, threshold: float) -> str:
    """Map continuous probability to clinical bedside triage tier."""
    if prob >= min(0.95, max(threshold * 1.45, threshold + 0.18)):
        return "CRITICAL"
    if prob >= threshold:
        return "HIGH"
    if prob >= threshold * 0.65:
        return "WATCH"
    return "LOW"


def summarize_vital_anomalies(row: pd.Series) -> List[Dict[str, str]]:
    """Identify out-of-range bedside vitals and labs at a given ICU hour."""
    anomalies: List[Dict[str, str]] = []
    for col, (low, high, unit) in CLINICAL_RANGES.items():
        if col not in row or pd.isna(row[col]):
            continue
        val = float(row[col])
        if val < low:
            anomalies.append(
                {
                    "signal": col,
                    "value": f"{val:.2f} {unit}".strip(),
                    "status": "LOW",
                    "range": f"{low:g}–{high:g} {unit}".strip(),
                }
            )
        elif val > high:
            anomalies.append(
                {
                    "signal": col,
                    "value": f"{val:.2f} {unit}".strip(),
                    "status": "HIGH",
                    "range": f"{low:g}–{high:g} {unit}".strip(),
                }
            )
    return anomalies


class SepsisInferenceEngine:
    """Loads trained models & preprocessor and scores ICU patient stays online or offline."""

    def __init__(
        self,
        preprocessor: SepsisPreprocessor,
        xgb_model: XGBSepsisModel,
        lstm_model: RNNSepsisModel,
        gru_model: RNNSepsisModel,
        ensemble: SepsisEnsemble,
        thresholds: Dict[str, float],
        evaluation_report: Dict,
    ) -> None:
        self.preprocessor = preprocessor
        self.xgb_model = xgb_model
        self.lstm_model = lstm_model
        self.gru_model = gru_model
        self.ensemble = ensemble
        self.thresholds = thresholds
        self.evaluation_report = evaluation_report

    @classmethod
    def load(cls, artifacts_dir: Path = ARTIFACTS_DIR) -> "SepsisInferenceEngine":
        artifacts_dir = Path(artifacts_dir)
        preprocessor: SepsisPreprocessor = joblib.load(artifacts_dir / "preprocessor.joblib")
        xgb_model = XGBSepsisModel.load(artifacts_dir / "xgb_model.joblib")
        lstm_model = RNNSepsisModel.load(artifacts_dir / "lstm_model.pt")
        gru_model = RNNSepsisModel.load(artifacts_dir / "gru_model.pt")
        ensemble = SepsisEnsemble.load(artifacts_dir / "ensemble.json")

        report_path = artifacts_dir / "evaluation_report.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
        thresholds = {
            name: float(info.get("threshold", 0.5))
            for name, info in report.get("test_metrics", {}).items()
        }
        for fallback_name in ("xgboost", "lstm", "gru", "ensemble"):
            thresholds.setdefault(fallback_name, 0.45)

        return cls(
            preprocessor=preprocessor,
            xgb_model=xgb_model,
            lstm_model=lstm_model,
            gru_model=gru_model,
            ensemble=ensemble,
            thresholds=thresholds,
            evaluation_report=report,
        )

    def score_patient(
        self,
        df: pd.DataFrame,
        patient_id: str = "unknown",
        model_name: str = "ensemble",
        threshold: Optional[float] = None,
        smoothing_hours: int = 1,
        sustain_hours: int = 1,
        top_k_shap: int = 6,
        compute_shap: bool = True,
    ) -> PatientScoringResult:
        """Run full multi-model early-warning inference on a patient DataFrame."""
        work_df = df.copy()
        for col in FEATURE_COLS:
            if col not in work_df.columns:
                work_df[col] = np.nan
        if LABEL_COL not in work_df.columns:
            work_df[LABEL_COL] = 0

        tab_df = self.preprocessor.transform_patient_tabular(work_df)
        X_tab = tab_df.to_numpy(dtype=np.float32)
        X_seq = self.preprocessor.transform_patient_sequences(work_df)

        p_xgb = self.xgb_model.predict_proba(X_tab)
        p_lstm = self.lstm_model.predict_proba(X_seq)
        p_gru = self.gru_model.predict_proba(X_seq)
        p_ens = self.ensemble.predict_proba({"xgboost": p_xgb, "lstm": p_lstm, "gru": p_gru})

        probs = {
            "xgboost": p_xgb,
            "lstm": p_lstm,
            "gru": p_gru,
            "ensemble": p_ens,
        }

        chosen_key = model_name.lower() if model_name.lower() in probs else "ensemble"
        thr = float(threshold) if threshold is not None else float(self.thresholds.get(chosen_key, 0.45))

        active_prob = _apply_causal_smoothing(probs[chosen_key], smoothing_hours)
        alerts = _apply_sustained_alert_rule(active_prob, thr, sustain_hours)
        tiers = [classify_risk_tier(float(p), thr) for p in active_prob]

        imputed_df = self.preprocessor._causal_impute(work_df)
        clinical_scores = compute_clinical_scores(imputed_df)
        shap_explanations = (
            self.xgb_model.explain_patient_hours(X_tab, top_k=top_k_shap)
            if compute_shap and top_k_shap > 0
            else [[] for _ in range(len(X_tab))]
        )

        alert_indices = np.where(alerts == 1)[0]
        first_alert = int(alert_indices[0]) if len(alert_indices) > 0 else None

        pos_indices = np.where(work_df[LABEL_COL].to_numpy() == 1)[0]
        first_pos = int(pos_indices[0]) if len(pos_indices) > 0 else None
        onset_hour = int(first_pos + 6) if first_pos is not None else None

        lead_time: Optional[float] = None
        if onset_hour is not None and len(alert_indices) > 0:
            actionable = alert_indices[(alert_indices >= onset_hour - 12) & (alert_indices <= onset_hour + 3)]
            if len(actionable) > 0:
                lead_time = float(onset_hour - int(actionable[0]))
            else:
                lead_time = float(onset_hour - int(alert_indices[0]))

        hours = imputed_df["ICULOS"].to_numpy(dtype=np.float64)
        return PatientScoringResult(
            patient_id=patient_id,
            hours=hours,
            probs=probs,
            active_prob=active_prob,
            alerts=alerts,
            threshold=thr,
            risk_tiers=tiers,
            clinical_scores=clinical_scores,
            imputed_df=imputed_df,
            shap_explanations=shap_explanations,
            first_alert_hour=first_alert,
            first_positive_hour=first_pos,
            onset_hour=onset_hour,
            lead_time_hours=lead_time,
        )
