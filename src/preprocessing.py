"""Strictly causal preprocessing, clinical feature engineering, and sequence builder.

Every transformation is strictly causal (uses only observations at or before time `t`)
so online hour-by-hour ICU inference matches offline training with zero future leakage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import (
    FEATURE_COLS,
    KEY_WINDOW_LABS,
    KEY_WINDOW_VITALS,
    LABEL_COL,
    POPULATION_DEFAULTS,
    ROLLING_WINDOWS,
    SEQ_LEN,
)
from src.data_loader import PatientRecord

_FEAT_IDX = {col: i for i, col in enumerate(FEATURE_COLS)}
_TRACKED_COLS = KEY_WINDOW_VITALS + KEY_WINDOW_LABS
_TRACKED_INDICES = np.array([_FEAT_IDX[c] for c in _TRACKED_COLS], dtype=np.int64)
_KEY_VITAL_INDICES = np.array([_FEAT_IDX[c] for c in KEY_WINDOW_VITALS], dtype=np.int64)
_KEY_LAB_INDICES = np.array([_FEAT_IDX[c] for c in KEY_WINDOW_LABS], dtype=np.int64)

_SCORE_COLS = [
    "ShockIndex",
    "PulsePressure",
    "HR_MAP_ratio",
    "SpO2_FiO2",
    "BUN_Creat_ratio",
    "SIRS_score",
    "qSOFA_proxy",
    "NEWS2_proxy",
    "SOFA_proxy",
]


def compute_time_since_last_measured(series: pd.Series) -> np.ndarray:
    """Return hours elapsed since the last non-NaN measurement (causal)."""
    observed = series.notna().to_numpy()
    idx = np.arange(len(observed))
    last_idx = np.maximum.accumulate(np.where(observed, idx, -1))
    return np.where(last_idx == -1, idx + 1, idx - last_idx).astype(np.float32)


def _compute_clinical_scores_from_array(imp_arr: np.ndarray) -> np.ndarray:
    """Vectorized clinical screening scores from `(n, 40)` causally imputed array -> `(n, 9)` float32."""
    hr = imp_arr[:, _FEAT_IDX["HR"]].astype(np.float64)
    sbp = np.maximum(imp_arr[:, _FEAT_IDX["SBP"]].astype(np.float64), 30.0)
    dbp = imp_arr[:, _FEAT_IDX["DBP"]].astype(np.float64)
    map_v = np.maximum(imp_arr[:, _FEAT_IDX["MAP"]].astype(np.float64), 25.0)
    o2 = imp_arr[:, _FEAT_IDX["O2Sat"]].astype(np.float64)
    fio2 = np.clip(imp_arr[:, _FEAT_IDX["FiO2"]].astype(np.float64), 0.21, 1.0)
    fio2 = np.where(fio2 > 1.0, fio2 / 100.0, fio2)
    temp = imp_arr[:, _FEAT_IDX["Temp"]].astype(np.float64)
    resp = imp_arr[:, _FEAT_IDX["Resp"]].astype(np.float64)
    wbc = imp_arr[:, _FEAT_IDX["WBC"]].astype(np.float64)
    bun = imp_arr[:, _FEAT_IDX["BUN"]].astype(np.float64)
    creat = np.maximum(imp_arr[:, _FEAT_IDX["Creatinine"]].astype(np.float64), 0.2)
    lactate = imp_arr[:, _FEAT_IDX["Lactate"]].astype(np.float64)
    platelets = imp_arr[:, _FEAT_IDX["Platelets"]].astype(np.float64)

    shock_index = hr / sbp
    pulse_pressure = sbp - dbp
    hr_map_ratio = hr / map_v
    spo2_fio2 = o2 / fio2
    bun_creat = bun / creat

    sirs = (
        ((temp > 38.0) | (temp < 36.0)).astype(np.float32)
        + (hr > 90.0).astype(np.float32)
        + (resp > 20.0).astype(np.float32)
        + ((wbc > 12.0) | (wbc < 4.0)).astype(np.float32)
    )
    qsofa = (resp >= 22.0).astype(np.float32) + (sbp <= 100.0).astype(np.float32)

    news2 = np.zeros(len(imp_arr), dtype=np.float32)
    news2 += np.where((resp <= 8) | (resp >= 25), 3, np.where(resp >= 21, 2, np.where(resp <= 11, 1, 0)))
    news2 += np.where(o2 <= 91, 3, np.where(o2 <= 93, 2, np.where(o2 <= 95, 1, 0)))
    news2 += np.where((sbp <= 90) | (sbp >= 220), 3, np.where(sbp <= 100, 2, np.where(sbp <= 110, 1, 0)))
    news2 += np.where((hr <= 40) | (hr >= 131), 3, np.where(hr >= 111, 2, np.where((hr <= 50) | (hr >= 91), 1, 0)))
    news2 += np.where(temp <= 35.0, 3, np.where(temp >= 39.1, 2, np.where((temp <= 36.0) | (temp >= 38.1), 1, 0)))

    sofa_proxy = (
        (map_v < 70.0).astype(np.float32)
        + (lactate > 2.0).astype(np.float32)
        + (lactate > 4.0).astype(np.float32)
        + (creat > 1.5).astype(np.float32)
        + (platelets < 150.0).astype(np.float32)
    )

    return np.column_stack(
        [
            shock_index.astype(np.float32),
            pulse_pressure.astype(np.float32),
            hr_map_ratio.astype(np.float32),
            spo2_fio2.astype(np.float32),
            bun_creat.astype(np.float32),
            sirs,
            qsofa,
            news2,
            sofa_proxy,
        ]
    )


def compute_clinical_scores(imputed: pd.DataFrame) -> pd.DataFrame:
    """Compute bedside sepsis screening scores and physiological ratios."""
    imp_arr = imputed[FEATURE_COLS].to_numpy(dtype=np.float32)
    arr = _compute_clinical_scores_from_array(imp_arr)
    return pd.DataFrame(arr, columns=_SCORE_COLS, index=imputed.index)


@dataclass
class SepsisPreprocessor:
    """Fits medians & sequence scalers on training patients and transforms any patient."""

    seq_len: int = SEQ_LEN
    rolling_windows: Tuple[int, ...] = tuple(ROLLING_WINDOWS)
    fill_values_: Dict[str, float] = field(default_factory=dict)
    seq_mean_: Optional[np.ndarray] = None
    seq_std_: Optional[np.ndarray] = None
    tabular_feature_names_: List[str] = field(default_factory=list)
    seq_feature_names_: List[str] = field(default_factory=list)

    def fit(self, train_patients: List[PatientRecord]) -> "SepsisPreprocessor":
        """Learn population medians and sequence standardization statistics on train split."""
        raw_mats = [p.df[FEATURE_COLS].to_numpy(dtype=np.float32) for p in train_patients]
        all_raw = np.vstack(raw_mats)
        medians = np.nanmedian(all_raw, axis=0)
        self.fill_values_ = {}
        for j, col in enumerate(FEATURE_COLS):
            val = medians[j]
            self.fill_values_[col] = float(val) if np.isfinite(val) else float(POPULATION_DEFAULTS[col])

        self.seq_feature_names_ = self._seq_feature_names()
        seq_arrays = [self._build_hourly_seq_array(raw) for raw in raw_mats]
        all_seq = np.vstack(seq_arrays)
        self.seq_mean_ = np.mean(all_seq, axis=0).astype(np.float32)
        std = np.std(all_seq, axis=0).astype(np.float32)
        self.seq_std_ = np.where(std < 1e-6, 1.0, std).astype(np.float32)

        self.tabular_feature_names_ = self._tabular_feature_names()
        return self

    def _fill_vector(self) -> np.ndarray:
        return np.array([self.fill_values_[c] for c in FEATURE_COLS], dtype=np.float32)

    def _causal_impute_array(self, raw_arr: np.ndarray) -> np.ndarray:
        """2D vectorized causal forward-fill + training-median fallback."""
        n, d = raw_arr.shape
        fill_vec = self._fill_vector()
        mask = np.isnan(raw_arr)
        if not mask.any():
            return raw_arr.copy()
        idx = np.where(~mask, np.arange(n, dtype=np.int32)[:, None], -1)
        np.maximum.accumulate(idx, axis=0, out=idx)
        col_idx = np.arange(d, dtype=np.int32)[None, :]
        safe_idx = np.maximum(idx, 0)
        return np.where(idx >= 0, raw_arr[safe_idx, col_idx], fill_vec[None, :]).astype(np.float32)

    def _causal_impute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Forward-fill per patient and fill leading NaNs with training medians."""
        raw_arr = df[FEATURE_COLS].to_numpy(dtype=np.float32)
        imp_arr = self._causal_impute_array(raw_arr)
        return pd.DataFrame(imp_arr, columns=FEATURE_COLS, index=df.index)

    @staticmethod
    def _seq_feature_names() -> List[str]:
        names = list(FEATURE_COLS) + list(_SCORE_COLS)
        for col in _TRACKED_COLS:
            names.extend([f"{col}_obs", f"{col}_tslm"])
        for col in KEY_WINDOW_VITALS:
            names.append(f"{col}_dev_base")
        return names

    def _tabular_feature_names(self) -> List[str]:
        names = list(FEATURE_COLS) + list(_SCORE_COLS)
        for col in _TRACKED_COLS:
            names.extend([f"{col}_obs", f"{col}_tslm", f"{col}_obs_cnt_6h"])
        vital_cols = KEY_WINDOW_VITALS + ["ShockIndex", "SIRS_score", "NEWS2_proxy"]
        for col in vital_cols:
            names.append(f"{col}_delta_baseline")
        for w in self.rolling_windows:
            for col in vital_cols:
                names.extend(
                    [
                        f"{col}_mean_{w}h",
                        f"{col}_std_{w}h",
                        f"{col}_min_{w}h",
                        f"{col}_max_{w}h",
                        f"{col}_delta_{w}h",
                    ]
                )
        for col in vital_cols:
            for lag in (1, 3, 6):
                names.append(f"{col}_diff_{lag}h")
        for col in KEY_WINDOW_LABS:
            names.append(f"{col}_delta_baseline")
            for lag in (6, 12):
                names.append(f"{col}_diff_{lag}h")
        return names

    def _build_hourly_seq_array(
        self,
        raw_arr: np.ndarray,
        imp_arr: Optional[np.ndarray] = None,
        scores_arr: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Per-hour feature array `(n_hours, n_seq_features)` fed into LSTM/GRU."""
        if imp_arr is None:
            imp_arr = self._causal_impute_array(raw_arr)
        if scores_arr is None:
            scores_arr = _compute_clinical_scores_from_array(imp_arr)

        n = len(raw_arr)
        tracked_raw = raw_arr[:, _TRACKED_INDICES]
        obs = (~np.isnan(tracked_raw)).astype(np.float32)
        idx = np.arange(n, dtype=np.int32)[:, None]
        last_idx = np.maximum.accumulate(np.where(obs > 0.5, idx, -1), axis=0)
        tslm = np.where(last_idx == -1, idx + 1, idx - last_idx).astype(np.float32)
        log_tslm = np.log1p(tslm).astype(np.float32)

        obs_tslm_interleaved = np.empty((n, len(_TRACKED_COLS) * 2), dtype=np.float32)
        obs_tslm_interleaved[:, 0::2] = obs
        obs_tslm_interleaved[:, 1::2] = log_tslm

        kv = imp_arr[:, _KEY_VITAL_INDICES].astype(np.float64)
        denom = np.arange(1, n + 1, dtype=np.float64)[:, None]
        kv_dev = (kv - np.cumsum(kv, axis=0) / denom).astype(np.float32)

        return np.hstack([imp_arr, scores_arr, obs_tslm_interleaved, kv_dev]).astype(np.float32)

    def _build_hourly_seq_frame(
        self,
        df: pd.DataFrame,
        imp: Optional[pd.DataFrame] = None,
        scores: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """DataFrame wrapper around `_build_hourly_seq_array`."""
        raw_arr = df[FEATURE_COLS].to_numpy(dtype=np.float32)
        imp_arr = imp[FEATURE_COLS].to_numpy(dtype=np.float32) if imp is not None else None
        scores_arr = scores[_SCORE_COLS].to_numpy(dtype=np.float32) if scores is not None else None
        arr = self._build_hourly_seq_array(raw_arr, imp_arr=imp_arr, scores_arr=scores_arr)
        return pd.DataFrame(arr, columns=self._seq_feature_names())

    @staticmethod
    def _lag_matrix(mat: np.ndarray, lag: int) -> np.ndarray:
        """Strictly causal lag along axis 0 with leading elements padded using `mat[0]`."""
        n = len(mat)
        if lag >= n:
            return np.repeat(mat[0:1], n, axis=0)
        out = np.empty_like(mat)
        out[:lag] = mat[0:1]
        out[lag:] = mat[:-lag]
        return out

    def _build_tabular_array(
        self,
        raw_arr: np.ndarray,
        imp_arr: Optional[np.ndarray] = None,
        scores_arr: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Pure-NumPy causal time-window tabular feature array `(n_hours, n_tab_features)`."""
        if imp_arr is None:
            imp_arr = self._causal_impute_array(raw_arr)
        if scores_arr is None:
            scores_arr = _compute_clinical_scores_from_array(imp_arr)

        n = len(raw_arr)
        denom = np.arange(1, n + 1, dtype=np.float64)[:, None]

        # 2. Measurement frequency / missingness signals (15 tracked cols * 3)
        tracked_raw = raw_arr[:, _TRACKED_INDICES]
        obs = (~np.isnan(tracked_raw)).astype(np.float32)
        idx = np.arange(n, dtype=np.int32)[:, None]
        last_idx = np.maximum.accumulate(np.where(obs > 0.5, idx, -1), axis=0)
        tslm = np.where(last_idx == -1, idx + 1, idx - last_idx).astype(np.float32)
        cs = np.cumsum(obs.astype(np.float64), axis=0)
        cnt_6h = cs.copy()
        if n > 6:
            cnt_6h[6:] -= cs[:-6]
        miss_block = np.empty((n, len(_TRACKED_COLS) * 3), dtype=np.float32)
        miss_block[:, 0::3] = obs
        miss_block[:, 1::3] = tslm
        miss_block[:, 2::3] = cnt_6h.astype(np.float32)

        # 3. Rolling time-window aggregations for key vitals + 3 clinical scores (10 cols)
        vital_mat = np.hstack(
            [
                imp_arr[:, _KEY_VITAL_INDICES].astype(np.float64),
                scores_arr[:, [0, 5, 7]].astype(np.float64),
            ]
        )
        vital_f32 = vital_mat.astype(np.float32)
        delta_base = (vital_mat - np.cumsum(vital_mat, axis=0) / denom).astype(np.float32)

        blocks: List[np.ndarray] = [imp_arr, scores_arr, miss_block, delta_base]

        for w in self.rolling_windows:
            padded = np.vstack([np.full((w - 1, vital_mat.shape[1]), np.nan, dtype=np.float64), vital_mat])
            win = np.lib.stride_tricks.sliding_window_view(padded, window_shape=w, axis=0)
            r_mean = np.nanmean(win, axis=2).astype(np.float32)
            r_std = np.nanstd(win, axis=2).astype(np.float32)
            r_min = np.nanmin(win, axis=2).astype(np.float32)
            r_max = np.nanmax(win, axis=2).astype(np.float32)
            r_delta = (vital_f32 - r_mean).astype(np.float32)
            w_block = np.empty((n, vital_mat.shape[1] * 5), dtype=np.float32)
            w_block[:, 0::5] = r_mean
            w_block[:, 1::5] = r_std
            w_block[:, 2::5] = r_min
            w_block[:, 3::5] = r_max
            w_block[:, 4::5] = r_delta
            blocks.append(w_block)

        lag_block = np.empty((n, vital_mat.shape[1] * 3), dtype=np.float32)
        for k, lag in enumerate((1, 3, 6)):
            lag_block[:, k::3] = vital_f32 - self._lag_matrix(vital_f32, lag)
        blocks.append(lag_block)

        # 4. Lab trend features (8 labs * 3)
        lab_mat = imp_arr[:, _KEY_LAB_INDICES].astype(np.float64)
        lab_f32 = lab_mat.astype(np.float32)
        lab_base = (lab_mat - np.cumsum(lab_mat, axis=0) / denom).astype(np.float32)
        lab_block = np.empty((n, lab_mat.shape[1] * 3), dtype=np.float32)
        lab_block[:, 0::3] = lab_base
        lab_block[:, 1::3] = lab_f32 - self._lag_matrix(lab_f32, 6)
        lab_block[:, 2::3] = lab_f32 - self._lag_matrix(lab_f32, 12)
        blocks.append(lab_block)

        out = np.hstack(blocks).astype(np.float32)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def transform_patient_tabular(
        self,
        df: pd.DataFrame,
        imp: Optional[pd.DataFrame] = None,
        scores: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Build causal time-window tabular features for XGBoost."""
        raw_arr = df[FEATURE_COLS].to_numpy(dtype=np.float32)
        imp_arr = imp[FEATURE_COLS].to_numpy(dtype=np.float32) if imp is not None else None
        scores_arr = scores[_SCORE_COLS].to_numpy(dtype=np.float32) if scores is not None else None
        arr = self._build_tabular_array(raw_arr, imp_arr=imp_arr, scores_arr=scores_arr)
        cols = self.tabular_feature_names_ or self._tabular_feature_names()
        return pd.DataFrame(arr, columns=cols)

    def transform_patient_hourly_sequence(
        self,
        df: pd.DataFrame,
        imp: Optional[pd.DataFrame] = None,
        scores: Optional[pd.DataFrame] = None,
    ) -> np.ndarray:
        """Build standardized per-hour sequence features of shape `(n_hours, n_seq_features)`."""
        assert self.seq_mean_ is not None and self.seq_std_ is not None, "Preprocessor must be fit first."
        raw_arr = df[FEATURE_COLS].to_numpy(dtype=np.float32)
        imp_arr = imp[FEATURE_COLS].to_numpy(dtype=np.float32) if imp is not None else None
        scores_arr = scores[_SCORE_COLS].to_numpy(dtype=np.float32) if scores is not None else None
        arr = self._build_hourly_seq_array(raw_arr, imp_arr=imp_arr, scores_arr=scores_arr)
        arr = (arr - self.seq_mean_) / self.seq_std_
        return np.clip(arr, -8.0, 8.0).astype(np.float32)

    def transform_patient_sequences(self, df: pd.DataFrame) -> np.ndarray:
        """Build causal sliding windows of shape `(n_hours, seq_len, n_seq_features)`."""
        arr = self.transform_patient_hourly_sequence(df)

        n_hours, n_feats = arr.shape
        padded = np.zeros((n_hours + self.seq_len - 1, n_feats), dtype=np.float32)
        padded[self.seq_len - 1 :] = arr

        windows = np.lib.stride_tricks.sliding_window_view(padded, window_shape=self.seq_len, axis=0)
        windows = np.transpose(windows, (0, 2, 1)).copy()
        return windows

    def transform_cohort_compact(
        self,
        patients: List[PatientRecord],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int]]]:
        """Transform a cohort into compact `(X_tab, X_seq_hourly, y, slices)` arrays."""
        assert self.seq_mean_ is not None and self.seq_std_ is not None, "Preprocessor must be fit first."
        tab_list: List[np.ndarray] = []
        seq_list: List[np.ndarray] = []
        y_list: List[np.ndarray] = []
        slices: List[Tuple[int, int]] = []

        cursor = 0
        for p in patients:
            raw_arr = p.df[FEATURE_COLS].to_numpy(dtype=np.float32)
            imp_arr = self._causal_impute_array(raw_arr)
            scores_arr = _compute_clinical_scores_from_array(imp_arr)
            tab = self._build_tabular_array(raw_arr, imp_arr=imp_arr, scores_arr=scores_arr)
            seq_h = self._build_hourly_seq_array(raw_arr, imp_arr=imp_arr, scores_arr=scores_arr)
            seq_h = np.clip((seq_h - self.seq_mean_) / self.seq_std_, -8.0, 8.0).astype(np.float32)
            y = p.df[LABEL_COL].to_numpy(dtype=np.int64)
            n = len(y)
            tab_list.append(tab)
            seq_list.append(seq_h)
            y_list.append(y)
            slices.append((cursor, cursor + n))
            cursor += n

        X_tab = np.vstack(tab_list)
        X_seq_hourly = np.vstack(seq_list)
        y_all = np.concatenate(y_list, axis=0)
        return X_tab, X_seq_hourly, y_all, slices

    def transform_cohort(
        self,
        patients: List[PatientRecord],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int]]]:
        """Transform a list of patients into aligned tabular, sequence, and label arrays."""
        X_tab, X_seq_hourly, y_all, slices = self.transform_cohort_compact(patients)
        seq_list: List[np.ndarray] = []
        n_feats = X_seq_hourly.shape[1]
        for s, e in slices:
            seq_h = X_seq_hourly[s:e]
            n_hours = e - s
            padded = np.zeros((n_hours + self.seq_len - 1, n_feats), dtype=np.float32)
            padded[self.seq_len - 1 :] = seq_h
            windows = np.lib.stride_tricks.sliding_window_view(padded, window_shape=self.seq_len, axis=0)
            seq_list.append(np.transpose(windows, (0, 2, 1)).copy())
        X_seq = np.concatenate(seq_list, axis=0)
        return X_tab, X_seq, y_all, slices
