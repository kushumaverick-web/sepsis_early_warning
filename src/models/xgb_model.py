"""XGBoost model on causal time-window features with built-in TreeSHAP explanations."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import torch
import xgboost as xgb

from config import DEFAULT_SEED


def _resolve_xgb_device(device: str = "auto") -> str:
    """Resolve `'auto'` to `'cuda'` when an NVIDIA GPU is available, else `'cpu'`."""
    if device in ("cuda", "cpu"):
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class XGBSepsisModel:
    """Gradient-boosted decision trees over engineered ICU time-window features."""

    def __init__(
        self,
        n_estimators: int = 350,
        max_depth: int = 5,
        learning_rate: float = 0.04,
        subsample: float = 0.85,
        colsample_bytree: float = 0.75,
        min_child_weight: float = 5.0,
        reg_alpha: float = 0.5,
        reg_lambda: float = 2.0,
        max_bin: int = 128,
        device: str = "auto",
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.params = dict(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            min_child_weight=min_child_weight,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            max_bin=max_bin,
            random_state=seed,
        )
        self.device = _resolve_xgb_device(device)
        self.model: Optional[xgb.XGBClassifier] = None
        self.feature_names: List[str] = []

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        feature_names: List[str],
    ) -> "XGBSepsisModel":
        self.feature_names = list(feature_names)
        n_pos = max(1, int(np.sum(y_train == 1)))
        n_neg = max(1, int(np.sum(y_train == 0)))
        # Moderate positive class reweighting (sqrt dampened to avoid extreme false alarms)
        scale_pos_weight = float(np.sqrt(n_neg / n_pos))

        fit_kwargs = dict(
            **self.params,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric=["aucpr", "logloss"],
            early_stopping_rounds=30,
            tree_method="hist",
            device=self.device,
            n_jobs=-1 if self.device == "cpu" else 4,
        )
        self.model = xgb.XGBClassifier(**fit_kwargs)
        self.model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return hourly sepsis probabilities in [0, 1]."""
        assert self.model is not None, "XGBSepsisModel must be trained before inference."
        booster = self.model.get_booster()
        best_iter = getattr(self.model, "best_iteration", None)
        iter_range = (0, int(best_iter) + 1) if best_iter is not None else (0, 0)
        return booster.predict(xgb.DMatrix(X), iteration_range=iter_range).astype(np.float32)

    def explain_patient_hours(
        self,
        X: np.ndarray,
        top_k: int = 6,
    ) -> List[List[Tuple[str, float, float]]]:
        """Compute exact TreeSHAP feature contributions per hour via XGBoost `pred_contribs`.

        Returns:
            For each hour, a list of `(feature_name, shap_log_odds, feature_value)` sorted
            by absolute SHAP contribution descending.
        """
        assert self.model is not None, "XGBSepsisModel must be trained before explaining."
        booster = self.model.get_booster()
        dmat = xgb.DMatrix(X)
        # Shape: (n_hours, n_features + 1); last column is expected bias term
        contribs = booster.predict(dmat, pred_contribs=True)
        feat_contribs = contribs[:, :-1]

        explanations: List[List[Tuple[str, float, float]]] = []
        for row_idx in range(len(X)):
            row_shap = feat_contribs[row_idx]
            top_indices = np.argsort(np.abs(row_shap))[::-1][:top_k]
            items = [
                (self.feature_names[j], float(row_shap[j]), float(X[row_idx, j]))
                for j in top_indices
            ]
            explanations.append(items)
        return explanations

    def get_feature_importance(self, top_k: int = 20) -> List[Tuple[str, float]]:
        """Return top global gain feature importances."""
        assert self.model is not None
        scores = self.model.feature_importances_
        order = np.argsort(scores)[::-1][:top_k]
        return [(self.feature_names[i], float(scores[i])) for i in order]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "feature_names": self.feature_names,
                "params": self.params,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "XGBSepsisModel":
        payload = joblib.load(path)
        params = dict(payload["params"])
        seed = params.pop("random_state", DEFAULT_SEED)
        inst = cls(**params, seed=seed)
        inst.model = payload["model"]
        if inst.model is not None and not torch.cuda.is_available():
            inst.model.set_params(device="cpu")
        inst.feature_names = payload["feature_names"]
        return inst
