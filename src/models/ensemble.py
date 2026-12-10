"""Weighted probability ensemble combining XGBoost, LSTM, and GRU sepsis predictors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import average_precision_score


class SepsisEnsemble:
    """Convex probability blend over XGBoost, LSTM, and GRU predictions."""

    def __init__(self, weights: Dict[str, float] | None = None) -> None:
        self.weights: Dict[str, float] = weights or {"xgboost": 0.45, "lstm": 0.275, "gru": 0.275}

    def fit_weights(
        self,
        val_preds: Dict[str, np.ndarray],
        y_val: np.ndarray,
        step: float = 0.05,
        min_weight: float = 0.10,
    ) -> Dict[str, float]:
        """Grid-search simplex weights on validation AUPRC with mild diversity regularization."""
        model_names = list(val_preds.keys())
        assert len(model_names) == 3, "Expected exactly 3 base models (xgboost, lstm, gru)."

        best_obj = -1e9
        best_weights = self.weights.copy()

        grid = np.round(np.arange(min_weight, 1.0 - 2 * min_weight + 1e-9, step), 4)
        for w0 in grid:
            for w1 in grid:
                w2 = round(1.0 - w0 - w1, 4)
                if w2 < min_weight - 1e-6:
                    continue
                blended = (
                    w0 * val_preds[model_names[0]]
                    + w1 * val_preds[model_names[1]]
                    + w2 * val_preds[model_names[2]]
                )
                auprc = float(average_precision_score(y_val, blended)) if np.any(y_val == 1) else 0.0
                # Mild L2 preference for balanced blending when validation scores tie
                reg = 0.005 * ((w0 - 1 / 3) ** 2 + (w1 - 1 / 3) ** 2 + (w2 - 1 / 3) ** 2)
                obj = auprc - reg
                if obj > best_obj:
                    best_obj = obj
                    best_weights = {
                        model_names[0]: float(w0),
                        model_names[1]: float(w1),
                        model_names[2]: float(w2),
                    }

        self.weights = best_weights
        return self.weights

    def predict_proba(self, preds: Dict[str, np.ndarray]) -> np.ndarray:
        """Blend base model probability vectors using learned weights."""
        out = np.zeros_like(next(iter(preds.values())), dtype=np.float32)
        total_w = sum(self.weights.values())
        for name, w in self.weights.items():
            out += (w / max(total_w, 1e-8)) * preds[name].astype(np.float32)
        return np.clip(out, 0.0, 1.0)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"weights": self.weights}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SepsisEnsemble":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(weights=payload["weights"])
