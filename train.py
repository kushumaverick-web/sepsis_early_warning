"""End-to-end training & evaluation pipeline for Sepsis Early Warning (PhysioNet 2019).

Trains:
  1. XGBoost on causal time-window clinical features
  2. PyTorch LSTM with temporal attention on 12-hour sequences
  3. PyTorch GRU with temporal attention on 12-hour sequences
  4. Weighted Ensemble optimized on validation performance

Evaluates all models on strictly held-out test patients using the official
PhysioNet / CinC Challenge 2019 Utility Score, AUROC, AUPRC, and early-warning lead time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch

from config import ARTIFACTS_DIR, DATA_DIR, DEFAULT_SEED, POPULATION_DEFAULTS, SAMPLE_PSV_DIR, SEQ_LEN
from src.data_loader import PatientRecord, cohort_summary, load_psv_directory, split_patients
from src.metrics import evaluate_predictions, find_optimal_threshold
from src.models.ensemble import SepsisEnsemble
from src.models.rnn_models import RNNSepsisModel
from src.models.xgb_model import XGBSepsisModel
from src.preprocessing import SepsisPreprocessor


def _build_cache_dir(
    data_dirs: List[Path],
    max_patients: Optional[int],
    seed: int,
    seq_len: int,
) -> Path:
    resolved = [str(Path(d).resolve()) for d in data_dirs]
    payload = json.dumps(
        {
            "data_dirs": resolved,
            "max_patients": max_patients,
            "seed": seed,
            "seq_len": seq_len,
            "version": 2,
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return DATA_DIR / ".cache" / f"cohort_{digest}"


def _build_test_manifest(test_pts: List[PatientRecord], max_items: int = 200, seed: int = DEFAULT_SEED) -> List[Dict]:
    """Build a NaN-safe, stratified dashboard manifest from held-out test patients."""
    selected = test_pts
    if len(test_pts) > max_items:
        rng = np.random.default_rng(seed)
        sepsis_pts = [p for p in test_pts if p.has_sepsis]
        non_sepsis_pts = [p for p in test_pts if not p.has_sepsis]
        n_sep = min(len(sepsis_pts), max(1, int(round(max_items * 0.30))))
        n_non = min(len(non_sepsis_pts), max_items - n_sep)
        sep_idx = rng.choice(len(sepsis_pts), size=n_sep, replace=False)
        non_idx = rng.choice(len(non_sepsis_pts), size=n_non, replace=False)
        selected = [sepsis_pts[i] for i in sep_idx] + [non_sepsis_pts[i] for i in non_idx]

    manifest: List[Dict] = []
    for p in selected:
        age_vals = p.df["Age"].dropna()
        age = float(age_vals.iloc[0]) if len(age_vals) > 0 else float(POPULATION_DEFAULTS["Age"])
        gender_vals = p.df["Gender"].dropna()
        gender = "M" if (len(gender_vals) > 0 and float(gender_vals.iloc[0]) >= 0.5) else "F"
        u1_vals = p.df["Unit1"].dropna()
        u2_vals = p.df["Unit2"].dropna()
        if len(u1_vals) > 0 and float(u1_vals.iloc[0]) >= 0.5:
            unit = "MICU"
        elif len(u2_vals) > 0 and float(u2_vals.iloc[0]) >= 0.5:
            unit = "SICU"
        else:
            unit = "ICU"

        manifest.append(
            {
                "patient_id": p.patient_id,
                "path": str(p.source_path) if p.source_path else "",
                "has_sepsis": bool(p.has_sepsis),
                "n_hours": int(p.n_hours),
                "onset_hour": int(p.onset_hour) if p.onset_hour is not None else None,
                "age": round(age, 1),
                "gender": gender,
                "unit": unit,
            }
        )
    return manifest


def run_training_pipeline(
    data_dirs: Optional[List[Path]] = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
    n_synthetic: int = 320,
    max_patients: Optional[int] = None,
    rnn_epochs: int = 20,
    rnn_hidden_dim: int = 64,
    batch_size: Optional[int] = None,
    device: str = "auto",
    use_cache: bool = True,
    seed: int = DEFAULT_SEED,
) -> Dict:
    t0 = time.perf_counter()
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    target_dirs = data_dirs if data_dirs else [SAMPLE_PSV_DIR]

    print("=" * 72)
    print("Sepsis Early Warning Pipeline (PhysioNet / CinC Challenge 2019 Format)")
    print("=" * 72)
    if torch.cuda.is_available() and device != "cpu":
        print(f"Hardware -> GPU detected: {torch.cuda.get_device_name(0)} (CUDA + AMP enabled)")
    else:
        print("Hardware -> Running on CPU")

    cache_dir = _build_cache_dir(target_dirs, max_patients=max_patients, seed=seed, seq_len=SEQ_LEN)
    cache_ready = (
        use_cache
        and (cache_dir / "arrays.npz").exists()
        and (cache_dir / "preprocessor.joblib").exists()
        and (cache_dir / "meta.json").exists()
    )

    if cache_ready:
        print(f"\n[1/5] Loading preprocessed splits from cache ({cache_dir})...")
        preprocessor: SepsisPreprocessor = joblib.load(cache_dir / "preprocessor.joblib")
        npz = np.load(cache_dir / "arrays.npz")
        X_tab_tr, X_seq_tr, y_tr = npz["X_tab_tr"], npz["X_seq_tr"], npz["y_tr"]
        X_tab_va, X_seq_va, y_va = npz["X_tab_va"], npz["X_seq_va"], npz["y_va"]
        X_tab_te, X_seq_te, y_te = npz["X_tab_te"], npz["X_seq_te"], npz["y_te"]
        meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
        overall_stats = meta["cohort_summary"]
        split_stats = meta["splits"]
        slices_tr = [tuple(x) for x in meta["slices_tr"]]
        slices_va = [tuple(x) for x in meta["slices_va"]]
        slices_te = [tuple(x) for x in meta["slices_te"]]
        test_manifest = meta["test_manifest"]
        print(
            f"Loaded {overall_stats['n_patients']} ICU stays "
            f"({overall_stats['n_sepsis_patients']} sepsis, {overall_stats['sepsis_patient_rate']:.1%}) | "
            f"{overall_stats['total_patient_hours']:,} patient-hours"
        )
    else:
        # 1. Load real PhysioNet .psv directories or generate synthetic ICU cohort
        patients = load_psv_directory(
            data_dirs=target_dirs,
            max_patients=max_patients,
            auto_generate_synthetic=True,
            synthetic_n_patients=n_synthetic,
            seed=seed,
        )
        overall_stats = cohort_summary(patients)
        print(
            f"Loaded {overall_stats['n_patients']} ICU stays "
            f"({overall_stats['n_sepsis_patients']} sepsis, {overall_stats['sepsis_patient_rate']:.1%}) | "
            f"{overall_stats['total_patient_hours']:,} patient-hours "
            f"(mean LOS: {overall_stats['mean_los_hours']:.1f}h)"
        )

        # 2. Strict patient-level stratified split
        train_pts, val_pts, test_pts = split_patients(patients, val_size=0.15, test_size=0.20, seed=seed)
        split_stats = {
            "train": cohort_summary(train_pts),
            "val": cohort_summary(val_pts),
            "test": cohort_summary(test_pts),
        }
        print(
            f"Patient splits -> Train: {len(train_pts)} | Val: {len(val_pts)} | Test: {len(test_pts)}"
        )

        # 3. Causal preprocessing & compact time-window feature extraction
        print("\n[1/5] Fitting causal preprocessor & extracting time-window / sequence features...")
        preprocessor = SepsisPreprocessor(seq_len=SEQ_LEN)
        preprocessor.fit(train_pts)

        X_tab_tr, X_seq_tr, y_tr, slices_tr = preprocessor.transform_cohort_compact(train_pts)
        X_tab_va, X_seq_va, y_va, slices_va = preprocessor.transform_cohort_compact(val_pts)
        X_tab_te, X_seq_te, y_te, slices_te = preprocessor.transform_cohort_compact(test_pts)
        test_manifest = _build_test_manifest(test_pts, max_items=200, seed=seed)

        if use_cache and overall_stats["n_patients"] >= 500:
            cache_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(preprocessor, cache_dir / "preprocessor.joblib")
            np.savez(
                cache_dir / "arrays.npz",
                X_tab_tr=X_tab_tr,
                X_seq_tr=X_seq_tr,
                y_tr=y_tr,
                X_tab_va=X_tab_va,
                X_seq_va=X_seq_va,
                y_va=y_va,
                X_tab_te=X_tab_te,
                X_seq_te=X_seq_te,
                y_te=y_te,
            )
            (cache_dir / "meta.json").write_text(
                json.dumps(
                    {
                        "cohort_summary": overall_stats,
                        "splits": split_stats,
                        "slices_tr": slices_tr,
                        "slices_va": slices_va,
                        "slices_te": slices_te,
                        "test_manifest": test_manifest,
                    }
                ),
                encoding="utf-8",
            )
            print(f"      Cached preprocessed cohort to {cache_dir}")

    print(
        f"      Tabular shape: {X_tab_tr.shape} | Compact hourly seq shape: {X_seq_tr.shape} | "
        f"Train positive hours: {int(y_tr.sum())}/{len(y_tr)} ({y_tr.mean():.2%})"
    )

    resolved_batch = batch_size if batch_size is not None else (1024 if len(y_tr) >= 50_000 else 256)

    # 4. Train XGBoost on time-window features
    print(f"\n[2/5] Training XGBoost on causal 3h/6h/12h time-window features (device={device})...")
    xgb_model = XGBSepsisModel(device=device, seed=seed)
    xgb_model.fit(X_tab_tr, y_tr, X_tab_va, y_va, feature_names=preprocessor.tabular_feature_names_)
    val_probs: Dict[str, np.ndarray] = {"xgboost": xgb_model.predict_proba(X_tab_va)}
    test_probs: Dict[str, np.ndarray] = {"xgboost": xgb_model.predict_proba(X_tab_te)}

    # 5. Train PyTorch LSTM
    print(f"\n[3/5] Training PyTorch LSTM (hidden={rnn_hidden_dim}, max_epochs={rnn_epochs}, batch={resolved_batch})...")
    lstm_model = RNNSepsisModel(
        rnn_type="lstm",
        hidden_dim=rnn_hidden_dim,
        batch_size=resolved_batch,
        max_epochs=rnn_epochs,
        device=device,
        seed=seed,
    )
    lstm_model.fit_compact(X_seq_tr, slices_tr, y_tr, X_seq_va, slices_va, y_va, seq_len=SEQ_LEN)
    val_probs["lstm"] = lstm_model.predict_proba_compact(X_seq_va, slices_va, seq_len=SEQ_LEN)
    test_probs["lstm"] = lstm_model.predict_proba_compact(X_seq_te, slices_te, seq_len=SEQ_LEN)
    print(f"      LSTM stopped after {len(lstm_model.history)} epochs (best val AUPRC={max(h['val_auprc'] for h in lstm_model.history):.4f})")

    # 6. Train PyTorch GRU
    print(f"\n[4/5] Training PyTorch GRU (hidden={rnn_hidden_dim}, max_epochs={rnn_epochs}, batch={resolved_batch})...")
    gru_model = RNNSepsisModel(
        rnn_type="gru",
        hidden_dim=rnn_hidden_dim,
        batch_size=resolved_batch,
        max_epochs=rnn_epochs,
        device=device,
        seed=seed + 1,
    )
    gru_model.fit_compact(X_seq_tr, slices_tr, y_tr, X_seq_va, slices_va, y_va, seq_len=SEQ_LEN)
    val_probs["gru"] = gru_model.predict_proba_compact(X_seq_va, slices_va, seq_len=SEQ_LEN)
    test_probs["gru"] = gru_model.predict_proba_compact(X_seq_te, slices_te, seq_len=SEQ_LEN)
    print(f"      GRU stopped after {len(gru_model.history)} epochs (best val AUPRC={max(h['val_auprc'] for h in gru_model.history):.4f})")

    # 7. Optimize Ensemble weights & per-model clinical thresholds on validation set
    print("\n[5/5] Optimizing Ensemble weights & PhysioNet 2019 clinical thresholds on validation set...")
    ensemble = SepsisEnsemble()
    weights = ensemble.fit_weights(
        {k: val_probs[k] for k in ("xgboost", "lstm", "gru")},
        y_va,
    )
    val_probs["ensemble"] = ensemble.predict_proba({k: val_probs[k] for k in ("xgboost", "lstm", "gru")})
    test_probs["ensemble"] = ensemble.predict_proba({k: test_probs[k] for k in ("xgboost", "lstm", "gru")})
    print(f"      Learned Ensemble weights: {weights}")

    val_metrics: Dict[str, Dict[str, float]] = {}
    test_metrics: Dict[str, Dict[str, float]] = {}

    for name in ("xgboost", "lstm", "gru", "ensemble"):
        opt_thr, _ = find_optimal_threshold(y_va, val_probs[name], slices_va)
        val_metrics[name] = evaluate_predictions(y_va, val_probs[name], slices_va, threshold=opt_thr)
        test_metrics[name] = evaluate_predictions(y_te, test_probs[name], slices_te, threshold=opt_thr)

    # Print comparison summary
    print("\n" + "=" * 92)
    print(
        f"{'Model':<12} {'Utility':>9} {'AUROC':>8} {'AUPRC':>8} {'F1':>7} "
        f"{'PtSens':>8} {'Early%':>8} {'FPR_pt':>8} {'Lead(h)':>9} {'Thr':>6}"
    )
    print("-" * 92)
    for name in ("xgboost", "lstm", "gru", "ensemble"):
        m = test_metrics[name]
        print(
            f"{name.upper():<12} {m['utility_score']:>9.4f} {m['auroc']:>8.4f} {m['auprc']:>8.4f} "
            f"{m['f1']:>7.4f} {m['patient_sensitivity']:>7.1%} {m['early_warning_sensitivity']:>7.1%} "
            f"{m['false_alarm_patient_rate']:>7.1%} {m['median_lead_time_hours']:>8.1f}h {m['threshold']:>6.2f}"
        )
    print("=" * 92)

    # Save trained artifacts
    joblib.dump(preprocessor, artifacts_dir / "preprocessor.joblib")
    xgb_model.save(artifacts_dir / "xgb_model.joblib")
    lstm_model.save(artifacts_dir / "lstm_model.pt")
    gru_model.save(artifacts_dir / "gru_model.pt")
    ensemble.save(artifacts_dir / "ensemble.json")

    top_features = xgb_model.get_feature_importance(top_k=20)
    report = {
        "cohort_summary": overall_stats,
        "splits": split_stats,
        "ensemble_weights": weights,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "top_xgb_features": [{"feature": f, "importance": imp} for f, imp in top_features],
        "rnn_histories": {
            "lstm": lstm_model.history,
            "gru": gru_model.history,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (artifacts_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (artifacts_dir / "test_manifest.json").write_text(json.dumps(test_manifest, indent=2), encoding="utf-8")

    print(f"\nSaved all models and reports to {artifacts_dir} in {report['elapsed_seconds']}s.")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train XGBoost, LSTM, GRU, and Ensemble sepsis early-warning models.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        nargs="+",
        default=None,
        help="Path(s) to PhysioNet 2019 .psv directories (e.g. data/training_setA data/training_setB).",
    )
    parser.add_argument(
        "--physionet",
        action="store_true",
        help="Shortcut to train on data/training_setA and data/training_setB.",
    )
    parser.add_argument("--n-synthetic", type=int, default=320, help="Number of synthetic ICU patients if generating.")
    parser.add_argument("--max-patients", type=int, default=None, help="Optional cap on total patients loaded.")
    parser.add_argument("--epochs", type=int, default=16, help="Max epochs for LSTM and GRU models.")
    parser.add_argument("--hidden-dim", type=int, default=64, help="Hidden size for LSTM and GRU layers.")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size for LSTM/GRU (auto=1024 on large cohorts).")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Compute device.")
    parser.add_argument("--no-cache", action="store_true", help="Disable loading/saving preprocessed feature cache.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    dirs = args.data_dir
    if args.physionet and dirs is None:
        dirs = [DATA_DIR / "training_setA", DATA_DIR / "training_setB"]
    run_training_pipeline(
        data_dirs=dirs,
        n_synthetic=args.n_synthetic,
        max_patients=args.max_patients,
        rnn_epochs=args.epochs,
        rnn_hidden_dim=args.hidden_dim,
        batch_size=args.batch_size,
        device=args.device,
        use_cache=not args.no_cache,
        seed=args.seed,
    )
