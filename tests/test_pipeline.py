"""Unit & integration tests for the Sepsis Early Warning pipeline."""

from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

import numpy as np

from config import ALL_COLUMNS, SEQ_LEN
from src.data_loader import load_psv_directory, split_patients
from src.inference import SepsisInferenceEngine
from src.metrics import compute_physionet_utility, evaluate_predictions, find_optimal_threshold
from src.preprocessing import SepsisPreprocessor
from src.synthetic_data import generate_synthetic_cohort
from train import run_training_pipeline


class TestSepsisPipeline(unittest.TestCase):
    def test_synthetic_psv_format_and_causality(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            psv_dir = generate_synthetic_cohort(Path(tmp) / "psv", n_patients=24, seed=7, overwrite=True)
            patients = load_psv_directory(psv_dir, auto_generate_synthetic=False)
            self.assertEqual(len(patients), 24)
            self.assertEqual(list(patients[0].df.columns), ALL_COLUMNS)

            tr, va, te = split_patients(patients, val_size=0.2, test_size=0.2, seed=7)
            # Zero patient ID overlap across splits
            tr_ids = {p.patient_id for p in tr}
            va_ids = {p.patient_id for p in va}
            te_ids = {p.patient_id for p in te}
            self.assertTrue(tr_ids.isdisjoint(va_ids))
            self.assertTrue(tr_ids.isdisjoint(te_ids))
            self.assertTrue(va_ids.isdisjoint(te_ids))

            # Verify strict causality: features at hour t must not change when future hours > t are truncated
            prep = SepsisPreprocessor(seq_len=SEQ_LEN).fit(tr)
            sample_df = te[0].df
            cutoff = min(15, len(sample_df) - 2)
            full_tab = prep.transform_patient_tabular(sample_df).iloc[:cutoff].to_numpy()
            trunc_tab = prep.transform_patient_tabular(sample_df.iloc[:cutoff]).to_numpy()
            np.testing.assert_allclose(full_tab, trunc_tab, rtol=1e-5, atol=1e-5)

            full_seq = prep.transform_patient_sequences(sample_df)[:cutoff]
            trunc_seq = prep.transform_patient_sequences(sample_df.iloc[:cutoff])
            np.testing.assert_allclose(full_seq, trunc_seq, rtol=1e-5, atol=1e-5)

    def test_physionet_utility_properties(self) -> None:
        # Patient 1: sepsis with label turning 1 at index 14 (onset t_sepsis = 20), length 30
        y1 = np.zeros(30, dtype=np.int64)
        y1[14:] = 1
        # Patient 2: non-sepsis, length 25
        y2 = np.zeros(25, dtype=np.int64)
        y_true = np.concatenate([y1, y2])
        slices = [(0, 30), (30, 55)]

        # Inaction (all zeros) must score exactly 0.0
        u_inaction = compute_physionet_utility(y_true, np.zeros_like(y_true), slices)
        self.assertAlmostEqual(u_inaction, 0.0, places=6)

        # Predicting positively across the optimal reward window [t_sepsis-11 .. t_sepsis+2] beats inaction
        y_good = np.zeros_like(y_true)
        y_good[10:23] = 1
        u_good = compute_physionet_utility(y_true, y_good, slices)
        self.assertGreater(u_good, 0.85)

        # Threshold search returns valid score
        probs = np.where(y_good == 1, 0.85, 0.05)
        thr, best_u = find_optimal_threshold(y_true, probs, slices)
        self.assertGreater(best_u, 0.85)
        metrics = evaluate_predictions(y_true, probs, slices, threshold=thr)
        self.assertEqual(metrics["patient_sensitivity"], 1.0)
        self.assertGreater(metrics["median_lead_time_hours"], 0.0)

    def test_end_to_end_training_and_inference_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            psv_dir = generate_synthetic_cohort(tmp_path / "psv", n_patients=40, sepsis_prevalence=0.25, seed=11, overwrite=True)
            art_dir = tmp_path / "artifacts"
            report = run_training_pipeline(
                data_dirs=[psv_dir],
                artifacts_dir=art_dir,
                rnn_epochs=3,
                rnn_hidden_dim=16,
                seed=11,
            )
            self.assertIn("ensemble", report["test_metrics"])
            self.assertGreater(report["test_metrics"]["ensemble"]["auroc"], 0.65)

            engine = SepsisInferenceEngine.load(art_dir)
            patients = load_psv_directory(psv_dir, auto_generate_synthetic=False)
            res = engine.score_patient(patients[0].df, patient_id=patients[0].patient_id)
            self.assertEqual(len(res.active_prob), len(patients[0].df))
            self.assertEqual(len(res.shap_explanations), len(patients[0].df))


if __name__ == "__main__":
    unittest.main()
