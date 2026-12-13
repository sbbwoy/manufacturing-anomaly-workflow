"""Synthetic checks for nested selection, Autoencoder isolation, and fixed-fold diagnostics."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import experiment_model_comparison as exp
from experiment_model_comparison_ae import AESettings, contribution_ratios, fit_autoencoder
from experiment_model_comparison_report import summarize
from preprocess import BASE_FEATURES, PROCESS


def _data():
    i = np.arange(105)
    return pd.DataFrame({
        "Type": np.array(["L", "M", "H"])[i % 3],
        **dict(zip(PROCESS, (298 + i % 17 / 10, 308 + i % 19 / 11, 1450 + i * 13 % 74,
                             33 + i % 25, i * 2))),
        "UID": i + 200, "source_row": i,
        "split": np.where(i < 75, "train", "validation"),
        exp.TARGET: (i % 5 == 0).astype(int),
    })


requires_torch = unittest.skipUnless(find_spec("torch"), "PyTorch CPU experiment environment required")


class ModelComparisonTests(unittest.TestCase):
    def test_inner_selection_prefers_f2_and_consistency_within_ap_margin(self):
        data = pd.DataFrame([
            [0, 0.01, "scale", 0.4500, 0.1, 0.15, 0.1],
            [0, 0.01, "scale", 0.4500, 0.1, 0.15, 0.1],
            [1, 0.03, "scale", 0.4500, 0.3, 0.25, 0.3],
            [1, 0.03, "scale", 0.4488, 0.3, 0.25, 0.3],
            [2, 0.05, "0.1", 0.4493, 0.3, 0.25, 0.3],
            [2, 0.05, "0.1", 0.4493, 0.3, 0.25, 0.3],
            [3, 0.10, "1.0", 0.4400, 0.9, 0.9, 0.9],
            [3, 0.10, "1.0", 0.4400, 0.9, 0.9, 0.9],
        ], columns=["grid", "nu", "gamma", "ap", "f2", "precision_at_k", "recall_at_k"])
        chosen = exp._select(data)
        self.assertEqual(chosen["grid"], 2)
        self.assertEqual(chosen["short_list_size"], 3)
        self.assertAlmostEqual(chosen["inner_ap_gap"], 0.0007)

    def test_inner_preprocessing_fit_excludes_held_rows_and_label_columns(self):
        train = _data().iloc[:75]
        fitter, prep = exp._fit_model, exp._prepare
        observed = []

        def prepare(variant, fit_rows, validation):
            self.assertFalse(set(fit_rows.UID) & set(validation.UID))
            self.assertEqual(set(fit_rows.UID) | set(validation.UID), set(train.UID))
            matrix, transformed = prep(variant, fit_rows, validation)
            np.testing.assert_allclose(matrix.mean(axis=0), 0, atol=1e-12)
            observed.extend(validation.UID)
            return matrix, transformed

        with (patch.object(exp, "NUS", (0.05, 0.1)), patch.object(exp, "GAMMAS", ("scale", 0.125)),
              patch.object(exp, "_prepare", side_effect=prepare),
              patch.object(exp, "_fit_model", wraps=fitter) as model):
            tuning, chosen = exp._tune("A5", train, 4201)
        self.assertEqual(sorted(observed), sorted(train.UID))
        self.assertEqual(chosen["inner_fits"], 12)
        self.assertEqual(tuning.selected.sum(), 3)
        for call in model.call_args_list:
            self.assertEqual(call.args[1].shape, (50, 8))
            self.assertEqual(call.args[2].shape, (25, 8))
            self.assertEqual(set(call.kwargs), {"nu", "gamma"})

    @requires_torch
    def test_autoencoder_repeat_has_same_epoch_trace_and_ignores_outer_rows_for_stopping(self):
        data = _data()
        train, held = data.iloc[:75][BASE_FEATURES], data.iloc[75:][BASE_FEATURES]
        settings = AESettings(max_epochs=5, patience=2)
        a, names, history_a, *_ = fit_autoencoder(train, held, "A5", 42, 4201, settings)
        b, _, history_b, *_ = fit_autoencoder(train, held, "A5", 42, 4201, settings)
        changed = held.assign(**{PROCESS[3]: held[PROCESS[3]] + 100})
        c, _, history_c, *_ = fit_autoencoder(train, changed, "A5", 42, 4201, settings)
        self.assertEqual(a.shape, (30, 8))
        self.assertEqual(len(names), 8)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))
        self.assertEqual(history_a, history_b)
        self.assertEqual(history_a, history_c)
        self.assertEqual({r["validation_rows"] for r in history_a if r["phase"] == "early_stop"}, {15})
        self.assertEqual({r["train_rows"] for r in history_a if r["phase"] == "refit"}, {75})

    def test_contribution_ratios_and_jaccard(self):
        errors = np.array([[0.0, 0.0], [2.0, 6.0]])
        np.testing.assert_allclose(contribution_ratios(errors), [[0, 0], [0.25, 0.75]])
        a, b = np.array([True, True, False]), np.array([False, True, True])
        self.assertAlmostEqual(exp._jaccard(a, b), 1 / 3)
        self.assertEqual(exp._jaccard(a, a), 1)

    @requires_torch
    def test_outer_smoke_reuses_rows_preserves_reference_population_and_pairs(self):
        data = _data()
        train, held = data.iloc[:75], data.iloc[75:]
        settings = AESettings(max_epochs=2, patience=1)
        with patch.object(exp, "NUS", (0.05,)), patch.object(exp, "GAMMAS", ("scale", 0.125)):
            one, two = [exp._outer(v, 42, 1, train, held, 0.11224489795918376, settings)
                        for v in exp.CONFIGS]
        result = {k: pd.concat([one[k], two[k]], ignore_index=True) for k in one}
        folds = result["fold_metrics"]
        self.assertEqual(len(folds), 26)
        self.assertTrue(folds.candidates.eq(2).all())
        self.assertTrue(folds.loc[folds.model.eq("ae01"), "fit_rows"].eq(75).all())
        self.assertTrue(folds.loc[folds.model.eq("ae02"), "fit_rows"].eq(60).all())
        self.assertTrue(result["candidate_stability"].eval_rows.eq(30).all())
        self.assertEqual(len(result["candidate_stability"]), 54)
        trace = result["ae_training_history"]
        self.assertEqual(set(trace.loc[trace.phase.eq("refit") & trace.model.eq("ae02"), "train_rows"]), {60})
        prior_folds = folds.loc[folds.model.eq(exp.DEFAULT)].copy()
        prior_folds["gamma"] = prior_folds.effective_gamma
        prior_scores = result["oof_scores"].loc[lambda df: df.model.eq(exp.DEFAULT)]
        self.assertEqual(exp._verify_baselines(folds, result["oof_scores"], prior_folds, prior_scores),
                         {"A0": 0, "A5": 0})
        with self.assertRaisesRegex(ValueError, "held rows or candidates"):
            exp._verify_baselines(folds, result["oof_scores"], prior_folds,
                                  prior_scores.assign(candidate=~prior_scores.candidate))
        report = summarize(result)
        self.assertEqual(set(report["paired_deltas"].contrast),
                         {"baseline", "type_removal_fixed_gamma", "gamma_change_fixed_features"})
        averaged = report["aggregate_metrics"]
        self.assertEqual(set(averaged.loc[averaged.model.eq("ae02"), "comparison_group"]), {"label_reference"})
        self.assertTrue(averaged["count"].eq(1).all())

    def test_run_blocks_tampering_and_preserves_existing_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            inputs = exp._inputs(root)
            for group in inputs:
                for path in group.values():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("synthetic", encoding="utf-8")
            with patch.object(exp.baseline, "_load_inputs") as load:
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    exp.run(root)
                load.assert_not_called()
            output = root / exp.DESTINATION
            output.mkdir(parents=True)
            existing = output / "summary.json"
            existing.write_text("sentinel", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                exp.run(root)
            self.assertEqual(existing.read_text(encoding="utf-8"), "sentinel")


if __name__ == "__main__":
    unittest.main()
