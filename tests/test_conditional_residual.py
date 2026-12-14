"""Synthetic tests for EXP-013 direction, calibration, Type fallback, and UID handling."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import experiment_conditional_residual as experiment
import experiment_residual_evaluation as evaluation
import experiment_residual_models as models
from experiment_calibration_models import mask, signature
from experiment_calibration_nested import hold_calibration
from preprocess import BASE_FEATURES, NUMERIC, ProcessFeatures


def _fixture(size=180):
    rng = np.random.default_rng(73)
    air = rng.normal(300, 1, size)
    torque = rng.normal(40, 6, size)
    frame = pd.DataFrame({"Type": np.resize(["L", "M", "H"], size),
                          models.AIR: air, models.TEMP: air + rng.normal(10, 0.7, size),
                          models.RPM: 2200 - 15 * torque + rng.normal(0, 20, size),
                          models.TORQUE: torque, models.WEAR: rng.integers(0, 200, size)},
                         index=pd.Index(np.arange(size) + 100))
    frame[NUMERIC] = ProcessFeatures().transform(frame[BASE_FEATURES])[NUMERIC]
    return frame.assign(UID=frame.index, **{evaluation.TARGET: (torque > 47).astype(int)})


class ResidualExperimentsTests(unittest.TestCase):
    def test_one_and_two_sided_tails_use_inclusive_ties_and_uid_tiebreak(self):
        x = np.array([0, 1, 1, 2])
        y = np.array([-3, 1, 3, 3])
        high = models.directional_tail(x, y, "upper")
        low = models.directional_tail(x, y, "lower")
        both = models.directional_tail(x, y, "two_sided")
        np.testing.assert_allclose(high, -np.log([1, 0.8, 0.2, 0.2]))
        np.testing.assert_allclose(low, -np.log([0.2, 0.8, 1, 1]))
        np.testing.assert_allclose(both, -np.log([0.4, 1, 0.4, 0.4]))
        np.testing.assert_array_equal(mask([6, 5, 4, 3], both), [False, False, False, True])

    def test_midrank_smoothing_keeps_ties_and_order(self):
        actual = models.smooth_ecdf([0, 1, 1, 2], [-1, 0, 1, 1, 2, 3])
        np.testing.assert_allclose(actual, [0.1, 0.2, 0.5, 0.5, 0.8, 0.9])
        with self.assertRaises(ValueError):
            models.smooth_ecdf([], [1])
        with self.assertRaises(ValueError):
            models.directional_tail([1, 2], [np.nan], "upper")

    def test_split_and_regression_fit_ignore_labels_and_held_rows(self):
        frame = _fixture()
        train, held = frame.iloc[:150], frame.iloc[150:]
        with patch.object(models, "fit_residual", wraps=models.fit_residual) as fit:
            scores, _, _, details, _, split = models.bank(
                train, held, 9, detailed=True, residuals=[("R1", "linear")], conditional=False)
        fit_rows, calibration = hold_calibration(train, 9)
        self.assertEqual(split["fit_uid_sha256"], signature(fit_rows.index))
        self.assertEqual(split["calibration_uid_sha256"], signature(calibration.index))
        actual_fit = fit.call_args.args[0]
        self.assertNotIn(evaluation.TARGET, actual_fit)
        self.assertTrue(actual_fit.index.equals(fit_rows.index))
        self.assertTrue(actual_fit.index.intersection(calibration.index.union(held.index)).empty)
        rescored, *_ = models.bank(train.drop(columns=evaluation.TARGET), held.iloc[::-1], 9,
                                   residuals=[("R1", "linear")], conditional=False)
        np.testing.assert_array_equal(scores["R1:linear:absolute"], rescored["R1:linear:absolute"][::-1])
        self.assertEqual(len(details[("R1", "linear")]["residual"]), len(held))

    def test_all_regressors_and_bounded_quantile_intervals(self):
        frame = _fixture()
        train, calibration, held = frame.iloc[:100], frame.iloc[100:150], frame.iloc[150:]
        for method in models.METHODS:
            fitted = models.fit_residual(train, "R4", method)
            raw, data, _ = models.residual_profile(fitted, calibration, held)
            self.assertTrue(all(np.isfinite(v).all() for v in raw.values()))
            np.testing.assert_allclose(data["residual"], raw["upper"])
            np.testing.assert_allclose(-data["residual"], raw["lower"])
            self.assertTrue(np.all(data["low"] <= data["high"]))

    def test_type_sparse_or_unknown_uses_pooled_method_reference(self):
        frame = _fixture(230)
        fit = frame.iloc[:150].assign(Type="L")
        calibration = frame.iloc[150:200].assign(Type="L")
        held = frame.iloc[200:].copy()
        held["Type"] = np.resize(["M", "?", "L"], len(held))
        scored, status, _ = models.type_scores(fit, calibration, held)
        np.testing.assert_array_equal(status[:3], ["pooled_insufficient_type", "pooled_unknown_type", "type_specific"])
        pooled_only, _, _ = models.type_scores(fit, calibration, held.iloc[:2])
        for name in evaluation.TYPES:
            np.testing.assert_array_equal(scored[name][:2], pooled_only[name])
        quota = evaluation._candidate_allocations(held, scored["C1"], 0.05)
        self.assertEqual(quota.sum(), mask(held.UID, scored["C1"]).sum())

    def test_overlapping_uid_fails_before_scoring_and_output_cannot_be_overwritten(self):
        frame = _fixture()
        with self.assertRaisesRegex(ValueError, "disjoint"):
            models.bank(frame.iloc[:100], frame.iloc[99:], 8)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / experiment.DESTINATION
            output.mkdir(parents=True)
            sentinel = output / "report.md"
            sentinel.write_bytes(b"old report")
            with self.assertRaises(FileExistsError):
                experiment.run(root)
            self.assertEqual(sentinel.read_bytes(), b"old report")
            with self.assertRaises(ValueError):
                experiment.run(root, output_name="../protected")

    def test_selector_receives_only_inner_held_labels(self):
        frame = _fixture()
        train = frame.iloc[:150]

        def score(fit, held, seed, **kwargs):
            self.assertTrue(fit.index.intersection(held.index).empty)
            self.assertTrue(held.index.isin(train.index).all())
            names = ["R1:linear:absolute", "D4", *evaluation.TYPES, *evaluation.COMPLEMENTS[:3]]
            return {name: np.arange(len(held)) for name in names}, {}, [], {}, None, {}

        with patch.object(evaluation, "bank", side_effect=score) as mocked:
            _, choice, rows, _ = evaluation.select(train, 723, {"seed": 42, "fold": 1})
        self.assertEqual(mocked.call_count, 3)
        self.assertEqual(sum(r["stage"] == "integration" for r in rows), 16)
        self.assertIn(choice["weight"], evaluation.WEIGHTS)


if __name__ == "__main__":
    unittest.main()