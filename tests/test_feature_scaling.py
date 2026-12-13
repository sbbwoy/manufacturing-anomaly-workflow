"""Synthetic regression checks for frozen-fold feature and scaling comparisons."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

import experiment_feature_scaling as exp
from preprocess import BASE_FEATURES, NUMERIC, PROCESS, build_preprocessor


def _development():
    rows = np.arange(75)
    return pd.DataFrame({
        "Type": np.array(["L", "M", "H"])[rows % 3],
        **dict(zip(PROCESS, (298 + rows % 17 / 10, 307 + rows % 15 / 12,
                             1400 + (rows * 13) % 80, 33 + rows % 25, rows * 2))),
        "UID": rows + 1000,
        "source_row": rows,
        "split": np.where(rows < 55, "train", "validation"),
        exp.TARGET: (rows % 5 == 0).astype(int),
    })


class FeatureScalingTests(unittest.TestCase):
    def test_exact_feature_sets_and_unscaled_type(self):
        data = _development()[BASE_FEATURES]
        expected = build_preprocessor().fit_transform(data)
        self.assertEqual(len(NUMERIC), 8)
        for variant, (_, omitted, with_type, _, _) in exp.VARIANTS.items():
            with self.subTest(variant=variant):
                prep = exp._preprocessor(variant)
                result = prep.fit_transform(data)
                names = prep.named_steps["columns"].get_feature_names_out()
                expected_numeric = [f"numeric__{feature}" for feature in NUMERIC if feature not in omitted]
                expected_type = exp.baseline.FEATURES[:3] if with_type else []
                self.assertEqual(list(names), expected_type + expected_numeric)
                if with_type:
                    np.testing.assert_array_equal(result[:, :3], expected[:, :3])
                if variant in ("A0", "B0"):
                    np.testing.assert_array_equal(result, expected)

    def test_type_scaling_uses_only_rows_of_same_training_type(self):
        train = pd.DataFrame({"Type": ["L", "M", "L", "M", "H"],
                              "value": [0.0, 100.0, 2.0, 120.0, 4.0]},
                             index=[9, 3, 12, 6, 18])
        held = pd.DataFrame({"Type": ["M", "L", "H"], "value": [130.0, 3.0, 4.0]})
        for scaler in (StandardScaler, RobustScaler):
            with self.subTest(scaler=scaler):
                prep = exp.TypeScaler(scaler).fit(train)
                np.testing.assert_allclose(prep.transform(held).ravel(), [2, 2, 0])
                np.testing.assert_allclose(prep.transform(train).ravel(), [-1, -1, 1, 1, 0])
                self.assertEqual(list(prep.get_feature_names_out()), ["value"])
                missing_h = exp.TypeScaler(scaler).fit(train.loc[train.Type.ne("H")])
                with self.assertRaisesRegex(ValueError, "absent.*H"):
                    missing_h.transform(held)
                for invalid in (train.iloc[:0], train.assign(Type=None)):
                    with self.assertRaisesRegex(ValueError, "nonempty.*known Type"):
                        exp.TypeScaler(scaler).fit(invalid)

    def test_manifest_rejects_duplicate_missing_or_inconsistent_assignments(self):
        data = _development()
        manifest, _, _ = exp.baseline._cross_validate(data)
        manifest = manifest.reset_index(drop=True)
        exp._validate_manifest(manifest, data)
        misassigned = manifest.copy()
        misassigned.loc[0, "source_row"] = -1
        for invalid in (pd.concat([manifest, manifest.iloc[:1]]), manifest.iloc[1:],
                        misassigned, manifest.assign(fold=6)):
            with self.assertRaisesRegex(ValueError, "manifest"):
                exp._validate_manifest(invalid, data)

    def test_folds_reproduce_baselines_and_use_identical_held_rows(self):
        data = _development()
        manifest, prior_metrics, prior_scores = exp.baseline._cross_validate(data)
        folds, scores, corr = exp._evaluate(manifest, data)
        stated = {metric: round(prior_metrics[metric].mean(), 6) for metric in exp.BASELINE_TARGETS}
        with patch.object(exp, "BASELINE_TARGETS", stated):
            matched = exp._verify_baselines(folds, scores, prior_metrics, prior_scores)
            self.assertEqual(matched, {"A0": 0.0, "B0": 0.0})
            wrong = prior_scores.assign(candidate=~prior_scores.candidate)
            with self.assertRaisesRegex(ValueError, "does not reproduce"):
                exp._verify_baselines(folds, scores, prior_metrics, wrong)
        self.assertEqual(len(folds), len(exp.VARIANTS) * 15)
        self.assertTrue(folds.candidates.eq(1).all())
        self.assertTrue(folds.fit_rows.eq(60).all())
        self.assertTrue(corr.fit_rows.eq(60).all())
        for _, group in scores.groupby("variant"):
            pd.testing.assert_frame_equal(group[manifest.columns].reset_index(drop=True),
                                          manifest.reset_index(drop=True))
        typed = exp._type_summary(scores)
        self.assertEqual(len(typed), len(exp.VARIANTS) * 3 * 3)
        self.assertTrue(typed.loc[typed.variant.eq("A0"), "ap_delta"].eq(0).all())

    def test_gamma_and_correlations_use_transformed_training_values_only(self):
        data = _development()
        train, holdout = data.iloc[:60], data.iloc[60:]
        for variant in ("A4", "B2", "B3", "B4"):
            with self.subTest(variant=variant):
                actual, gamma, width, pairs = exp._fit_fold(variant, train, holdout)
                matrix = exp._preprocessor(variant).fit_transform(train[BASE_FEATURES])
                self.assertAlmostEqual(gamma, 1 / (width * matrix.var()))
                perturbed = holdout.assign(**{PROCESS[3]: holdout[PROCESS[3]] + 100})
                _, changed_gamma, _, changed_pairs = exp._fit_fold(variant, train, perturbed)
                self.assertEqual(gamma, changed_gamma)
                self.assertEqual(pairs, changed_pairs)
                altered = train.assign(**{exp.TARGET: 1 - train[exp.TARGET], "UID": -train.UID})
                alternate, _, _, _ = exp._fit_fold(variant, altered, holdout)
                np.testing.assert_array_equal(actual, alternate)

    def test_paired_deltas_compare_matching_fold_and_report_seed_consistency(self):
        rows = []
        for variant in exp.VARIANTS:
            for seed in exp.baseline.SEEDS:
                for fold in range(1, 6):
                    value = fold / 100 + (0.1 if variant == "A1" and seed != 44 else 0)
                    rows.append({"variant": variant, "seed": seed, "fold": fold, "gamma": 1.0,
                                 **dict.fromkeys(exp.METRICS, value)})
        folds = pd.DataFrame(rows).sample(frac=1, random_state=11)
        paired = exp._paired(folds)
        self.assertEqual(len(paired), len(folds) * len(exp.METRICS))
        self.assertTrue(paired.loc[(paired.variant == "A1") & (paired.seed == 44), "delta"].eq(0).all())
        screen = exp._screen(exp._aggregate(paired, folds))
        self.assertEqual(screen["A1"], {"meets_mean_criteria": True, "seeds_meeting_criteria": [42, 43]})
        self.assertEqual(screen["B1"], {"meets_mean_criteria": False, "seeds_meeting_criteria": []})

    def test_run_refuses_reference_tampering_protected_opens_and_existing_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            sources, reference = exp._inputs(root)
            for path in [*sources.values(), *reference.values()]:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("synthetic", encoding="utf-8")
            with patch.object(exp.baseline, "_load_inputs") as load:
                with self.assertRaisesRegex(ValueError, "EXP-001 SHA-256 mismatch"):
                    exp.run(root)
                load.assert_not_called()
            hashes = {name: exp.baseline._sha256(reference[name]) for name in exp.REFERENCE_HASHES}
            for denied in ("data/ai4i2020.csv", "artifacts/preprocessing/split_manifest.csv",
                           "artifacts/preprocessing/test_tracking.csv", "artifacts/final_holdout/summary.json"):
                with (self.subTest(denied=denied), patch.object(exp, "REFERENCE_HASHES", hashes),
                      patch.object(exp.baseline, "_load_inputs",
                                   side_effect=lambda *_: (root / denied).read_bytes()),
                      self.assertRaisesRegex(PermissionError, "Unapproved")):
                    exp.run(root)
            output = root / exp.DESTINATION
            self.assertFalse(output.exists())
            output.mkdir(parents=True)
            report = output / "report.md"
            report.write_text("sentinel", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                exp.run(root)
            self.assertEqual(report.read_text(encoding="utf-8"), "sentinel")


if __name__ == "__main__":
    unittest.main()
