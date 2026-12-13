"""Synthetic checks for development-only baseline reproduction and diagnostics."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import joblib
import numpy as np
import pandas as pd

import experiment_baseline_diagnostics as exp
from preprocess import PROCESS


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.paths = exp._paths(self.root)
        self.output = self.root / exp.DESTINATION
        for path in self.paths.values():
            path.parent.mkdir(parents=True, exist_ok=True)

        rows = np.arange(50)
        types = np.array(["L", "M", "H"])
        data = pd.DataFrame({
            "Type": types[rows % 3],
            **dict(zip(PROCESS, (298 + rows / 25, 308 + rows / 18, 1400 + rows * 3,
                                     35 + rows / 10, rows * 2))),
        })
        prep = exp.build_preprocessor().fit(data.iloc[:30])
        joblib.dump(prep, self.paths["preprocessor.joblib"])

        def tracking(index, split):
            return pd.DataFrame({
                "UID": index + 100, "Product ID": ["M999" if i == 44 else f"{data.Type[i]}{i}"
                                                   for i in index],
                exp.TARGET: (index % 5 == 0).astype(int), "source_row": index,
                "csv_row": index + 2, "label_disagreement": np.isin(index, [1, 35, 44]),
                "split": split,
            })

        for split, index in zip(exp.SPLITS, (rows[:30], rows[30:])):
            features = pd.DataFrame(prep.transform(data.iloc[index]), columns=exp.FEATURES)
            features.to_csv(self.paths[f"{split}_features.csv"], index=False)
            tracking(index, split).to_csv(self.paths[f"{split}_tracking.csv"], index=False)

        saved = tracking(rows[30:], "validation")
        for column in exp.SCORE_COLUMNS.values():
            saved[column] = np.arange(len(saved), dtype=float)
        saved.to_csv(self.paths["validation_scores.csv"], index=False)
        self.prior = {
            "input_sha256": {},
            "results": {model: exp._evaluate_model(saved[exp.TARGET], saved[column])[0]
                        for model, column in exp.SCORE_COLUMNS.items()},
        }
        self.pins = self._pin()

    def _pin(self):
        for name, path in self.paths.items():
            if name not in exp.FIXTURE_HASHES:
                self.prior["input_sha256"][name] = exp._sha256(path)
        self.paths["summary.json"].write_text(json.dumps(self.prior), encoding="utf-8")
        return {name: exp._sha256(self.paths[name]) for name in exp.FIXTURE_HASHES}

    def _run(self):
        with patch.object(exp, "FIXTURE_HASHES", self.pins):
            return exp.run(self.root)

    def test_synthetic_run_and_output_preservation(self):
        summary = self._run()
        self.assertEqual(len(list(self.output.iterdir())), 9)
        self.assertEqual(len(summary["integrity"]["allowed_artifact_reads"]), 7)
        self.assertTrue(summary["integrity"]["inputs_unchanged"])
        self.assertEqual(summary["integrity"]["protected_open_attempts"], 0)
        self.assertEqual(summary["splits"]["validation"]["prefix_mismatches"], 1)
        folds = pd.read_csv(self.output / "fold_metrics.csv")
        self.assertEqual(len(folds), 15)
        self.assertTrue(folds.candidates.eq(1).all())
        self.assertTrue(folds.fit_rows.eq(40).all())
        manifest = pd.read_csv(self.output / "fold_manifest.csv")
        self.assertEqual(len(manifest), 150)
        self.assertFalse(manifest.duplicated(["seed", "UID"]).any())
        self.assertFalse(manifest.duplicated(["seed", "source_row"]).any())
        self.assertTrue(manifest.groupby(["seed", "fold"]).size().eq(10).all())
        oof = pd.read_csv(self.output / "oof_scores.csv")
        self.assertTrue(oof[manifest.columns].equals(manifest))
        sensitivity = pd.read_csv(self.output / "label_sensitivity.csv")
        original, dropped, swapped = sensitivity[sensitivity.scope.eq("validation")].itertuples()
        self.assertEqual((original.rows, dropped.rows, swapped.rows), (20, 18, 20))
        self.assertEqual((original.positives, dropped.positives, swapped.positives), (4, 3, 4))
        snapshot = {p: exp._sha256(p) for p in self.output.iterdir()}
        with self.assertRaises(FileExistsError):
            self._run()
        self.assertEqual(snapshot, {p: exp._sha256(p) for p in self.output.iterdir()})

    def test_tampering_is_detected_before_deserialization(self):
        self.paths["train_features.csv"].write_text("tampered\n", encoding="utf-8")
        with patch.object(exp.joblib, "load") as load, self.assertRaisesRegex(ValueError, "SHA-256"):
            self._run()
        load.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_duplicate_and_cross_split_identity_are_rejected(self):
        path = self.paths["validation_tracking.csv"]
        tracking = pd.read_csv(path)
        for column, value, expected in (
            ("UID", tracking.UID.iloc[1], "duplicate UID"),
            ("UID", 100, "overlapping UID"),
            ("source_row", 0, "overlapping source_row"),
        ):
            with self.subTest(column=column, expected=expected):
                altered = tracking.copy()
                altered.loc[0, column] = value
                if column == "source_row":
                    altered.loc[0, "csv_row"] = value + 2
                altered.to_csv(path, index=False)
                self.pins = self._pin()
                with self.assertRaisesRegex(ValueError, expected):
                    self._run()
                self.assertFalse(self.output.exists())

    def test_invalid_features_fail_before_output(self):
        path = self.paths["train_features.csv"]
        features = pd.read_csv(path)
        missing = features.copy()
        missing.iloc[0, -1] = np.nan
        extra = features.assign(TWF=0)
        for altered in (features.iloc[:0], features.iloc[:, :-1], missing, extra):
            altered.to_csv(path, index=False)
            self.pins = self._pin()
            with self.assertRaisesRegex(ValueError, "feature schema|nonfinite"):
                self._run()
            self.assertFalse(self.output.exists())

    def test_protected_open_is_blocked_before_any_content_is_read(self):
        targets = ["data/ai4i2020.csv", "artifacts/preprocessing/test_features.csv",
                   "artifacts/preprocessing/test_tracking.csv",
                   "artifacts/preprocessing/split_manifest.csv",
                   "artifacts/ocsvm_final_holdout/summary.json"]
        for target in targets:
            with self.subTest(target=target):
                with patch.object(exp, "_saved_validation",
                                  side_effect=lambda *_: (self.root / target).read_bytes()):
                    with self.assertRaisesRegex(PermissionError, "Unapproved"):
                        self._run()
                self.assertFalse(self.output.exists())
        monitor = exp._AccessAudit(self.root, self.paths.values())
        with self.assertRaises(PermissionError):
            monitor("open", (self.paths["train_features.csv"], "w", os.O_WRONLY))

    def test_tie_break_uses_numeric_uid_and_ceil(self):
        frame = pd.DataFrame({"UID": [200, 35, 7] + list(range(400, 418)),
                              "score": [2.0] * 3 + [1.0] * 18})
        self.assertEqual(frame.loc[exp._top_candidates(frame), "UID"].tolist(), [35, 7])

    def test_fold_fit_uses_training_rows_and_no_labels(self):
        original = exp.build_preprocessor
        preprocessors = []

        def build():
            preprocessor = Mock(wraps=original())
            preprocessors.append(preprocessor)
            return preprocessor

        with (patch.object(exp, "build_preprocessor", side_effect=build),
              patch.object(exp, "OneClassSVM") as svm):
            model = svm.return_value
            model.fit.return_value = model
            model.decision_function.return_value = np.arange(10)
            self._run()
        self.assertEqual(len(preprocessors), 15)
        self.assertEqual(model.fit.call_count, 15)
        for prep, call in zip(preprocessors, model.fit.call_args_list, strict=True):
            fit_rows, = prep.fit_transform.call_args.args
            held_rows, = prep.transform.call_args.args
            self.assertEqual(len(fit_rows), 40)
            self.assertEqual(len(held_rows), 10)
            self.assertTrue(fit_rows.index.intersection(held_rows.index).empty)
            self.assertEqual(list(fit_rows.columns), exp.BASE_FEATURES)
            fitted, = call.args
            self.assertFalse(call.kwargs)
            self.assertEqual(fitted.shape, (40, len(exp.FEATURES)))

    def test_input_change_during_run_prevents_publication(self):
        diagnose = exp._diagnose

        # Change the hash reported at verification without modifying any real input.
        target = self.paths["validation_scores.csv"]
        original_hash = exp._sha256

        def hash_after_diagnostics(path):
            if path == target and diagnosed:
                return "different"
            return original_hash(path)

        diagnosed = False

        def diagnosed_once(*args):
            nonlocal diagnosed
            result = diagnose(*args)
            diagnosed = True
            return result

        with (patch.object(exp, "_diagnose", side_effect=diagnosed_once),
              patch.object(exp, "_sha256", side_effect=hash_after_diagnostics),
              self.assertRaisesRegex(RuntimeError, "Input changed")):
            self._run()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
