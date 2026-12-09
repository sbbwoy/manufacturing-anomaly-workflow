"""Exercise the separate one-shot entry point with synthetic artifacts only."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.svm import OneClassSVM

import evaluate_ocsvm_holdout as holdout
from preprocess import run as preprocess
from test_preprocess import sample


class OCSVMHoldoutTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.artifacts = self.root / "artifacts"
        self.preproc = self.artifacts / "preprocessing"
        self.output = self.artifacts / "ocsvm_final_holdout"
        self.ledger = self.artifacts / "ocsvm_final_holdout_execution.json"
        self.config_path = self.root / "config" / holdout.CONFIG.name
        self.config_path.parent.mkdir()
        raw = self.root / "synthetic.csv"
        sample().to_csv(raw, index=False)
        preprocess(raw, self.preproc)
        model_dir = self.artifacts / "unsupervised_comparison"
        model_dir.mkdir()
        train = pd.read_csv(self.preproc / "train_features.csv").to_numpy()
        model_path = model_dir / "one_class_svm.joblib"
        joblib.dump(OneClassSVM(nu=0.05).fit(train), model_path)
        self.source = self.artifacts / "threshold.json"
        self.source.write_text(json.dumps({"quantile": 0.95, "thresholds": {holdout.MODEL: holdout.THRESHOLD}}))
        validation = pd.read_csv(self.preproc / "validation_tracking.csv")
        validation[holdout.SCORE] = np.linspace(-1.0, 1.0, len(validation))
        validation.loc[0, holdout.SCORE] = holdout.THRESHOLD
        scores = model_dir / "validation_scores.csv"
        validation.to_csv(scores, index=False)
        preprocessor = self.preproc / "preprocessor.joblib"
        self.config = dict(
            model=holdout.MODEL, model_path=str(model_path), model_sha256=holdout._sha256(model_path),
            preprocessor_path=str(preprocessor), preprocessor_sha256=holdout._sha256(preprocessor),
            threshold_source=str(self.source), threshold_source_sha256=holdout._sha256(self.source),
            validation_quantile=0.95, threshold=holdout.THRESHOLD, expected_rows=len(validation),
            validation_scores_sha256=holdout._sha256(scores),
            preprocessing_summary_sha256=holdout._sha256(self.preproc / "summary.json"),
            test_input_sha256={name: holdout._sha256(self.preproc / name) for name in holdout.TEST_FILES},
        )
        self.write_config()

    def write_config(self):
        self.config_path.write_text(json.dumps(self.config), encoding="utf-8")

    def test_single_frozen_inference_and_saved_metrics(self):
        original = OneClassSVM.decision_function
        calls = []

        def predict(model, features):
            calls.append(len(features))
            return original(model, features)

        with patch.object(OneClassSVM, "decision_function", predict), \
                patch.object(OneClassSVM, "fit", side_effect=AssertionError("Unexpected fit")), \
                patch.object(Pipeline, "fit", side_effect=AssertionError("Unexpected fit")), \
                patch.object(Pipeline, "transform", side_effect=AssertionError("Expected saved features")), \
                patch.object(np, "quantile", side_effect=AssertionError("Unexpected threshold search")):
            result = holdout.run(self.config_path)
        self.assertEqual(calls, [20])
        self.assertEqual(result["decision_function_calls"], 1)
        self.assertEqual(result["metrics"]["Validation"]["candidate_fraction"], 11 / 20)
        predictions = pd.read_csv(self.output / "test_predictions.csv")
        errors = pd.read_csv(self.output / "test_errors.csv")
        test = result["metrics"]["Test"]
        self.assertEqual(test["fpr"], test["fp"] / (test["fp"] + test["tn"]))
        self.assertEqual(test["candidate_fraction"], predictions.is_candidate.mean())
        self.assertEqual(errors.UID.tolist(),
                         predictions.loc[predictions[holdout.TARGET].ne(predictions.is_candidate), "UID"].tolist())
        self.assertEqual(errors.error_type.eq("FP").sum(), test["fp"])
        self.assertEqual(errors.error_type.eq("FN").sum(), test["fn"])
        for name in ("pr_curve.png", "confusion_matrix.png"):
            self.assertTrue((self.output / name).read_bytes().startswith(b"\x89PNG"))
        self.assertEqual(json.loads(self.ledger.read_text())["status"], "completed")
        with patch.object(holdout, "_load", side_effect=AssertionError("No access on repeat")):
            with self.assertRaises(FileExistsError):
                holdout.run(self.config_path)

    def test_tampered_threshold_blocked_before_claim_or_test(self):
        self.source.write_bytes(self.source.read_bytes() + b" ")
        with patch.object(holdout, "load_split", side_effect=AssertionError("No Test")):
            with self.assertRaisesRegex(ValueError, "threshold_source hash"):
                holdout.run(self.config_path)
        self.assertFalse(self.ledger.exists())
        self.assertFalse(self.output.exists())

    def test_tracking_mismatch_keeps_failed_claim(self):
        path = self.preproc / "test_tracking.csv"
        tracking = pd.read_csv(path)
        tracking.loc[0, "UID"] = 999
        tracking.to_csv(path, index=False)
        self.config["test_input_sha256"][path.name] = holdout._sha256(path)
        self.write_config()
        with patch.object(holdout, "_score_model", side_effect=AssertionError("No inference")):
            with self.assertRaisesRegex(ValueError, "tracking disagrees"):
                holdout.run(self.config_path)
        record = json.loads(self.ledger.read_text())
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["decision_function_calls"], 0)
        self.assertFalse(self.output.exists())
        with self.assertRaises(FileExistsError):
            holdout.run(self.config_path)
