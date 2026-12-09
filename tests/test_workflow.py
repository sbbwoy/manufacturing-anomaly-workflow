"""Synthetic workflow checks using the frozen production bundle and unlabeled rows."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.svm import OneClassSVM

import run_workflow as wf


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.input = self.root / "incoming.csv"
        self.output = self.root / "review"
        self.frame = pd.DataFrame({"UID": [23, 7], "Product ID": ["001", "002"], "Type": ["L", "H"],
                                   **dict(zip(wf.PROCESS, [[299., 309.], [310., 320.], [1500, 2500],
                                                           [40., 60.], [100, 250]]))})
        self.frame.to_csv(self.input, index=False)

    def cli(self):
        return subprocess.run([sys.executable, str(wf.ROOT / "run_workflow.py"), "--input",
                               str(self.input), "--output", str(self.output)], capture_output=True)

    def bundle_settings(self):
        settings = json.loads(wf.DEFAULT_CONFIG.read_text())
        for key in ("model_path", "preprocessor_path", "threshold_source"):
            settings[key] = str(wf.DEFAULT_CONFIG.parent / settings[key])
        return settings

    def failure_details(self, label):
        log, = self.root.glob("review.failed.*.log")
        prefix = f"{label}: "
        return json.loads(next(line[len(prefix):] for line in log.read_text(encoding="utf-8").splitlines()
                               if line.startswith(prefix)))

    def test_cli_reproducible_scores_and_trace(self):
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = {"predictions.csv", "candidates.csv", "summary.json", "scores.png",
                    "process.png", "report.md", "run.log"}
        self.assertEqual({p.name for p in self.output.iterdir()}, expected)
        pred = pd.read_csv(self.output / "predictions.csv", dtype={"Product ID": str})
        self.assertEqual(pred.UID.tolist(), [23, 7])
        self.assertEqual(pred.csv_row.tolist(), [2, 3])
        self.assertEqual(pred["Product ID"].tolist(), ["001", "002"])
        pipeline, model, cutoff, _, _ = wf._load(wf.DEFAULT_CONFIG)
        scores = -model.decision_function(pipeline.transform(self.frame[wf.BASE_FEATURES]))
        np.testing.assert_allclose(pred.anomaly_score, scores)
        np.testing.assert_array_equal(pred.is_candidate, scores >= cutoff)
        def reject(*args, **kwargs):
            raise AssertionError("Unexpected training or threshold fitting")
        with patch.object(Pipeline, "fit", reject), patch.object(OneClassSVM, "fit", reject), patch.object(np, "quantile", reject):
            wf.run(self.input, self.root / "again")
        again = self.root / "again"
        original = {name: (self.output / name).read_bytes() for name in expected}
        for name in ("predictions.csv", "candidates.csv", "scores.png", "process.png"):
            self.assertEqual(original[name], (again / name).read_bytes())
        summary = json.loads(original["summary.json"])
        repeated = json.loads((again / "summary.json").read_bytes())
        for run in (summary, repeated):
            self.assertGreater(run.pop("elapsed_seconds"), 0)
        self.assertEqual(summary, repeated)
        quality = summary["input_quality"]
        self.assertEqual(quality["missing_rate"]["denominator"], 16)
        self.assertEqual(quality["missing_rate"]["value"], 0)
        self.assertEqual(quality["out_of_range_rate"]["status"], "not_evaluated")
        self.assertIsNone(quality["out_of_range_rate"]["value"])
        self.assertEqual(summary["candidate_rate"]["denominator"], 2)
        self.assertEqual({item["status"] for item in summary["integrity"].values()}, {"verified"})
        report = (self.output / "report.md").read_text(encoding="utf-8")
        for term in ("결측률", "범위 이탈률 — 미평가", "후보 비율", "SHA-256 검증 통과", "실행 시간"):
            self.assertIn(term, report)
        self.assertEqual(
            [line for line in report.splitlines() if not line.startswith("- 실행 시간")],
            [line for line in (again / "report.md").read_text(encoding="utf-8").splitlines()
             if not line.startswith("- 실행 시간")],
        )
        self.assertNotEqual(self.cli().returncode, 0)
        self.assertTrue(list(self.root.glob("review.failed.*.log")))
        self.assertEqual({path.name: path.read_bytes() for path in self.output.iterdir()}, original)

    def test_empty_groups(self):
        for index, threshold in enumerate([1e9, -1e9]):
            settings = self.bundle_settings()
            source = self.root / "threshold.json"
            source.write_text(json.dumps({"quantile": .95, "thresholds": {"one_class_svm": threshold}}))
            settings["threshold_source"] = str(source)
            settings["threshold_source_sha256"] = wf._sha256(source)
            config = self.root / "config.json"
            config.write_text(json.dumps(settings))
            output = self.root / str(index)
            summary = wf.run(self.input, output, config)
            self.assertEqual(summary["candidates"], index * 2)
            self.assertEqual(summary["candidate_rate"]["value"], index)
            self.assertEqual(len(pd.read_csv(output / "candidates.csv")), index * 2)

    def test_invalid_inputs(self):
        for frame in [self.frame.iloc[:0], self.frame.drop(columns="UID"), self.frame.assign(UID=1),
                      self.frame.assign(Type="X"), self.frame.assign(**{wf.PROCESS[0]: np.nan}),
                      self.frame.assign(**{wf.PROCESS[1]: np.inf}), self.frame.assign(**{wf.PROCESS[2]: "bad"}),
                      self.frame.assign(csv_row="bad")]:
            frame.to_csv(self.input, index=False)
            with self.assertRaises(ValueError):
                wf.run(self.input, self.output)
            self.assertFalse(self.output.exists())

    def test_quality_diagnostics_for_failed_input(self):
        column = wf.PROCESS[0]
        bad = self.frame.drop(columns="UID").assign(**{column: ["", "   "]})
        bad.to_csv(self.input, index=False)
        result = self.cli()
        self.assertEqual(result.returncode, 1)
        quality = self.failure_details("Input quality")
        self.assertEqual(quality["missing_columns"], ["UID"])
        self.assertEqual(quality["missing_cells_by_column"][column], 2)
        self.assertEqual(quality["missing_rate"]["numerator"], 2)
        self.assertEqual(quality["missing_rate"]["denominator"], 14)
        self.assertAlmostEqual(quality["missing_rate"]["value"], 2 / 14)
        self.assertFalse(self.output.exists())

    def test_malformed_csv_and_staged_failure(self):
        with self.input.open("a", encoding="utf-8") as stream:
            stream.write('"unclosed')
        with self.assertRaisesRegex(ValueError, "Malformed CSV at line 4"):
            wf.run(self.input, self.output)
        self.assertEqual(self.failure_details("Input quality")["missing_rate"]["status"], "not_evaluated")
        self.frame.to_csv(self.input, index=False)
        with patch.object(wf, "plot_process_distributions", side_effect=OSError("plot failed")):
            with self.assertRaisesRegex(OSError, "plot failed"):
                wf.run(self.input, self.output)
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.root.rglob("predictions.csv")))
        self.assertFalse(list(self.root.rglob("candidates.csv")))

    def test_tampered_threshold_rejected_before_deserialization_or_scoring(self):
        settings = self.bundle_settings()
        source = self.root / "threshold.json"
        original = Path(settings["threshold_source"]).read_bytes()
        source.write_bytes(original + b" ")
        settings["threshold_source"] = str(source)
        config = self.root / "config.json"
        config.write_text(json.dumps(settings))
        with patch.object(wf.joblib, "load", side_effect=AssertionError), \
                patch.object(wf, "_score_model", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "Incompatible threshold_source hash"):
                wf.run(self.input, self.output, config)
        check = self.failure_details("Integrity")["threshold_source"]
        self.assertEqual(check, {"status": "failed", "expected": hashlib.sha256(original).hexdigest(),
                                 "actual": wf._sha256(source)})
        self.assertFalse(self.output.exists())

    def test_protected_inputs_and_invalid_bundle(self):
        for path in [wf.ROOT/"data/ai4i2020.csv", wf.ROOT/"artifacts/preprocessing/test_features.csv",
                     wf.ROOT/"artifacts/final_holdout/summary.json"]:
            with patch.object(wf, "_sha256", side_effect=AssertionError), self.assertRaises(ValueError):
                wf.run(path, self.output)
        config = self.root / "settings.json"
        with self.assertRaises(FileNotFoundError):
            wf.run(self.input, self.output, config)
        settings = self.bundle_settings()
        for changes in [{"model_path": "missing"}, {"preprocessor_path": "missing"},
                        {"model_sha256": "bad"}, {"threshold_source": "missing"}, {"validation_quantile": .5}]:
            config.write_text(json.dumps(settings | changes))
            with self.assertRaises((ValueError, FileNotFoundError)):
                wf.run(self.input, self.output, config)
            self.assertFalse(self.output.exists())
