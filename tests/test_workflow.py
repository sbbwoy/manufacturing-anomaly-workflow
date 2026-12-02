"""Synthetic workflow checks using the frozen production bundle and unlabeled rows."""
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
        for name in ("predictions.csv", "candidates.csv", "summary.json"):
            self.assertEqual((self.output/name).read_bytes(), (self.root/"again"/name).read_bytes())
        self.assertNotEqual(self.cli().returncode, 0)
        self.assertTrue(list(self.root.glob("review.failed.*.log")))

    def test_empty_groups(self):
        for index, threshold in enumerate([1e9, -1e9]):
            settings = json.loads(wf.DEFAULT_CONFIG.read_text())
            for key in ("model_path", "preprocessor_path"):
                settings[key] = str(wf.DEFAULT_CONFIG.parent / settings[key])
            source = self.root / "threshold.json"
            source.write_text(json.dumps({"quantile": .95, "thresholds": {"one_class_svm": threshold}}))
            settings["threshold_source"] = str(source)
            config = self.root / "config.json"
            config.write_text(json.dumps(settings))
            output = self.root / str(index)
            summary = wf.run(self.input, output, config)
            self.assertEqual(summary["candidates"], index * 2)
            self.assertEqual(len(pd.read_csv(output / "candidates.csv")), index * 2)

    def test_invalid_inputs(self):
        for frame in [self.frame.iloc[:0], self.frame.drop(columns="UID"), self.frame.assign(UID=1),
                      self.frame.assign(Type="X"), self.frame.assign(**{wf.PROCESS[0]: np.nan}),
                      self.frame.assign(**{wf.PROCESS[1]: np.inf}), self.frame.assign(**{wf.PROCESS[2]: "bad"})]:
            frame.to_csv(self.input, index=False)
            with self.assertRaises(ValueError):
                wf.run(self.input, self.output)
            self.assertFalse(self.output.exists())

    def test_protected_inputs_and_invalid_bundle(self):
        for path in [wf.ROOT/"data/ai4i2020.csv", wf.ROOT/"artifacts/preprocessing/test_features.csv",
                     wf.ROOT/"artifacts/final_holdout/summary.json"]:
            with patch.object(wf, "_sha256", side_effect=AssertionError), self.assertRaises(ValueError):
                wf.run(path, self.output)
        config = self.root / "settings.json"
        with self.assertRaises(FileNotFoundError):
            wf.run(self.input, self.output, config)
        settings = json.loads(wf.DEFAULT_CONFIG.read_text())
        for key in ("model_path", "preprocessor_path", "threshold_source"):
            settings[key] = str(wf.DEFAULT_CONFIG.parent / settings[key])
        for changes in [{"model_path": "missing"}, {"preprocessor_path": "missing"},
                        {"model_sha256": "bad"}, {"threshold_source": "missing"}, {"validation_quantile": .5}]:
            config.write_text(json.dumps(settings | changes))
            with self.assertRaises((ValueError, FileNotFoundError)):
                wf.run(self.input, self.output, config)
            self.assertFalse(self.output.exists())
