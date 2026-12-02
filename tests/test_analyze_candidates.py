"""Isolated validation review regression tests."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

import analyze_candidates as analysis
from preprocess import PROCESS, build_preprocessor
from train_models import FEATURES
from test_unsupervised_comparison import make_inputs


class CandidateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        pre = make_inputs(root)
        self.paths = [pre / path.name for path in analysis.INPUTS]
        scores, features, tracking, pipeline, provenance, metrics = self.paths
        frame = pd.read_csv(tracking)
        raw = pd.DataFrame({col: np.arange(32) + i for i, col in enumerate(PROCESS)})
        raw["Type"] = "M"
        fitted = build_preprocessor().fit(raw)
        joblib.dump(fitted, pipeline)
        pd.DataFrame(fitted.transform(raw), columns=FEATURES).to_csv(features, index=False)
        provenance.write_text(json.dumps({"input_sha256": {
            path.name: analysis._sha256(path) for path in (features, tracking)}}))
        for col in analysis.SCORE_COLUMNS.values():
            frame[col] = np.minimum(np.arange(32), 28)
        frame.to_csv(scores, index=False)
        pd.DataFrame({"model": list(analysis.SCORE_COLUMNS), "threshold": 28,
                      "flagged_rows": 4}).to_csv(metrics, index=False)
        self.out = root / "analysis"
        self.addCleanup(patch.stopall)
        patch.object(analysis, "INPUTS", self.paths).start()

    def test_ties_trace_and_original_units(self):
        original = pd.read_csv
        def allowed(path, **kwargs):
            self.assertIn(path, self.paths)
            return original(path, **kwargs)
        with patch.object(pd, "read_csv", allowed):
            analysis.run(self.out)
        result = original(self.out / "candidates.csv")
        self.assertEqual(result.source_row.tolist(), list(range(128, 132)))
        np.testing.assert_allclose(result[PROCESS[0]], np.arange(28, 32))
        with self.assertRaises(ValueError):
            analysis.run(self.out)
        with self.assertRaises(ValueError):
            analysis.run(self.out / "missing" / "output")

    def test_bad_scores(self):
        scores = self.paths[0]
        frame = pd.read_csv(scores)
        for bad in [frame.iloc[:0], frame.drop(columns=["UID"]),
                    frame.assign(UID=0), frame.assign(lof_anomaly_score=np.nan)]:
            bad.to_csv(scores, index=False)
            with self.assertRaises((ValueError, KeyError)):
                analysis.run(self.out)
            self.assertFalse(self.out.exists())
