"""No evaluation files or model predictions on generated data."""
import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
import synthetic_process as generator
import experiment_synthetic as simulation
import experiment_freeze as freeze
import freeze_publication as seal


class FreezeTests(unittest.TestCase):
    def test_tamper_blocked_before_load(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root/"model"
            binary.write_bytes(b"original")
            manifest = root/"frozen_model_manifest.json"
            manifest.write_text(json.dumps(dict(files={"model":freeze.digest(binary)},sources={})))
            (root/"manifest.sha256").write_text(freeze.digest(manifest))
            seal.verify(root)
            binary.write_bytes(b"modified")
            with patch("joblib.load") as load, self.assertRaises(ValueError):
                seal.load_verified(root)
            load.assert_not_called()

    def test_schema(self):
        with self.assertRaises(ValueError):
            freeze.frozen_scores({},pd.DataFrame({"process_anomaly":[1]}))

    def test_no_overwrite(self):
        with TemporaryDirectory() as tmp, patch.object(freeze,"DEST",Path(tmp)), patch.object(simulation,"OUTPUT",Path(tmp)):
            for fn in (freeze.run,simulation.run):
                with self.assertRaises(FileExistsError):
                    fn()

    def test_independence(self):
        tree = ast.parse(Path(generator.__file__).read_text(encoding="utf8"))
        imports = {a.name for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names}
        self.assertEqual(imports,{"numpy","pandas"})
        self.assertFalse(any(isinstance(n,ast.ImportFrom) for n in ast.walk(tree)))

    def test_streams(self):
        cfg = dict(generator.CONFIG,rows=500,development_seed=71,evaluation_seeds=[72])
        a,_ = generator.generate("S01",71,.03,cfg)
        b,_ = generator.generate("S01",72,.03,cfg)
        pd.testing.assert_frame_equal(a,generator.generate("S01",71,.03,cfg)[0])
        self.assertFalse(a.UID.isin(b.UID).any())
        self.assertFalse(a[generator.RAW].equals(b[generator.RAW]))

    def test_scenarios(self):
        for scenario,(_,_,rates) in generator.CONFIG["scenarios"].items():
            x,y = generator.generate(scenario,16000,rates[0])
            simulation.validate(x,y,set())
            self.assertEqual(set(x)&set(y),{"UID"})
            self.assertEqual(y.missing.any(),scenario=="S05")
            self.assertEqual(y.random_failure.any(),scenario=="S07")
            if scenario=="S08":
                self.assertFalse(y[simulation.LABELS].any().any())
                self.assertTrue(y.rare_normal.any())

    def test_clone_detection(self):
        x,y = generator.generate("S01",16000,.03)
        with self.assertRaises(ValueError):
            simulation.validate(x,y,set(simulation.fingerprints(x)))