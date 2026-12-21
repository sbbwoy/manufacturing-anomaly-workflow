"""Synthetic checks for EXP-017A."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import experiment_generalization as entry
from generalization_cross import SEEDS, metrics, paired, diagnostic_fit, run_cross
from generalization_diagnostics import shift, targets


class GeneralizationTests(unittest.TestCase):
    def test_seed_separation(self):
        seeds=sum(SEEDS.values(),[])
        self.assertEqual(len(set(seeds)),15)
        self.assertFalse(set(seeds).intersection(range(16101,16106)))

    def test_zero_positive(self):
        d=metrics([1,2],[0,0],[1.,2.],3.)
        for key in ("ap","recall","roc_auc","lift","p2_precision"):
            self.assertTrue(np.isnan(d[key]))

    def test_nonfinite(self):
        for v in ([],[np.nan],[np.inf]):
            with self.assertRaises(ValueError):
                metrics([1],[1],v)

    def test_overlap(self):
        with self.assertRaises(ValueError):
            diagnostic_fit(pd.DataFrame(index=range(6400)),pd.DataFrame(index=range(1600)),{})

    def test_pair_identity(self):
        row=dict(test="S01",seed=1,model="F01",target="process",uid_hash="x",target_hash="y")
        for key in ("uid_hash","target_hash"):
            with self.assertRaises(ValueError):
                paired(pd.DataFrame([dict(row,experiment="E4"),dict(row,experiment="E5",**{key:"z"})]))

    def test_label_partition(self):
        d=pd.DataFrame(dict(process_anomaly=[True,True,False],machine_failure=[True,False,True],
                            random_failure=False,sensor_anomaly=False))
        t=targets(d)
        self.assertTrue((t["L3"]|t["L4"]).equals(t["L1"]))
        self.assertFalse((t["L3"]&t["L4"]).any())
        self.assertEqual(t["L2"].sum(),2)

    def test_psi(self):
        a=np.arange(30)
        self.assertEqual(shift(a,a,1)["psi"],0)
        self.assertTrue(np.isfinite(shift(a,a+100,1)["psi"]))

    def test_existing(self):
        with TemporaryDirectory() as folder, patch.object(entry,"OUTPUT",Path(folder)):
            with self.assertRaises(FileExistsError):
                entry.run(None,None,"report")
            with self.assertRaises(FileExistsError):
                run_cross(Path(folder),None,None,None,None)
