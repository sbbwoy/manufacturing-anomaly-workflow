"""Synthetic EXP-017 protocol tests."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

import experiment_independent as runner
from synthetic_inference import qa, guard, candidates, NUMERIC
from synthetic_metrics import binary, continuous, align


class IndependentTests(unittest.TestCase):
    def test_empty_positive(self):
        y=np.zeros(4,dtype=bool)
        m=binary(y,y)
        self.assertTrue(np.isnan(m["recall"]) and np.isnan(m["precision"]))
        self.assertEqual(m["fpr"],0)
        self.assertTrue(all(np.isnan(v) for v in continuous(y,np.arange(4)).values()))

    def test_rejection_is_miss(self):
        y=np.array([True,False,True,False])
        flags=np.array([True,True,False,False])
        self.assertEqual(binary(y,flags)["recall"],.5)
        self.assertEqual(binary(y[:2],flags[:2])["recall"],1)
        self.assertEqual([binary(y,flags)[k] for k in ("tn","fp","tp","fn")],[1]*4)

    def test_ties(self):
        args=([9,2,1],np.ones(3))
        np.testing.assert_array_equal(candidates(*args,"P1",.05,1),[False,False,True])
        self.assertTrue(candidates(*args,"P2",.05,1).all())

    def test_schema(self):
        x=pd.DataFrame({"UID":[2,3],"Type":["L","M"],**{k:[1.,1.] for k in NUMERIC}})
        x.loc[0,NUMERIC[1]]=np.nan
        self.assertEqual(qa(x).tolist(),["missing","ok"])
        with self.assertRaises(ValueError):
            qa(x.assign(seed=0))

    def test_alignment(self):
        frame=pd.DataFrame({"UID":[2,1]})
        self.assertEqual(align(frame,frame.iloc[::-1]).UID.tolist(),[2,1])
        with self.assertRaises(ValueError):
            align(frame,frame.assign(UID=1))

    def test_barrier(self):
        root=Path.cwd()
        monitor=guard(root,root/"private")
        for path in ("private/truth/a.csv","artifacts/experiments/exp016/dataset_manifest.json","data/mock"):
            with self.assertRaises(PermissionError):
                monitor("open",(root/path,"r",0))

    def test_missing_seal(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            (path/"seal.json").write_text("{}")
            with self.assertRaises(ValueError):
                runner.check_seal(path)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(runner,"OUTPUT",Path(folder)):
            with self.assertRaises(FileExistsError):
                runner.run(Path(folder),"all")