"""Synthetic EXP-014 regression tests."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import numpy as np

import experiment_directional_models as m
from experiment_directional_robust import run, DESTINATION


class DirectionalTests(unittest.TestCase):
    def test_log_extremes(self):
        density, both, upper = m.kde(np.arange(4), np.array([100.,200.,300.]), .01, "upper")
        for score in (density,both,upper):
            self.assertTrue(np.isfinite(score).all() and (np.diff(score)>0).all())

    def test_tail_direction_and_ties(self):
        _, both, low = m.kde(np.array([-1,0,1]),np.array([-4.,0.,0.,4.]),1.,"lower")
        self.assertGreater(low[0],low[-1])
        self.assertAlmostEqual(both[0],both[-1])
        self.assertEqual(both[1],both[2])

    def test_duplicate_signal(self):
        with self.assertRaises(ValueError):
            m.combine([np.arange(5),np.arange(5)],"mean")

    def test_exclusion_alignment(self):
        frame = pd.DataFrame(index=np.arange(40,70)[::-1])
        def check(train,held,model):
            self.assertFalse(len(train.index.intersection(held.index)))
            return held.index.to_numpy()
        with patch.object(m,"_robust_score",side_effect=check):
            score = m.exclusions(frame,"tail",42)
        np.testing.assert_array_equal(frame.index[ m.mask(frame.index,score,.03) ],[69])

    def test_no_failure_target_in_fit(self):
        frame = pd.DataFrame(np.random.default_rng(1).normal(size=(60,8)),columns=m.NUMERIC)
        frame["Machine failure"] = 1
        with patch.object(m.OneClassSVM,"fit",side_effect=RuntimeError) as fit:
            with self.assertRaises(RuntimeError):
                m._robust_score(frame,frame,"svm")
            self.assertEqual(len(fit.call_args.args),1)
            self.assertEqual(fit.call_args.args[0].shape,(60,8))

    def test_uid_overlap(self):
        x = pd.DataFrame(index=[1,2])
        with self.assertRaises(ValueError):
            m.bank(x,x,42)

    def test_preserve_existing(self):
        with TemporaryDirectory() as temp:
            (Path(temp)/DESTINATION).mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                run(temp)