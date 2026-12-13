"""Synthetic checks for frozen-fold alignment and training-only policy selection."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import experiment_threshold_ensemble as exp
import experiment_threshold_ensemble_core as core
from preprocess import NUMERIC, PROCESS, ProcessFeatures


def _frame(n):
    i = np.arange(n)
    raw = pd.DataFrame({"Type": np.array(["L", "M", "H"])[i % 3],
                        **dict(zip(PROCESS, (298 + i % 17 / 10, 308 + i % 19 / 11,
                                             1450 + i * 13 % 74, 33 + i % 25, i * 2)))})
    raw = ProcessFeatures().fit_transform(raw)
    return raw.assign(UID=i + 1000, source_row=i, split=np.where(i % 3, "train", "validation"),
                      **{core.CLS: (i % 5 == 0).astype(int)})


def _raw(held):
    i = np.arange(len(held))
    return pd.DataFrame({name: (i + j * 3) % len(held)
                         for j, name in enumerate((*core.COMPONENTS, core.A0, core.A5))},
                        index=held.index, dtype=float)


class ThresholdEnsembleTests(unittest.TestCase):
    def test_budget_ties_and_calibration(self):
        uid = [30, 8, 5, 2, 1]
        score = [2.0, 4.0, 4.0, 3.0, 1.0]
        self.assertEqual(np.flatnonzero(core.top_mask(uid, score, 0.2)).tolist(), [2])
        self.assertEqual(np.flatnonzero(core.top_mask(uid, score, 0.3)).tolist(), [1, 2])
        self.assertEqual(core.cutoff([1, 2, 2, 3], 0.5), 2)
        np.testing.assert_allclose(core.calibrated_rank([1, 2, 2, 3], [0, 2, 4]), [0, 0.5, 1])
        self.assertEqual(core.percentile(pd.Series([2, 2])).tolist(), [0.5, 0.5])
        with self.assertRaises(ValueError):
            core.top_mask(uid, [1, 2, np.nan, 4, 5], 0.2)

    def test_budget_and_complement_use_same_evaluation_set(self):
        held = _frame(40)
        raw = _raw(held)
        rows, types = core.budgets(held, raw, {"seed": 42, "fold": 1})
        primary = [r for r in rows if r["model"] == core.PRIMARY]
        self.assertEqual([r["candidates"] for r in primary], [1, 2, 2, 4])
        self.assertEqual([r["review_per_1000_observations"] for r in primary], [25, 50, 50, 100])
        self.assertTrue(np.isnan(primary[2]["additional_reviews_per_proxy_tp"]))
        self.assertEqual(len(types), 7 * 4 * 3)
        overlap, correlations, _ = core.complementarity(held, raw, {})
        self.assertEqual(len(overlap), 10)
        self.assertEqual(len(correlations), 10)
        for row in overlap:
            self.assertEqual(row["union_candidates"], row["common_candidates"]
                             + row["left_only_candidates"] + row["right_only_candidates"])
            self.assertEqual(row["union_proxy_tp"], row["common_proxy_tp"]
                             + row["left_only_proxy_tp"] + row["right_only_proxy_tp"])

    def test_alignment_reorders_and_detects_identity_or_score_errors(self):
        frame = _frame(20)
        manifest = frame[["split", "UID", "source_row"]].assign(seed=42, fold=1)
        pieces = []
        for j, (_, (variant, model, seeds)) in enumerate(exp.RUNS.items()):
            for seed in seeds:
                score = (np.arange(len(frame)) + j) % len(frame)
                pieces.append(frame[["split", "UID", "source_row", "Type", core.CLS]].assign(
                    seed=42, fold=1, variant=variant, model=model, run_seed=seed, score=score,
                    candidate=core.top_mask(frame.UID, score, 0.05)))
        data = pd.concat(pieces, ignore_index=True).sample(frac=1, random_state=15)
        exp.align_oof(manifest, frame, data)
        for bad in (data.iloc[1:], data.assign(source_row=-1), data.assign(candidate=False)):
            with self.assertRaisesRegex(ValueError, "OOF|candidate order"):
                exp.align_oof(manifest, frame, bad)

    def test_inner_calibration_excludes_its_validation_rows_and_ae(self):
        train = _frame(90)
        checked = []
        def fake(fit, held, names, params):
            self.assertFalse(set(fit.UID) & set(held.UID))
            self.assertEqual(set(fit.UID) | set(held.UID), set(train.UID))
            self.assertNotIn("ae01", names)
            checked.extend(held.UID)
            return _raw(held)[list(names)]

        with patch.object(core, "_predict", side_effect=fake):
            calibration, evidence, selected = core._inner(train, 4201, {"nu": 0.03, "gamma": 0.01})
        self.assertEqual(sorted(checked), sorted(train.UID))
        self.assertEqual(list(calibration.index), list(train.index))
        self.assertEqual(set(evidence.ensemble), set(core.NESTED))
        self.assertTrue(evidence.set_index("ensemble").at[selected, "selected"])
        self.assertEqual(evidence.selected.sum(), 1)

    def test_outer_labels_do_not_change_selection_thresholds_or_candidates(self):
        frame = _frame(100)
        train, held = frame.iloc[:80], frame.iloc[80:]
        raw = _raw(held)
        ae = pd.DataFrame(1.0, columns=NUMERIC, index=held.index)
        def fake(fit, check, names, params):
            self.assertFalse(set(fit.UID) & set(check.UID))
            return _raw(check)[list(names)]

        params = {"nu": 0.03, "gamma": 0.01}
        with patch.object(core, "_predict", side_effect=fake):
            a = core.evaluate_fold(42, 1, train, held, raw, ae, params)
            other = held.assign(**{core.CLS: 1 - held[core.CLS]})
            b = core.evaluate_fold(42, 1, train, other, raw, ae, params)
        pd.testing.assert_frame_equal(a["selected_weights"], b["selected_weights"])
        keep = [c for c in a["oof_scores"] if "candidate" in c or "nested_" in c]
        pd.testing.assert_frame_equal(a["oof_scores"][keep], b["oof_scores"][keep])
        a_cut = pd.DataFrame(a["threshold_comparison"]).threshold
        b_cut = pd.DataFrame(b["threshold_comparison"]).threshold
        pd.testing.assert_series_equal(a_cut, b_cut)
        explanation = a["candidate_explanations"]
        variable = NUMERIC[0]
        np.testing.assert_allclose(explanation[f"raw_delta_{variable}"],
                                   explanation[f"raw_{variable}"] - train[variable].median())
        self.assertEqual(len(a["ensemble_screening"]), 11)
        self.assertEqual(len(a["ensemble_nested_metrics"]), 3)

    def test_run_input_tampering_and_overwrite(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for source in exp._paths(root):
                for path in source.values():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("synthetic", encoding="utf-8")
            with patch.object(exp.baseline, "_load_inputs") as loader:
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    exp.run(root)
                loader.assert_not_called()
            out = root / exp.DESTINATION
            out.mkdir(parents=True)
            marker = out / "summary.json"
            marker.write_text("sentinel", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                exp.run(root)
            self.assertEqual(marker.read_text(encoding="utf-8"), "sentinel")


if __name__ == "__main__":
    unittest.main()
