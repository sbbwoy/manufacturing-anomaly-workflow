"""Synthetic controls for OCSVM calibration, UID ranking, and nested isolation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import experiment_calibration_diagnostics as diag
import experiment_calibration_models as cal
import experiment_calibration_nested as nested
import experiment_score_calibration as exp
from preprocess import NUMERIC, PROCESS, ProcessFeatures


def _data(n=90):
    i = np.arange(n)
    raw = pd.DataFrame({
        "Type": np.array(["L", "M", "H"])[i % 3],
        **dict(zip(PROCESS, (298 + i % 17 / 10, 308 + i % 19 / 11,
                             1450 + i * 13 % 74, 33 + i % 25, i * 2))),
    })
    frame = ProcessFeatures().transform(raw)
    return frame.assign(UID=i + 1000, source_row=i, split="train",
                        **{nested.TARGET: (i % 5 == 0).astype(int)})


class CalibrationTests(unittest.TestCase):
    def test_dual_offset_and_score_identity(self):
        train = _data()[NUMERIC]
        model = cal.fit_domain(train.iloc[:70], "D4")
        signed, scores, error = model.audit_scores(train.iloc[70:])
        info = model.metadata()
        self.assertAlmostEqual(info["dual_sum"], info["nu_n_train"], places=11)
        self.assertAlmostEqual(info["intercept"], -info["offset"])
        self.assertLess(error, 1e-12)
        np.testing.assert_allclose(signed, scores - info["offset"], atol=1e-12)
        np.testing.assert_array_equal(-signed, -model.decision(train.iloc[70:]))
        with self.assertRaisesRegex(ValueError, "eight process features"):
            cal.fit_domain(_data(), "D4")

    def test_ecdf_endpoints_ties_and_uid(self):
        ref = [1, 2, 2, 3]
        held = [0, 1, 2, 3, 4, 4]
        mapped = cal.transform("Q0", ref, held)
        np.testing.assert_allclose(mapped, [0, .125, .5, .875, 1, 1])
        self.assertEqual(cal.endpoints(ref, held, mapped)["mapped_one"], 2 / 6)
        self.assertEqual(cal.tail_stats(mapped)["tie_rate"], 2 / 6)
        self.assertEqual(np.flatnonzero(cal.mask([10, 9, 8, 7, 6, 5], mapped, .16)).tolist(), [5])

    def test_q1_reference_is_independent_and_q4_preserves_anomaly_direction(self):
        ref = np.arange(1, 20, dtype=float)
        judged = cal.transform("Q1", ref, [5, 6, 7])
        modified = cal.transform("Q1", ref, [5, 6, 7, 10000])
        np.testing.assert_array_equal(judged, modified[:3])
        score = cal.transform("Q4", ref, [4, 9, 18])
        self.assertTrue(np.all(np.diff(score) > 0))
        np.testing.assert_array_equal(cal.transform("Q4", [2, 2], [1, 2, 3]), [-1, 0, 1])

    def test_split_calibration_and_evaluation_share_a_single_fit(self):
        frame = _data()[NUMERIC]
        train, held = frame.iloc[:70], frame.iloc[70:]
        with patch.object(cal, "fit_domain", wraps=cal.fit_domain) as fit:
            evaluated, ref, bank, _ = nested._split_scores(train, held, 123, {}, ("D4",))
        self.assertEqual(fit.call_count, 1)
        assigned = fit.call_args.args[0]
        self.assertFalse(set(assigned.index) & set(ref.index))
        self.assertFalse(set(held.index) & set(ref.index))
        np.testing.assert_array_equal(evaluated.D4, -bank["D4"].decision(held))
        np.testing.assert_array_equal(ref.D4, -bank["D4"].decision(train.loc[ref.index]))
        held_values = nested.profile(None, None, None, None, evaluated, ref, ("Q2",)).mapped["Q2"]
        np.testing.assert_allclose(held_values.D4, cal.calibrated_rank(ref.D4, evaluated.D4))

    def test_nested_controls_keep_memberships_and_self_exclude_neighbors(self):
        pool, ref, diag_rows = diag.control_split(_data(), 4201)
        self.assertEqual(len(set(pool.index) | set(ref.index) | set(diag_rows.index)), 90)
        self.assertFalse(set(pool.index) & set(ref.index))
        first = diag.nested_positions(len(pool), 42)
        other = diag.nested_positions(len(pool), 43)
        self.assertLess(set(first["half"]), set(first["two_thirds"]))
        self.assertLess(set(first["two_thirds"]), set(first["full"]))
        self.assertEqual(len(first["half"]), len(other["half"]))
        self.assertNotEqual(set(first["half"]), set(other["half"]))
        # A small pool makes k=1 only if the own row is correctly excluded.
        densities = diag.density(pool.iloc[:2], diag_rows.iloc[:1], {})
        wear = next(row for row in densities if row["domain"] == "D3" and row["scope"] == "fit"
                    and row["quantity"] == "knn_kth_distance")
        self.assertGreater(wear["min"], 0)

    def test_grid_excludes_common_diagnostic_rows_from_all_candidate_fits(self):
        frame = _data()
        _, _, held = diag.control_split(frame, 4201)
        original = nested.GridPartition.score
        checked = []
        def audited(part, nu, gamma, grid):
            for data in (part.fit, part.calibration, part.check):
                self.assertFalse(set(data.index) & set(held.index))
            self.assertEqual(list(part.diagnostic.index), list(held.index))
            checked.append((part.domain, part.fold, grid))
            return original(part, nu, gamma, grid)

        with (patch.object(cal, "NU_GRID", (0.03,)), patch.object(cal, "GAMMA_GRID", (0.01, 0.05)),
              patch.object(nested.GridPartition, "score", audited)):
            chosen, grid = nested.select_parameters(frame, held, 4201)
        self.assertEqual(len(checked), 5 * 3 * 2)
        self.assertEqual(set(chosen), set(cal.DOMAINS))
        self.assertEqual(grid.selected.sum(), 5 * 3)
        self.assertTrue(grid.diagnostic_jaccard_mean.between(0, 1).all())

    def test_tamper_and_overwrite_preflight(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            for source in exp.input_groups(root):
                for path in source.values():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("synthetic", encoding="utf-8")
            with patch.object(exp.baseline, "_load_inputs") as loader:
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    exp.run(root)
                loader.assert_not_called()
            output = root / exp.DESTINATION
            output.mkdir(parents=True)
            marker = output / "summary.json"
            marker.write_text("sentinel", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                exp.run(root)
            self.assertEqual(marker.read_text(encoding="utf-8"), "sentinel")


if __name__ == "__main__":
    unittest.main()
