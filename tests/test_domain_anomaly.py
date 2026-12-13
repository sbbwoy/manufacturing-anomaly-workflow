"""Synthetic checks for label-free domain scoring and observed-mode evaluation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import experiment_domain_anomaly as exp
import experiment_domain_evaluation as evaluation
import experiment_domain_models as domains
import experiment_failure_diagnostics as diagnosis
from preprocess import BASE_FEATURES, NUMERIC, PROCESS, ProcessFeatures


def _data(n=80):
    row = np.arange(n)
    raw = pd.DataFrame({
        "Type": np.array(["L", "M", "H"])[row % 3],
        **dict(zip(PROCESS, (298 + row % 17 / 10, 308 + row % 19 / 11,
                             1450 + row * 13 % 74, 33 + row % 25, row * 2))),
    })
    return ProcessFeatures().transform(raw[BASE_FEATURES]).assign(
        UID=row + 500, source_row=row, split=np.where(row % 3, "train", "validation"),
        **{evaluation.TARGET: (row % 5 == 0).astype(int)}, label_disagreement=row % 13 == 0)


def _bank(train, held, keys=tuple(domains.COMPONENTS)):
    if list(train.columns) != NUMERIC or list(held.columns) != NUMERIC:
        raise AssertionError("Non-feature data reached the scorer")
    if set(train.index) & set(held.index):
        raise AssertionError("Held row reached the scorer fit population")
    cols = {name: 1.0 + held.iloc[:, list(domains.COMPONENTS).index(name) % len(NUMERIC)].to_numpy()
            for name in keys}
    diagnostics = dict(fit_seconds=0, score_seconds=0, covariance_rank=np.nan,
                       fit_status="none", zero_mad_features=0, constant_features=0)
    return pd.DataFrame(cols, index=held.index), {name: diagnostics for name in keys}


class DomainTests(unittest.TestCase):
    def test_robust_z_mad_zero_and_point_mass(self):
        x = np.array([[7.1, 0], [7.1, 0], [7.1, 0], [7.1, 8]])
        score, info = domains.score_component("robust_z", x, [[7.1, 0], [7.2, 0], [7.1, 80]])
        self.assertEqual(info["zero_mad_features"], 2)
        self.assertEqual(info["constant_features"], 1)
        self.assertEqual(list(score[:2]), [0, 1])
        self.assertGreater(score[2], score[1])

    def test_empirical_tail_and_covariance_projection(self):
        values = np.linspace(-3, 3, 61)
        train = np.column_stack([values, 2 * values])
        held = [[0, 0], [1, 2], [12, 24]]
        tail, _ = domains.score_component("empirical_tail", train, held)
        mahal, metadata = domains.score_component("mahalanobis", train, held)
        self.assertEqual(metadata["covariance_rank"], 1)
        self.assertEqual(metadata["fit_status"], "mcd")
        for score in (tail, mahal):
            self.assertTrue(np.all(np.diff(score) > 0))
        score, metadata = domains.score_component("mahalanobis", train[:4], held)
        self.assertEqual(metadata["fit_status"], "robust_diagonal")
        self.assertTrue(np.isfinite(score).all())
        _, metadata = domains.score_component("mahalanobis", [[5], [5]], [[5], [8]])
        self.assertEqual(metadata["covariance_rank"], 0)

    def test_bank_rejects_non_features_and_invalid_matrices(self):
        frame = _data()
        with self.assertRaisesRegex(ValueError, "eight process features"):
            domains.score_bank(frame.iloc[:70], frame.iloc[70:])
        for matrix in ([], [[np.nan]], [[np.inf]], [[1, 2]]):
            with self.assertRaisesRegex(ValueError, "finite numeric"):
                domains.score_component("ocsvm", [[0.5]], matrix)
        features = frame[NUMERIC]
        score, _ = domains.score_bank(features.iloc[:70], features.iloc[70:], ("G0", "D3_isolation_forest"))
        self.assertTrue(np.isfinite(score).all().all())

    def test_cross_fitting_calibration_excludes_current_held_rows(self):
        train = _data(60)
        with patch.object(evaluation, "score_bank", side_effect=_bank) as bank:
            reference, inner, diagnostics = evaluation._cross_fit(train, seed=4201)
        self.assertEqual(bank.call_count, 6)
        self.assertEqual(len(diagnostics), 6 * len(domains.COMPONENTS))
        self.assertTrue(reference.index.equals(train.index))
        held_indexes = []
        for raw, mapped in inner:
            held_indexes.extend(raw.index)
            self.assertTrue(raw.index.equals(mapped.index))
            self.assertTrue(((0 <= mapped) & (mapped <= 1)).all().all())
        self.assertEqual(sorted(held_indexes), list(train.index))

    def test_outer_labels_cannot_change_selection_scores_or_candidates(self):
        frame = _data()
        train, held = frame.iloc[:60], frame.iloc[60:]
        stored = _bank(train[NUMERIC], held[NUMERIC], ("G0",))[0].G0
        changed = held.assign(**{evaluation.TARGET: 1 - held[evaluation.TARGET]})
        with patch.object(evaluation, "score_bank", side_effect=_bank):
            original = evaluation.evaluate_fold(42, 1, train, held, stored)
            other = evaluation.evaluate_fold(42, 1, train, changed, stored)
        choices = ["level", "configuration", "selected"]
        pd.testing.assert_frame_equal(original["selected_configurations"][choices],
                                      other["selected_configurations"][choices])
        columns = ["G0", "NESTED", "candidate", "baseline_candidate"]
        pd.testing.assert_frame_equal(original["domain_scores"][columns], other["domain_scores"][columns])
        self.assertEqual(original["baseline_error"], 0)
        with patch.object(evaluation, "score_bank", side_effect=_bank):
            with self.assertRaisesRegex(ValueError, "G0 scores or candidates"):
                evaluation.evaluate_fold(42, 1, train, held, stored + 1)

    def test_observed_mechanism_ap_uses_all_rows_and_zero_positive_is_undefined(self):
        score = np.array([4, 3, 2, 1])
        candidate = np.array([True, True, False, False])
        stats = diagnosis.mechanism_metrics(pd.Series([0, 1, 0, 1]), score, candidate)
        self.assertEqual((stats["rows"], stats["detected"], stats["missed"], stats["valid_fold"]), (4, 1, 1, 1))
        self.assertEqual(stats["ap"], 0.5)
        stats = diagnosis.mechanism_metrics(pd.Series([0, 0, 0, 0]), score, candidate)
        self.assertTrue(np.isnan(stats["ap"]) and np.isnan(stats["recall"]))
        self.assertEqual(stats["valid_fold"], 0)

    def test_missing_flags_do_not_generate_mode_metrics(self):
        frame = _data(30)
        manifest = frame[["UID"]].assign(seed=42, fold=1)
        index = pd.MultiIndex.from_arrays([manifest.seed, manifest.fold, manifest.UID],
                                         names=["seed", "fold", "UID"])
        scores = pd.DataFrame(dict.fromkeys(diagnosis.DIAGNOSTIC_MODELS, np.arange(len(index))),
                              index=index)
        tables, proxy = diagnosis.diagnose(frame, manifest, scores)
        self.assertNotIn("failure_type_metrics", tables)
        self.assertEqual(set(proxy.profile), {"saved_oof_proxy"})
        flag = pd.DataFrame({"TWF": (np.arange(len(index)) % 7 == 0).astype(int)}, index=frame.UID)
        observed, _ = diagnosis.diagnose(frame, manifest, scores, flag)
        self.assertEqual(set(observed["failure_type_metrics"].mechanism), {"TWF"})
        self.assertNotIn("multiple_observed_flags", observed["failure_type_distribution"])

    def test_preflight_refuses_hash_mismatch_and_existing_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for sources in exp.input_groups(root):
                for path in sources.values():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("synthetic", encoding="utf-8")
            with patch.object(exp.baseline, "_load_inputs") as loader:
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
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
