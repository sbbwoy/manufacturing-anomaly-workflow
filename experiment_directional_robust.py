"""EXP-014 development-only comparison. Supply the pinned authors' EIF reference on PYTHONPATH."""
import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256

import joblib
import pandas as pd
import numpy as np
import experiment_conditional_residual as previous
import experiment_directional_evaluation as evaluation
from experiment_conditional_residual import ROOT, baseline, scaling, publishing, NUMERIC, ProcessFeatures, BASE_FEATURES
from experiment_model_comparison import METRICS

DESTINATION = previous.EXPERIMENTS / "exp014"
PRIOR = """summary.json feature_ablation.csv directional_tail_metrics.csv residual_diagnostics.csv residual_scores.csv
conditional_type_metrics.csv model_complementarity.csv integration_screening.csv selected_configurations.csv
fold_metrics.csv aggregate_metrics.csv paired_deltas.csv candidate_stability.csv candidate_explanations.csv
oof_scores.csv feature_distributions.png residual_distributions.png comparison.png report.md""".split()


def _worker(root, task):
    audit = baseline._AccessAudit(root, [])
    sys.addaudithook(audit)
    try:
        result = evaluation.evaluate_fold(*task)
        if audit.denied:
            raise RuntimeError("Worker access violation")
        return result
    finally:
        audit.active = False


def _publish(output, tables, before, monitor):
    from experiment_directional_report import publish
    lock = output.with_name(".exp014.lock")
    lock.mkdir()
    try:
        with TemporaryDirectory(dir=output.parent) as temp:
            stage = Path(temp)/"result"
            stage.mkdir()
            monitor.stage = stage
            publish(stage,tables,before,monitor.root)
            if monitor.denied or scaling._sha_snapshot(before)!=before:
                raise RuntimeError("Audit failed")
            publishing._publish_stage(stage,output)
    finally:
        lock.rmdir()


def run(root=ROOT,jobs=1):
    """Run on a signed development tree and publish only to a new directory."""
    root = Path(root).resolve()
    output = root/DESTINATION
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    groups = previous.input_groups(root)
    common, first = groups[:2]
    last = {name:root/previous.DESTINATION/name for name in PRIOR}
    paths = [p for group in (*groups,last) for p in group.values()]
    if any(p.resolve()!=p for p in [*paths,output]):
        raise ValueError("Redirected experiment path")
    monitor = baseline._AccessAudit(root,paths)
    sys.addaudithook(monitor)
    try:
        before = scaling._sha_snapshot(paths)
        if before[last["oof_scores.csv"]]!="b5c97b6c575215856e30b1f5d9f61d54269eb83b07fd0300dd0c15f14e5a5154":
            raise ValueError("OOF hash mismatch")
        splits,_,_ = baseline._load_inputs(common,{k:before[v] for k,v in common.items()})
        frame = pd.concat(splits.values(),ignore_index=True)
        frame[NUMERIC] = ProcessFeatures().transform(frame[BASE_FEATURES])[NUMERIC]
        manifest = pd.read_csv(first["fold_manifest.csv"])
        scaling._validate_manifest(manifest,frame)
        saved = pd.read_csv(last["oof_scores.csv"]).set_index(previous.KEYS).sort_index()
        expected = manifest.merge(frame[["UID","Type",baseline.TARGET]],on="UID").set_index(previous.KEYS).sort_index()
        if not saved[expected.columns].equals(expected):
            raise ValueError("UID trace mismatch")
        with joblib.parallel_config(backend="loky",inner_max_num_threads=1):
            results = joblib.Parallel(n_jobs=jobs,verbose=10,max_nbytes=None)(
                joblib.delayed(_worker)(root,t) for t in previous.previous._tasks(frame,saved))
        tables = {k:pd.concat([r[k] for r in results],ignore_index=True) for k in results[0]}
        earlier = pd.read_csv(last["candidate_stability.csv"])
        earlier = earlier[earlier.model.isin(evaluation.REF.values())].copy()
        earlier.model = earlier.model.map({v:k for k,v in evaluation.REF.items()})
        tables["candidate_stability"] = pd.concat([tables["candidate_stability"],earlier],ignore_index=True)
        _publish(output,tables,before,monitor)
    finally:
        monitor.active = False


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=1)
    parser.add_argument("--root",type=Path,default=ROOT)
    args = parser.parse_args()
    run(args.root,args.jobs)