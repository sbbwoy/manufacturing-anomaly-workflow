"""EXP-015. Freeze development models and reserve an unseen threshold cohort."""
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits

import experiment_directional_robust as prior
import experiment_directional_evaluation as selection
import experiment_calibration_nested as nested
import experiment_calibration_evaluation as old
import experiment_calibration_models as cal
from experiment_calibration_diagnostics import control_split
from experiment_directional_models import combine, directional_tail, EXTRA, SIDES
from experiment_threshold_ensemble_core import cutoff
from preprocess import NUMERIC, BASE_FEATURES, ProcessFeatures

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "artifacts/experiments/exp015"
SEED = 15016
FILES = """summary.json directional_combinations.csv integration_metrics.csv kde_metrics.csv
bandwidth_diagnostics.csv extended_if_metrics.csv robust_training_metrics.csv excluded_training_rows.csv
model_complementarity.csv selected_configurations.csv fold_metrics.csv aggregate_metrics.csv paired_deltas.csv
candidate_stability.csv candidate_explanations.csv oof_scores.csv density_comparison.png comparison.png report.md""".split()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n",encoding="utf8")


def inputs():
    groups = prior.previous.input_groups(ROOT)
    paths = [p for group in groups for p in group.values()]
    paths.extend(ROOT/prior.previous.DESTINATION/name for name in prior.PRIOR)
    paths.extend(ROOT/prior.DESTINATION/name for name in FILES)
    if any(p.resolve()!=p for p in paths):
        raise ValueError("Redirected inputs")
    return groups[0], paths


def development(common, before):
    splits, _, _ = prior.baseline._load_inputs(common,{k:before[p] for k,p in common.items()})
    frame = pd.concat(splits.values(),ignore_index=True).set_index("UID",drop=False).rename_axis(None)
    frame[NUMERIC] = ProcessFeatures().transform(frame[BASE_FEATURES])[NUMERIC]
    return frame


def frozen_scores(bundle, x):
    """Score numeric process columns only. Disallow tracking, metadata and labels."""
    if list(x.columns)!=NUMERIC or x.empty or not np.isfinite(x.to_numpy()).all():
        raise ValueError("Expected exactly eight finite process features")
    ref = bundle["train"]
    tail = old._tail_scores(ref,x)[0]
    result = {"F01":-bundle["a5"].decision(x),"F02":tail}
    mapped = {}
    for name, model in bundle["domains"].items():
        raw = -model.decision(x)
        if bundle["method"]=="Q3":
            raw = raw/model.dual_sum
        mapped[name] = cal.transform(bundle["method"],bundle["reference"][name],raw)
    ranks = pd.DataFrame(mapped,index=x.index)
    result["F03"] = .7*cal.calibrated_rank(bundle["d4_reference"],tail)+.3*old._g3(ranks.assign(G0=0.))
    for name, code, rule in (("F04","M1","max"),("F05","M2","mean")):
        col = EXTRA[code][0]
        result[name] = combine([tail,directional_tail(ref[col],x[col],SIDES[col])],rule)
    result["F06"] = result[bundle["alias"]]
    return result


def fit(frame):
    method, _, _ = nested.select_calibration(frame,SEED)
    _, _, diag = control_split(frame,SEED)
    settings, _ = nested.select_parameters(frame,diag,SEED)
    choice, ranking = selection.select(frame,SEED)
    print(method,settings,choice,flush=True)
    alias = {"M1:max":"F04","M2:mean":"F05","M0":"F02"}[choice]
    return finalize(frame,method,settings,choice,ranking,alias)


def finalize(frame,method,settings,choice,ranking,alias):
    """Fit the selected development settings once before P2 threshold calibration."""
    train, held = nested.hold_calibration(frame,SEED*10)
    x = train[NUMERIC]
    if method != "Q3":
        raise ValueError("Frozen EXP-012 calibration changed")
    fits = ref = x
    parts = [cal.bank(x.iloc[a],x.iloc[b],settings,tuple(settings))[1]
             for a,b in nested.partitions(x,SEED)]
    oof = pd.concat(parts).loc[x.index]
    domains = {k:cal.fit_domain(fits,k,v) for k,v in settings.items()}
    reference = {k:oof[k].to_numpy() for k in settings}
    bundle = dict(train=x,alias=alias,method=method,domains=domains,reference=reference,
                  d4_reference=old._d4_reference(x,SEED),a5=cal.fit_domain(x,"G0"))
    for model in [*domains.values(),bundle["a5"]]:
        model.fit_seconds = 0.
    scores = frozen_scores(bundle,held[NUMERIC])
    splits = {name:dict(rows=len(part),uid_sha256=cal.signature(part.index))
              for name,part in zip(("development","fit","policy_calibration","domain_fit","domain_reference"),
                                   (frame,x,held,fits,ref))}
    info = dict(method=method,settings=settings,choice=choice,alias=alias,splits=splits,
                inner_top=ranking.head(5).to_dict("records"))
    return bundle, scores, info


def run():
    if DEST.exists() or DEST.is_symlink() or DEST.resolve()!=DEST:
        raise FileExistsError(DEST)
    common, paths = inputs()
    audit = prior.baseline._AccessAudit(ROOT,paths)
    sys.addaudithook(audit)
    try:
        before = prior.scaling._sha_snapshot(paths)
        frame = development(common,before)
        with threadpool_limits(1):
            bundle,scores,info = fit(frame)
        from freeze_publication import publish
        with TemporaryDirectory(dir=DEST.parent) as tmp:
            stage = Path(tmp)/"stage"
            stage.mkdir()
            models = stage/"frozen_models"
            models.mkdir()
            audit.stage = models
            file = models/"development.joblib"
            joblib.dump(bundle,file,compress=3)
            hashes = {file.relative_to(stage).as_posix():digest(file)}
            audit.stage = stage
            publish(stage,info,scores,before,hashes)
            if audit.denied or before!=prior.scaling._sha_snapshot(paths):
                raise RuntimeError("Integrity check failed")
            prior.publishing._publish_stage(stage,DEST)
    finally:
        audit.active = False


if __name__=="__main__":
    run()