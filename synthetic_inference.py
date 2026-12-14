"""Input-only worker. Paths carry opaque batch ordinals, never scenario information."""
import json
import os
from pathlib import Path
import sys
from time import perf_counter


def guard(root, vault):
    """Block all protected reads and all experiment metadata except the freeze."""
    def audit(event, args):
        if event != "open" or isinstance(args[0], int):
            return
        path = Path(os.path.abspath(os.fsdecode(args[0])))
        if path.is_relative_to(vault) or path.is_relative_to(root/"protected_exp017"):
            raise PermissionError(path)
        if path.is_relative_to(root/"artifacts") and not path.is_relative_to(root/"artifacts/experiments/exp015"):
            raise PermissionError(path)
        if any(path.is_relative_to(root/d) for d in ("data","results")):
            raise PermissionError(path)
    return audit


if __name__ == "__main__":
    sys.addaudithook(guard(Path(__file__).resolve().parent,Path(sys.argv[2]).resolve()))

import numpy as np
import pandas as pd
from experiment_freeze import frozen_scores, cal, old, EXTRA, SIDES, directional_tail, combine, digest, dump
from freeze_publication import load_verified, DEST
from preprocess import PROCESS, NUMERIC, ProcessFeatures


def qa(frame):
    """Reject invalid identifiers and unexpected columns; flag row-level quality problems."""
    if list(frame)!=["UID","Type",*NUMERIC] or not frame.UID.is_unique or frame.UID.isna().any():
        raise ValueError("Unexpected schema or UID")
    values = frame[NUMERIC]
    bad = (frame[PROCESS[:4]]<=0).any(axis=1) | (frame[PROCESS[4]]<0)
    return np.select([values.isna().any(axis=1),~np.isfinite(values).all(axis=1),
                      ~frame.Type.isin(["L","M","H"]),bad],
                     ["missing","nonfinite","unknown_type","nonphysical"],default="ok")


def score(bundle, x):
    """Expose frozen intermediate scores and shared costs without fitting anything."""
    start = perf_counter()
    a5 = -bundle["a5"].decision(x)
    after_a5 = perf_counter()
    train = bundle["train"]
    tail = old._tail_scores(train,x)[0]
    after_d4 = perf_counter()
    domains = {}
    for key,model in bundle["domains"].items():
        domains[key] = cal.transform("Q3",bundle["reference"][key],-model.decision(x)/model.dual_sum)
    ranks = pd.DataFrame(domains,index=x.index)
    centered = .7*cal.calibrated_rank(bundle["d4_reference"],tail)+.3*old._g3(ranks.assign(G0=0.))
    times = {"F01":after_a5-start,"F02":after_d4-after_a5,"F03":perf_counter()-after_a5}
    scores = {"F01":a5,"F02":tail,"F03":centered}
    for name,code,rule in (("F04","M1","max"),("F05","M2","mean")):
        begin = perf_counter()
        col = EXTRA[code][0]
        domains[code] = directional_tail(train[col],x[col],SIDES[col])
        scores[name] = combine([tail,domains[code]],rule)
        times[name] = times["F02"]+perf_counter()-begin
    scores["F06"] = scores["F04"]
    times["F06"] = 0.
    return scores,domains,times


def candidates(uid, values, policy, rate, threshold):
    return cal.mask(uid,values,rate) if policy=="P1" else values>=threshold


def run(folder):
    """Seal all scores, decisions and diagnostics before the scoring process exits."""
    start = perf_counter()
    bundle = load_verified()
    load_time = perf_counter()-start
    if bundle["alias"]!="F04" or bundle["method"]!="Q3":
        raise ValueError("Unexpected freeze")
    policy = json.loads((DEST/"threshold_policy.json").read_text())["P2"]["thresholds"]
    paths = sorted((folder/"blind").glob("*.csv"))
    if len(paths)!=55:
        raise ValueError("Incomplete input set")
    for path in paths:
        frame = pd.read_csv(path,float_precision="round_trip")
        reasons = qa(frame)
        valid = reasons=="ok"
        uid = frame.UID[valid].to_numpy()
        x = ProcessFeatures().transform(frame.loc[valid])[NUMERIC]
        np.testing.assert_allclose(x,frame.loc[valid,NUMERIC],rtol=1e-11,atol=1e-11)
        scores,domains,times = score(bundle,x)
        repeat = frozen_scores(bundle,x)
        result = frame[["UID","Type"]].assign(reason=reasons)
        for key,value in domains.items():
            result.loc[valid,key] = value
        stats = []
        for name,v in scores.items():
            np.testing.assert_array_equal(v,repeat[name])
            result.loc[valid,name] = v
            for rate,threshold in policy[name].items():
                for rule in ("P1","P2"):
                    flags = candidates(uid,v,rule,float(rate),threshold)
                    again = candidates(uid,repeat[name],rule,float(rate),threshold)
                    col = f"{name}_{rule}_{rate}"
                    result[col] = False
                    result.loc[valid,col] = flags
                    boundary = v[flags].min() if rule=="P1" else threshold
                    stats.append(dict(model=name,policy=rule,budget=float(rate),seconds=times[name],
                        load_seconds=load_time,tie_rate=1-len(np.unique(v))/len(v),
                        boundary_rate=float(np.mean(v==boundary)),minimum_rate=float(np.mean(v==v.min())),
                        maximum_rate=float(np.mean(v==v.max())),exact=True,
                        jaccard=1. if (flags|again).any() else None))
        target = folder/"sealed"/path.name
        result.to_csv(target,index=False)
        dump(target.with_suffix(".json"),stats)
    sealed = folder/"sealed"
    dump(folder/"seal.json",{p.name:digest(p) for p in sorted(sealed.iterdir())})


if __name__=="__main__":
    run(Path(sys.argv[1]))