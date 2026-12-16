"""Fixed design for EXP-017A. No label-based fitting or model selection."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import experiment_freeze as frozen
from experiment_freeze import NUMERIC, cal, cutoff, digest, dump, frozen_scores
from synthetic_process import generate, CONFIG
from synthetic_inference import score

MODELS = ["F01","F02","F03","F04","F05"]
ENVIRONMENTS = ("S01","S03","S04")
SEEDS = {"train":list(range(17101,17106)), "calibration":list(range(17201,17206)),
         "evaluation":list(range(17301,17306))}
PLAN = dict(scenarios=ENVIRONMENTS,seeds=SEEDS,rows=10000,rate=.03,fit_prefix=6400,calibration_prefix=1600)
TARGET = frozen.prior.baseline.TARGET


def metrics(uid,y,v,threshold=None):
    """Continuous metrics and 5% decisions; preserve undefined denominators."""
    y = np.asarray(y,dtype=bool)
    v = np.asarray(v)
    if len(y)!=len(v) or not len(y) or not np.isfinite(v).all():
        raise ValueError("Expected aligned finite observations")
    p = cal.mask(uid,v)
    tp = (y&p).sum()
    ap = average_precision_score(y,v) if y.any() else np.nan
    row = dict(rows=len(y),positives=y.sum(),prevalence=y.mean(),ap=ap,
               lift=ap/y.mean() if y.any() else np.nan,
               roc_auc=roc_auc_score(y,v) if y.any() and not y.all() else np.nan,
               precision=tp/p.sum(),recall=tp/y.sum() if y.any() else np.nan)
    if threshold is not None:
        fixed = v>=threshold
        row.update(p2_rate=fixed.mean(),p2_recall=(fixed&y).sum()/y.sum() if y.any() else np.nan,
                   p2_precision=(fixed&y).sum()/fixed.sum() if fixed.any() else np.nan)
    return row


def diagnostic_fit(train, calibration, info):
    """Keep complete independent prefixes in order inside EXP-015's deterministic split."""
    if (len(train),len(calibration))!=(6400,1600) or len(train.index.intersection(calibration.index)):
        raise ValueError("Invalid fit/calibration separation")
    # Place the two preassigned batches at the positions expected by the frozen splitter.
    order = np.random.default_rng(frozen.SEED*10).permutation(8000)
    positions = np.r_[np.sort(order[1600:]),np.sort(order[:1600])]
    combined = pd.concat([train[NUMERIC],calibration[NUMERIC]]).iloc[np.argsort(positions)]
    bundle,refs,details = frozen.finalize(combined,info["method"],info["settings"],info["choice"],
                                         pd.DataFrame(info["inner_top"]),info["alias"])
    if not bundle["train"].equals(train[NUMERIC]) or details["splits"]["policy_calibration"]["uid_sha256"]!=cal.signature(calibration.index):
        raise ValueError("Unexpected calibration cohort")
    return bundle,{m:cutoff(refs[m],.05) for m in MODELS},details["splits"]


def simulate(scenario,role,i):
    """Change only the generator seed allowlist, never the simulation parameters."""
    seed=SEEDS[role][i]
    cfg=dict(CONFIG,evaluation_seeds=[seed])
    x,y=generate(scenario,seed,PLAN["rate"],cfg)
    return x.set_index("UID")[NUMERIC],y.set_index("UID")


def paired(data):
    """Require identical UID and target signatures for both training environments."""
    keys=["test","seed","model","target","uid_hash","target_hash"]
    a,b=[data[data.experiment.eq(e)].set_index(keys).sort_index() for e in ("E4","E5")]
    if a.empty or not a.index.is_unique or not a.index.equals(b.index):
        raise ValueError("Unpaired evaluation")
    cols=["ap","roc_auc","precision","recall","p2_rate","p2_precision","p2_recall"]
    delta=a[cols]-b[cols]
    return pd.concat([a[cols].add_prefix("E4_"),b[cols].add_prefix("E5_"),delta.add_prefix("delta_")],axis=1).reset_index()


def run_cross(local,dev,info,original,thresholds):
    """Fit diagnostic copies and evaluate fixed matched and transfer designs."""
    if local.exists() or local.is_symlink():
        raise FileExistsError(local)
    local.mkdir()
    dump(local/"plan.json",PLAN)
    records,models,rows=[],[],[]
    seen=set(dev.index)
    for i in range(5):
        batches={}
        for scenario in ENVIRONMENTS:
            for role in SEEDS:
                x,y=simulate(scenario,role,i)
                if not x.index.equals(y.index) or not x.index.is_unique or seen.intersection(x.index):
                    raise ValueError("Diagnostic UID overlap")
                seen.update(x.index)
                batches[scenario,role]=(x,y)
                records.append(dict(role=role,scenario=scenario,seed=SEEDS[role][i],rows=len(x),
                                    uid_hash=cal.signature(x.index),data_hash=frame_hash(x),truth_hash=frame_hash(y)))
        for source in (*ENVIRONMENTS,"AI4I"):
            if source=="AI4I":
                bundle,limits=original,thresholds
            else:
                train=batches[source,"train"][0].iloc[:6400]
                ref=batches[source,"calibration"][0].iloc[:1600]
                bundle,limits,splits=diagnostic_fit(train,ref,info)
                file=local/f"{source}-{17101+i}.joblib"
                joblib.dump((bundle,limits),file,compress=3)
                models.append(dict(file=file.name,sha256=digest(file),splits=splits,thresholds=limits,
                    scales={k:dict(dual=m.dual_sum,gamma=m.model._gamma,
                                   minimum=float(bundle["reference"][k].min()),maximum=float(bundle["reference"][k].max()))
                            for k,m in bundle["domains"].items()}))
            for test in (*ENVIRONMENTS,"AI4I"):
                if source==test=="AI4I":
                    continue
                if test=="AI4I":
                    x=dev[NUMERIC]
                    targets={"machine_failure":dev[TARGET]}
                    code="E3"
                else:
                    x,y=batches[test,"evaluation"]
                    targets={name:y[name] for name in ("process_anomaly","machine_failure")}
                    code="E5" if source=="AI4I" else "E4" if source==test else "transfer"
                values=frozen_scores(bundle,x)
                if i==0 and source==test:
                    repeated=frozen_scores(joblib.load(file)[0],x)
                    for m in MODELS:
                        np.testing.assert_array_equal(values[m],repeated[m])
                for target,labels in targets.items():
                    for m in MODELS:
                        rows.append(dict(experiment=code,train=source,test=test,seed=17301+i if code!="E3" else 17101+i,
                            train_seed=17101+i if source!="AI4I" else None,model=m,target=target,
                            uid_hash=cal.signature(x.index),target_hash=cal.signature(x.index[labels.astype(bool)]),
                            **metrics(x.index,labels,values[m],limits[m])))
        print("Completed independent stream",i+1,flush=True)
    data=pd.DataFrame(rows)
    data.to_csv(local/"cross.csv",index=False)
    dump(local/"datasets.json",dict(plan=PLAN,records=records,models=models,settings=info["settings"]))
    paired(data)


def frame_hash(frame):
    import hashlib
    return hashlib.sha256(pd.util.hash_pandas_object(frame,index=True).values.tobytes()).hexdigest()