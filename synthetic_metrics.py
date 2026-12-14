"""Post-seal evaluation only. No estimation or threshold adjustment."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from experiment_freeze import dump, digest
from freeze_publication import DEST

LABELS = ["process_anomaly","machine_failure","sensor_anomaly","random_failure"]
MODELS = [f"F0{i}" for i in range(1,7)]
KEYS = ["scenario","requested","seed","run_id","target","policy","budget"]
METRICS = ["prevalence","ap","roc_auc","precision","recall","f1","f2","fpr","candidate_rate",
           "tp","fp","fn","tn","review_per_1000","false_per_1000"]


def ratio(a,b):
    return a/b if b else np.nan


def binary(y,flags):
    """Compute binary metrics with undefined zero denominators."""
    n = len(y)
    tp = int((y&flags).sum())
    fp = int(flags.sum())-tp
    fn = int(y.sum())-tp
    tn = n-tp-fp-fn
    return dict(n=n,positives=tp+fn,tp=tp,fp=fp,fn=fn,tn=tn,prevalence=ratio(tp+fn,n),
                precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),fpr=ratio(fp,fp+tn),
                f1=ratio(2*tp,2*tp+fp+fn),f2=ratio(5*tp,5*tp+fp+4*fn),
                candidate_rate=ratio(tp+fp,n),review_per_1000=ratio(1000*(tp+fp),n),
                false_per_1000=ratio(1000*fp,n))


def continuous(y,score):
    return dict(ap=average_precision_score(y,score) if y.any() else np.nan,
                roc_auc=roc_auc_score(y,score) if y.any() and not y.all() else np.nan)


def align(pred,truth):
    if (not pred.UID.is_unique or not truth.UID.is_unique or set(pred.UID)!=set(truth.UID)
            or len(pred)!=len(truth)):
        raise ValueError("UID mismatch")
    return truth.set_index("UID").loc[pred.UID].reset_index()


def aggregate(data,keys,columns):
    frame=data.groupby(keys,dropna=False)[columns].agg(["mean","std","min","max","count"])
    frame.columns=["_".join(c) for c in frame.columns]
    return frame.reset_index()


def evaluate(stage,local,vault,runs,seal):
    """Join truth after verification and aggregate over seeds within each registered condition."""
    from synthetic_report import report
    batch,end,qa,stats,files=[],[],[],[],[]
    groups={k:[] for k in ("mechanism","severity","type")}
    seen=set()
    for i,r in enumerate(runs):
        path=local/"sealed"/f"{i:03}.csv"
        frame=pd.read_csv(path)
        if not frame.F04.equals(frame.F06) or seen.intersection(frame.UID):
            raise ValueError("Duplicate UID or inconsistent alias")
        seen.update(frame.UID)
        original=pd.read_csv(vault/r["inputs"]["path"],usecols=["UID","Type"])
        if not original.equals(frame[["UID","Type"]]):
            raise ValueError("Input mismatch")
        truth_path=vault/r["truth"]["path"]
        if digest(truth_path)!=r["truth"]["sha256"]:
            raise ValueError("Truth changed after preflight")
        truth=align(frame,pd.read_csv(truth_path))
        if not truth.run_id.eq(r["run_id"]).all() or not truth.seed.eq(r["seed"]).all():
            raise ValueError("Batch mismatch")
        key={k:r[k] for k in KEYS[:4]}
        files.append(dict(**key,file=path.name,sha256=seal[path.name],diagnostics=seal[path.with_suffix(".json").name]))
        stats.extend({**key,**row} for row in json.loads(path.with_suffix(".json").read_text()))
        ok=frame.reason.eq("ok").to_numpy()
        n,q=len(ok),int((~ok).sum())
        strata={"mechanism":truth.anomaly_mechanism,"severity":truth.severity,"type":frame.Type}
        slices={k:v.groupby(v).indices for k,v in strata.items()}
        for target in LABELS:
            y=truth[target].to_numpy(dtype=bool)
            qa.append(dict(**key,target=target,N=n,Q=q,A=n-q,positive_N=y.sum(),positive_Q=y[~ok].sum(),
                           positive_A=y[ok].sum(),reject_rate=q/n,rejected_prevalence=ratio(y[~ok].sum(),q),
                           reasons=json.dumps(frame.reason[~ok].value_counts().to_dict())))
            for model in MODELS:
                rank=continuous(y[ok],frame[model].to_numpy()[ok])
                for policy in ("P1","P2"):
                    for budget in (.01,.03,.05,.1):
                        flags=frame[f"{model}_{policy}_{budget}"].to_numpy(dtype=bool)
                        if flags[~ok].any() or (policy=="P1" and flags.sum()!=int(np.ceil(budget*ok.sum()))):
                            raise ValueError("Invalid candidate assignment")
                        if model=="F06" and not np.array_equal(flags,frame[f"F04_{policy}_{budget}"]):
                            raise ValueError("Alias decisions differ")
                        label=dict(**key,target=target,model=model,policy=policy,budget=budget)
                        accepted=binary(y[ok],flags[ok])
                        batch.append(dict(**label,**rank,**accepted))
                        total=binary(y,flags)
                        end.append(dict(**label,**total,model_reviews=flags.sum(),qa_reviews=q,
                                        combined_reviews=q+flags.sum(),combined_per_1000=1000*(q+flags.sum())/n))
                        if target!=LABELS[0]:
                            continue
                        for kind,partitions in slices.items():
                            for level,idx in partitions.items():
                                pos=int(y[idx].sum())
                                accepted_pos=int((y[idx]&ok[idx]).sum())
                                hits=int((y[idx]&flags[idx]).sum())
                                groups[kind].append(dict(**label,group=level,n=len(idx),positive=pos,
                                    accepted=ok[idx].sum(),accepted_positive=accepted_pos,detected=hits,
                                    recall=ratio(hits,accepted_pos),end_recall=ratio(hits,pos)))
    if len(seen)!=550000:
        raise ValueError("Incomplete join")
    dump(stage/"inference_manifest.json",dict(directory=local.name,git_tracked=False,
        seal_sha256=digest(local/"seal.json"),batches=files,models=MODELS,domain_columns=["D1","D2","D3","D4","D5","M1","M2"],
        order="hash-only preflight, isolated input worker, repeat, seal, verify, truth join"))
    data=pd.DataFrame(batch)
    full=pd.DataFrame(end)
    quality=pd.DataFrame(qa)
    timing=pd.DataFrame(stats)
    by=["scenario","requested","model","target","policy","budget"]
    scenario=aggregate(data,by,METRICS)
    all_measures=aggregate(full,by,[m for m in METRICS if m not in ("ap","roc_auc")]+["combined_per_1000"])
    scenario=scenario.merge(all_measures,on=by,suffixes=("","_end"),validate="one_to_one")
    pair=[]
    for ref in ["F02","F03"]:
        baseline=data[data.model.eq(ref)].set_index(KEYS)[METRICS]
        diff=data.set_index(KEYS)
        values=diff[METRICS]-baseline.reindex(diff.index)
        pair.append(values.assign(model=diff.model.to_numpy(),reference=ref).reset_index())
    fixed=data[data.policy.eq("P2")]
    relative=data[data.policy.eq("P1")]
    join=[k for k in KEYS if k!="policy"]+["model"]
    comparison=relative.merge(fixed,on=join,suffixes=("_P1","_P2"),validate="one_to_one")
    for col in ("candidate_rate","recall","precision","fpr","review_per_1000"):
        comparison[col+"_delta"]=comparison[col+"_P2"]-comparison[col+"_P1"]
    comparison["P1_ceiling"]=np.minimum(1,comparison.candidate_rate_P1/comparison.prevalence_P1.replace(0,np.nan))
    costs=timing.drop_duplicates(["run_id","model"])[[*KEYS[:4],"model","seconds","load_seconds"]].copy()
    costs["shared_bundle_bytes"]=(DEST/"frozen_models/development.joblib").stat().st_size
    tables=dict(batch_metrics=data,scenario_metrics=scenario,end_to_end_metrics=full,qa_metrics=quality,
        paired_deltas=pd.concat(pair),policy_comparison=comparison,stability_metrics=timing,inference_cost=costs)
    for name,rows in groups.items():
        detail=pd.DataFrame(rows)
        keys=by+["group"]
        summary=aggregate(detail,keys,["n","positive","detected","recall","end_recall"])
        tables[name+"_metrics"]=detail.merge(summary,on=keys,validate="many_to_one")
    tables["model_selection_summary"]=report(stage,tables)
    for name,t in tables.items():
        t.to_csv(stage/(name+".csv"),index=False,float_format="%.10g")
    dump(stage/"summary.json",dict(rows=len(seen),batches=len(files),qa_rejected=int(quality.Q.sum()//4),
        repeat_exact=bool(timing.exact.all()),alias_verified=True,field_validated=False,
        selection=tables["model_selection_summary"].to_dict("records")))