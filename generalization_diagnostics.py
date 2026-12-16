"""Descriptive diagnostics on sealed scores. All comparisons are post hoc."""
import json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.metrics import average_precision_score, roc_auc_score
from experiment_freeze import ROOT, digest, dump
from generalization_cross import (MODELS, NUMERIC, TARGET, metrics, paired, frame_hash,
                                  simulate, SEEDS, PLAN, cal, score)

BASE = ROOT/"artifacts/experiments"
DOM = ["D1","D2","D3","D4","D5"]
SCORES = MODELS + DOM + ["M1","M2"]
STAGES = ["001_002","003_004","005_006","007_008","010_011","012","013","014"]


def history_paths():
    """List only the historical tables needed for the selection audit."""
    for stage in STAGES:
        names = ["ensemble_screening","ensemble_nested_metrics"] if stage=="007_008" else ["fold_metrics"]
        if stage in ("005_006","012"):
            names.append("tuning_results")
        for name in names:
            yield BASE/("exp"+stage)/(name+".csv")


def history():
    """Summarize named variants and within-stage rank changes across seeds."""
    tables, grids = [], {}
    for path in history_paths():
        stage = path.parent.name
        d = pd.read_csv(path)
        if path.stem=="tuning_results":
            grids[stage] = len(d[["variant" if "variant" in d else "domain","nu","gamma"]].drop_duplicates())
            continue
        for key,val in [("budget",.05),("scope","overall"),("Type","overall"),("method","batch_rank")]:
            if key in d:
                d=d[d[key]==val].copy()
        if "ensemble" in d:
            d["model"]=d.ensemble if path.stem=="ensemble_screening" else "NESTED"
        if "variant" in d:
            d["model"]=d.variant+("/"+d.model if "model" in d else "")
        if "model" not in d:
            d["model"]="baseline"
        tables.append(d.assign(stage=stage)[["stage","model","seed","fold","ap"]])
    f=pd.concat(tables).groupby(["stage","model","seed","fold"]).ap.mean().reset_index()
    r=f.groupby(["stage","model","seed"]).ap.agg(["mean","std","min","max","count"]).reset_index()
    r["seed_rank"]=r.groupby(["stage","seed"])["mean"].rank(ascending=False)
    r["variants"]=r.groupby("stage").model.transform("nunique")
    r["inner_grid_size"]=r.stage.map(grids)
    r["ap"]=r.groupby(["stage","model"])["mean"].transform("mean")
    r["fold_sd"]=f.groupby(["stage","model"]).ap.transform("std").groupby(
        [f.stage,f.model]).first().reindex(pd.MultiIndex.from_frame(r[["stage","model"]])).values
    nested=r.model.str.contains("NESTED|calibration_and_tuning|ocsvm_tuned",case=False)&r.model.ne("EXP011_NESTED")
    for key,mask in [("screen_best",~nested),("nested_best",nested)]:
        r[key]=r.ap.where(mask).groupby(r.stage).transform("max")
    r["gap"]=r.screen_best-r.nested_best
    return r


def summary(x):
    """Return quantiles in native units, ignoring missing values."""
    q=np.nanpercentile(x,[1,5,25,50,75,95,99])
    return dict(n=len(x),mean=np.nanmean(x),sd=np.nanstd(x,ddof=1) if len(x)>1 else np.nan,
                median=q[3],iqr=q[4]-q[2],**dict(zip("p01 p05 p25 p50 p75 p95 p99".split(),q)))


def edges(x):
    return np.r_[-np.inf,np.unique(np.percentile(x,np.arange(10,100,10))),np.inf]


def shift(a,b,scale):
    """Use development deciles with half-count smoothing and open tails."""
    bins=edges(a)
    p,q=[np.histogram(v,bins)[0]+.5 for v in (a,b)]
    p,q=p/p.sum(),q/q.sum()
    sd=np.sqrt((np.var(a,ddof=1)+np.var(b,ddof=1))/2)
    w=wasserstein_distance(a,b)
    return dict(ks=ks_2samp(a,b,method="asymp").statistic,wasserstein=w,
                normalized=w/scale if scale else np.nan,
                smd=(np.mean(b)-np.mean(a))/sd if sd else np.nan,psi=((p-q)*np.log(p/q)).sum())


def targets(d):
    """Keep overlapping labels and mutually exclusive process subsets."""
    a,b=d.process_anomaly,d.machine_failure
    return dict(L1=a,L2=b,L3=a&b,L4=a&~b,sensor=d.sensor_anomaly,random=d.random_failure)


def batches(runs,vault,pred):
    """Join only verified ordered UIDs and retain the original scored cohort."""
    frames,labels=[],[]
    for i,r in enumerate(runs):
        x,y=[pd.read_csv(vault/r[k]["path"],index_col="UID") for k in ("inputs","truth")]
        p=pd.read_csv(pred/"sealed"/f"{i:03}.csv",index_col="UID",float_precision="round_trip")
        if not x.index.is_unique or not x.index.equals(y.index) or not x.index.equals(p.index) or not p.Type.equals(x.Type):
            raise ValueError("Unaligned sealed observations")
        d=x.join(y).join(p.drop(columns="Type")).loc[p.reason=="ok"].copy()
        if d[NUMERIC+SCORES].isna().any().any() or not d.F04.equals(d.F06):
            raise ValueError("Invalid sealed scores")
        for m in MODELS:
            d[m+"_vote"]=d[m+"_P1_0.05"].astype(bool)
            np.testing.assert_array_equal(cal.mask(d.index,d[m].values),d[m+"_vote"])
            for label,y0 in targets(d).items():
                labels.append(dict(run=r["run_id"],scenario=r["scenario"],model=m,label=label,
                                   **metrics(d.index,y0,d[m])))
        d["votes"]=d[[m+"_vote" for m in MODELS]].sum(axis=1)
        frames.append(d[[*NUMERIC,*SCORES,"Type","scenario_id","anomaly_mechanism","severity",
                         "process_anomaly","machine_failure","sensor_anomaly","random_failure","rare_normal",
                         "votes",*[m+"_vote" for m in MODELS]]])
    return pd.concat(frames,verify_integrity=True),pd.DataFrame(labels)


def distributions(dev,data,train):
    """Compare proxy negatives and characterize positive subsets against label-specific negatives."""
    center=train.median()
    scale=train.quantile(.75)-train.quantile(.25)
    ref=dev.loc[dev[TARGET]==0]
    quant,changes,corr=[],[],[]
    normals={"AI4I":ref}
    for name,g in data[~data.process_anomaly].groupby("scenario_id"):
        normals[name]=g
        if g.sensor_anomaly.any() or g.random_failure.any():
            normals[name+"_clean"]=g[~g.sensor_anomaly & ~g.random_failure]
    for name,g in normals.items():
        for c in NUMERIC:
            quant.append(dict(group=name,feature=c,**summary(g[c])))
            changes.append(dict(group=name,feature=c,sensor=g.sensor_anomaly.sum() if name!="AI4I" else None,
                                random=g.random_failure.sum() if name!="AI4I" else None,
                                **shift(ref[c],g[c],scale[c])))
        for method in ("pearson","spearman"):
            a,b=[z[NUMERIC].corr(method) for z in (ref,g)]
            for c in NUMERIC:
                for k in NUMERIC:
                    corr.append(dict(group=name,method=method,x=c,y=k,reference=a.loc[c,k],
                                     value=b.loc[c,k],delta=b.loc[c,k]-a.loc[c,k]))
        for x,y in [(NUMERIC[3],NUMERIC[2]),(NUMERIC[0],NUMERIC[1])]:
            for interval,s in g.groupby(pd.cut(g[x],edges(ref[x])),observed=True):
                quant.append(dict(group=name,feature=y,condition=f"{x} {interval}",**summary(s[y])))
    for label,g,pos in [("AI4I_failure",dev,dev[TARGET].astype(bool)),
                        ("synthetic_failure",data,data.machine_failure),("synthetic_process",data,data.process_anomaly)]:
        positive,negative=g[pos],g[~pos]
        slices=[("all",positive)]
        for key in (["Type"] if g is dev else ["Type","anomaly_mechanism","severity","process_anomaly","machine_failure","scenario_id"]):
            slices.extend((f"{key}={k}",v) for k,v in positive.groupby(key))
        for c in NUMERIC+SCORES:
            v=(g[c]-center[c]).abs() if c in NUMERIC else g[c]
            neg=negative[c]
            bins=np.r_[-np.inf,np.unique(np.percentile(neg,np.arange(1,100))),np.inf]
            p=np.histogram(neg,bins)[0]/len(neg)
            base=summary(neg)
            quant.append(dict(group=label,feature=c,subset="negative",**base))
            for key,s in slices:
                stats=summary(s[c])
                if key=="all":
                    stats.update(ap=average_precision_score(pos,v),auc=roc_auc_score(pos,v))
                quant.append(dict(group=label,feature=c,subset=key,
                    overlap=np.minimum(p,np.histogram(s[c],bins)[0]/len(s)).sum(),
                    median_shift_iqr=(stats["median"]-base["median"])/base["iqr"] if base["iqr"] else np.nan,**stats))
    return pd.DataFrame(quant),pd.DataFrame(changes),pd.DataFrame(corr)

def score_tables(dev,data,bundle,limits):
    """Distinguish Q3 ranks from unbounded tail and decision scores."""
    train=bundle["train"]
    fit=dev.loc[train.index]
    groups=[("fit",fit),("calibration",dev.drop(train.index)),*data.groupby("scenario_id")]
    dist,diag=[],[]
    for name,g in groups:
        z=g.copy()
        z["tail_contribution"]=.7*cal.calibrated_rank(bundle["d4_reference"],g.F02.values)
        z["domain_contribution"]=z.F03-z.tail_contribution
        z["power_wins"]=(z.M1>z.F02).astype(float)
        z["thermal_contribution"]=.5*z.M2
        z["tail_half"]=.5*z.F02
        top=z[DOM].rank(axis=1,ascending=False,method="first").le(2)
        for c in DOM:
            z[c+"_top2"]=top[c].astype(float)
        for c in SCORES:
            x=z[c]
            a=fit[c]
            row=dict(group=name,score=c,unique=x.nunique(),tie_rate=1-x.nunique()/len(x),
                     below=(x<a.min()).mean(),above=(x>a.max()).mean(),minimum=a.min(),maximum=a.max(),
                     zero=(x==0).mean(),one=(x==1).mean())
            if c in limits:
                row.update(threshold=limits[c],p2_rate=(x>=limits[c]).mean())
            if c in DOM:
                model=bundle["domains"][c]
                raw=-model.decision(z[NUMERIC])/model.dual_sum
                ref=bundle["reference"][c]
                row.update(dual=model.dual_sum,raw_median=np.median(raw),ref_min=min(ref),ref_max=max(ref),
                           raw_below=(raw<min(ref)).mean(),raw_above=(raw>max(ref)).mean())
                np.testing.assert_allclose(cal.transform("Q3",ref,raw),x,atol=1/len(ref))
            diag.append(row)
        for target in (["process_anomaly","machine_failure"] if "process_anomaly" in g else [TARGET]):
            for status,part in [("all",z),*z.groupby(target)]:
                for c in SCORES+list(z.columns[len(g.columns):]):
                    dist.append(dict(group=name,target=target,status=status,score=c,**summary(part[c])))
    return pd.DataFrame(dist),pd.DataFrame(diag)


def errors(data,train,limits):
    """Aggregate native and relative values by P1 outcome, with P2 and overlap rates."""
    z=(data[NUMERIC]-train.median())/(train.quantile(.75)-train.quantile(.25))
    base=pd.concat([data,z.add_prefix("iqr_")],axis=1)
    keys=["scenario_id","anomaly_mechanism","severity","rare_normal","sensor_anomaly","random_failure"]
    columns=NUMERIC+list(z.add_prefix("iqr_"))+SCORES+["votes","p2","shared"]
    frames=[]
    for m in MODELS:
        vote=base[m+"_vote"]
        base["p2"]=base[m]>=limits[m]
        base["shared"]=base.votes>vote.astype(int)
        base["outcome"]=np.where(base.process_anomaly,np.where(vote,"TP","FN"),np.where(vote,"FP","TN"))
        gb=base.groupby(keys+["outcome"])
        frames.append(gb[columns].mean().assign(n=gb.size(),model=m).reset_index())
    e=pd.concat(frames)
    return e[e.outcome.isin(["TP","FN"])],e[e.outcome.isin(["FP","TN"])]


def cross_tables(local,stage):
    """Replay every generation stream and verify model files before pairing."""
    meta=json.loads((local/"datasets.json").read_text())
    if meta["plan"]!=json.loads(json.dumps(PLAN)) or len(meta["models"])!=15 or len(meta["records"])!=45:
        raise ValueError("Incomplete diagnostic plan")
    for row in meta["models"]:
        if digest(local/row["file"])!=row["sha256"]:
            raise ValueError("Diagnostic model changed")
    for r in meta["records"]:
        x,y=simulate(r["scenario"],r["role"],SEEDS[r["role"]].index(r["seed"]))
        if (frame_hash(x),frame_hash(y))!=(r["data_hash"],r["truth_hash"]):
            raise ValueError("Generation replay mismatch")
    meta.update(local="protected_exp017a",cross_sha256=digest(local/"cross.csv"),replayed=45)
    dump(stage/"diagnostic_dataset_manifest.json",meta)
    d=pd.read_csv(local/"cross.csv")
    delta=paired(d)
    if len(delta)!=150:
        raise ValueError("Incomplete pairing")
    a=pd.read_csv(BASE/"exp015/model_comparison.csv")
    a=a[a.id.isin(MODELS)].assign(experiment="E1",train="AI4I",test="AI4I",model=a.id[a.id.isin(MODELS)],
        target="machine_failure",ap=a.ap_mean,precision=a.precision_at_k_mean,recall=a.recall_at_k_mean,roc_auc=a.roc_auc_mean)
    b=pd.read_csv(BASE/"exp017/batch_metrics.csv")
    b=b[(b.policy=="P1")&(b.budget==.05)&b.model.isin(MODELS)]
    b=b.assign(experiment="E2",train="AI4I",test=b.scenario,rows=b.n)
    return pd.concat([a[d.columns.intersection(a.columns)],b[d.columns.intersection(b.columns).tolist()+["requested"]],d]),delta

def analyse(stage,local,dev,bundle,limits,runs,vault,pred,before):
    """Write only staged outputs, failing on drift or incomplete records."""
    cross,delta=cross_tables(local,stage)
    hist=history()
    print("Verified reconstruction and history",flush=True)
    data,labels=batches(runs,vault,pred)
    print("Matched sealed predictions",len(data),flush=True)
    values,domains,_=score(bundle,dev[NUMERIC])
    dev=dev.assign(**values,**domains)
    train=dev.loc[dev.split=="train",NUMERIC]
    if train.empty:
        raise ValueError("Missing reference train")
    quant,changes,corr=distributions(dev,data,train)
    dist,diag=score_tables(dev,data,bundle,limits)
    missed,false=errors(data,train,limits)
    tables=dict(distribution_shift_metrics=changes,feature_quantiles=quant,correlation_shift=corr,
                label_comparison=labels,score_distribution_metrics=dist,calibration_diagnostics=diag,
                cross_environment_metrics=cross,paired_deltas=delta,selection_bias_diagnostics=hist,
                missed_anomaly_analysis=missed,false_alarm_analysis=false)
    for name,t in tables.items():
        t.to_csv(stage/(name+".csv"),index=False,float_format="%.10g")
    from generalization_report import publish
    publish(stage,tables,before,len(data))
