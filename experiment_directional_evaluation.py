"""Predeclared EXP-014 selection and outer evaluation."""
from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd

import experiment_baseline_diagnostics as base
import experiment_calibration_models as cal
from experiment_calibration_nested import partitions, metrics
from experiment_model_comparison import _stability_table, METRICS
from experiment_directional_models import bank, forests, SIDES, D4, EXTRA, combine, directional_tail
from preprocess import NUMERIC

REF = {**{f"B{i}":f"B{i}" for i in range(5)}, "B5":"A0", "B6":"NESTED"}
EXPECTED = dict(zip(REF, [.4065,.4608,.4970,.5437,.5409,.5447,.5410]))
TARGET = base.TARGET


def select(train, seed):
    """Rank candidates on three inner folds. Collapse identical score vectors before selection."""
    rows = []
    for i, (a,b) in enumerate(partitions(train, seed)):
        valid = train.iloc[b]
        scores, *_ = bank(train.iloc[a], valid, seed*10+i)
        seen = {}
        for name, score in scores.items():
            if name.startswith("signal:"):
                continue
            original = seen.setdefault(score.tobytes(), name)
            if original == name:
                rows.append(dict(model=name, inner=i, **metrics(valid, score)))
    table = pd.DataFrame(rows).groupby("model").agg(ap=("ap","mean"), recall=("recall_at_k","mean"),
        precision=("precision_at_k","mean"), folds=("inner","count"), sd=("ap","std"))
    table = table.loc[table.folds.eq(3)].sort_values(["ap","recall","precision","sd"], ascending=[False]*3+[True])
    return table.index[0], table.reset_index()


def _refit(train, held, chosen, key):
    # Refit only the selected components plus the D4 comparator.
    from experiment_directional_models import _robust_score, kde, _joint, exclusions
    masks = {"NESTED":{}, "M0":{}}
    for repeat in base.SEEDS:
        rng = np.random.default_rng((key["seed"]*100+key["fold"])*100+repeat)
        x = train.iloc[np.sort(rng.choice(len(train), int(.9*len(train)), replace=False))]
        d4 = _robust_score(x,held,"tail")
        if chosen.startswith("M"):
            parts = chosen.split(":")
            value = d4 if len(parts)==1 else combine([d4,*[directional_tail(x[c],held[c],SIDES[c])
                                                         for c in EXTRA[parts[0]]]],parts[1])
        else:
            value = bank(x,held,key["seed"]*100+key["fold"])[0][chosen]
        for name, score in (("NESTED", value), ("M0",d4)):
            masks[name][repeat] = cal.mask(held.UID,score)
    return _stability_table(key,held,masks,"outer_90pct_shared")


def evaluate_fold(seed, fold, train, held, references):
    """Fit inner choices before consulting outer labels and stored scores."""
    key = dict(seed=seed,fold=fold)
    state = seed*100+fold
    start = perf_counter()
    chosen, config = select(train,state)
    selection = perf_counter()-start
    scores, costs, diagnostics, excluded = bank(train,held,state,True)
    forest_costs = {}
    for name, score, fit, predict in forests(train,held):
        scores[name], costs[name] = score, fit+predict
        forest_costs[name] = dict(fit_seconds=fit,score_seconds=predict)
    scores.update({name:references[col].to_numpy() for name,col in REF.items()})
    if not np.allclose(scores["B5"],scores["M0"],atol=1e-12,rtol=0):
        raise ValueError("D4 baseline mismatch")
    scores["NESTED"] = scores[chosen]
    costs["NESTED"] = costs[chosen]
    masks = {name:cal.mask(held.UID,s) for name,s in scores.items()}
    rows, typed, pairs, comparisons = [], [], [], []
    for name, score in scores.items():
        for budget in cal.BUDGETS:
            flags = cal.mask(held.UID,score,budget)
            row = dict(**key,model=name,budget=budget,**base._metrics(held[TARGET],score,flags),
                       seconds=costs.get(name),**forest_costs.get(name,{}))
            if name.startswith("K"):
                feature = name.split(":")[1]
                ref = "M0" if feature=="D4" else "K0:"+feature
                union = flags | cal.mask(held.UID,scores[ref],budget)
                row.update(unique=len(np.unique(score)), tie_rate=1-len(np.unique(score))/len(score),
                           tail_spearman=cal.rank_correlation(score[union],scores[ref][union]),
                           jaccard=(2*flags.sum()-union.sum())/union.sum())
            rows.append(row)
            if budget == .05 or name in [*REF,"NESTED"]:
                for kind, idx in held.groupby("Type").indices.items():
                    m = base._metrics(held.iloc[idx][TARGET],score[idx],flags[idx])
                    typed.append(dict(**key,model=name,budget=budget,Type=kind,
                                      **{k:m[k] for k in ("recall_at_k","fpr","candidate_rate")}))
    all_rows = pd.DataFrame(rows)
    for ref in REF:
        cohort = all_rows.loc[all_rows.model.eq(ref)].set_index("budget")
        delta = all_rows[["seed","fold","model","budget"]].assign(reference=ref)
        for metric in METRICS:
            delta[metric] = all_rows[metric]-all_rows.budget.map(cohort[metric])
        pairs.append(delta)
    positive = held[TARGET].to_numpy().astype(bool)
    groups = list(combinations(["T0","T1","T2","T3"],2))
    groups += [("M0",n) for n in scores if n.startswith(("signal","M1","M2","M3","M4","M5"))]
    groups += [("NESTED",ref) for ref in REF]
    for a,b in groups:
        left,right = masks[a], masks[b]
        comparisons.append(dict(**key,left=a,right=b,spearman=cal.rank_correlation(scores[a],scores[b]),
            common=(left&right).sum(),jaccard=(left&right).sum()/(left|right).sum(),
            left_only_positive=(left&~right&positive).sum(),right_only_positive=(right&~left&positive).sum()))
    core = [*REF,"M0","T0","T1","T2","T3","NESTED"]
    trace = held[["UID","Type",TARGET]].assign(**key,configuration=chosen)
    oof = trace.assign(**{n:scores[n] for n in core}, candidate=masks["NESTED"])
    explain = pd.concat([oof,held[NUMERIC]],axis=1).assign(
        **{n:v for n,v in scores.items() if n.startswith("signal:")},changed_vs_B4=masks["NESTED"]!=masks["B4"])
    return dict(fold_metrics=all_rows, types=pd.DataFrame(typed), paired_deltas=pd.concat(pairs),
        selected_configurations=config.assign(**key,selected=config.model.eq(chosen),selection_seconds=selection),
        candidate_explanations=explain,oof_scores=oof,model_complementarity=pd.DataFrame(comparisons),
        excluded_training_rows=pd.concat(excluded).assign(**key),bandwidth_diagnostics=pd.DataFrame(diagnostics).assign(**key),
        candidate_stability=pd.DataFrame(_refit(train,held,chosen,key)))