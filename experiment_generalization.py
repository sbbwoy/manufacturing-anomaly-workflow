"""EXP-017A protected diagnostic workflow."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threadpoolctl import threadpool_limits

import experiment_independent as prior
from experiment_freeze import ROOT, DEST, inputs, development, digest, dump, prior as base
from freeze_publication import verify,load_verified
from generalization_cross import MODELS,run_cross

LOCAL=ROOT/"protected_exp017a"
OUTPUT=ROOT/"artifacts/experiments/exp017a"


def run(vault,pred,phase):
    """Verify previous inputs and seal before both stages; never overwrite a published result."""
    if OUTPUT.exists() or OUTPUT.is_symlink():
        raise FileExistsError(OUTPUT)
    from generalization_diagnostics import history_paths
    common,paths=inputs()
    paths.extend(history_paths())
    for folder in (DEST,prior.GEN,prior.OUTPUT):
        paths.extend(p for p in folder.rglob("*") if p.is_file())
    audit=base.baseline._AccessAudit(ROOT,paths)
    sys.addaudithook(audit)
    try:
        before=base.scaling._sha_snapshot(paths)
        info=verify()
        runs=prior.preflight(vault)
        seal=prior.check_seal(pred)
        manifest=json.loads((prior.OUTPUT/"inference_manifest.json").read_text())
        if digest(pred/"seal.json")!=manifest["seal_sha256"]:
            raise ValueError("Prior predictions changed")
        dev=development(common,before)
        bundle=load_verified()
        policy=json.loads((DEST/"threshold_policy.json").read_text())["P2"]["thresholds"]
        limits={m:policy[m]["0.05"] for m in MODELS}
        with threadpool_limits(1):
            if phase!="report":
                run_cross(LOCAL,dev,info,bundle,limits)
            if phase!="cross":
                from generalization_diagnostics import analyse
                with TemporaryDirectory(dir=OUTPUT.parent) as temp:
                    stage=Path(temp)/"result"
                    stage.mkdir()
                    audit.stage=stage
                    analyse(stage,LOCAL,dev,bundle,limits,runs,vault,pred,before)
                    if audit.denied or before!=base.scaling._sha_snapshot(paths) or prior.check_seal(pred)!=seal or prior.preflight(vault)!=runs:
                        raise RuntimeError("Integrity failure")
                    base.publishing._publish_stage(stage,OUTPUT)
        if audit.denied or before!=base.scaling._sha_snapshot(paths):
            raise RuntimeError("Audit failure")
    finally:
        audit.active=False


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vault",type=Path,required=True)
    parser.add_argument("--predictions",type=Path,required=True)
    parser.add_argument("--phase",choices=["all","cross","report"],default="all")
    args=parser.parse_args()
    run(args.vault.resolve(),args.predictions.resolve(),args.phase)
