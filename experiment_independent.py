"""EXP-017 staged integrity, blind inference, and post-seal evaluation."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from experiment_freeze import ROOT, digest, dump, inputs, prior
from freeze_publication import verify, DEST

GEN = ROOT/"artifacts/experiments/exp016"
OUTPUT = GEN.parent/"exp017"
LOCAL = ROOT/"protected_exp017_predictions"


def preflight(vault):
    """Verify frozen metadata and raw file bytes without parsing truth records."""
    frozen = verify()
    if frozen["alias"]!="F04" or frozen["choice"]!="M1:max":
        raise ValueError("F06 alias mismatch")
    dataset = json.loads((GEN/"dataset_manifest.json").read_text())
    config = GEN/"generator_config.yaml"
    seeds = list(range(16101,16106))
    settings = json.loads(config.read_text())
    if (digest(config)!=dataset["config_sha256"] or digest(ROOT/"synthetic_process.py")!=settings["source_sha256"]
            or settings["evaluation_seeds"]!=seeds):
        raise ValueError("Generator mismatch")
    scenarios = json.loads((GEN/"scenario_manifest.json").read_text())
    expected = {(s["scenario"],s["requested"],seed) for s in scenarios for seed in seeds}
    runs = dataset["runs"]
    if len(runs)!=55 or len(expected)!=55 or expected!={(r["scenario"],r["requested"],r["seed"]) for r in runs}:
        raise ValueError("Expected 55 registered batches")
    if len({r["run_id"] for r in runs})!=55 or dataset["rows"]!=550000:
        raise ValueError("Invalid batch manifest")
    for run in runs:
        for kind in ("inputs","truth"):
            item = run[kind]
            path = vault/item["path"]
            if (path.resolve()!=path or path.parent!=vault/kind or path.stem!=run["run_id"]
                    or digest(path)!=item["sha256"]):
                raise ValueError(f"Integrity mismatch: {path}")
            with path.open("rb") as stream:
                if sum(1 for _ in stream)!=10001:
                    raise ValueError("Unexpected row count")
    return runs


def check_seal(folder):
    """Require all 55 predictions and diagnostics to match their sealed digests."""
    saved = json.loads((folder/"seal.json").read_text())
    if len(saved)!=110 or saved!={p.name:digest(p) for p in (folder/"sealed").iterdir()}:
        raise ValueError("Prediction seal mismatch")
    return saved


def infer(vault):
    if LOCAL.exists() or OUTPUT.exists():
        raise FileExistsError("Existing evaluation")
    runs = preflight(vault)
    with TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp)
        blind = stage/"blind"
        blind.mkdir()
        (stage/"sealed").mkdir()
        for i,r in enumerate(runs):
            p = blind/f"{i:03}.csv"
            shutil.copyfile(vault/r["inputs"]["path"],p)
            if digest(p)!=r["inputs"]["sha256"]:
                raise ValueError("Blind input changed")
        subprocess.run([sys.executable,"-B",str(ROOT/"synthetic_inference.py"),str(stage),str(vault)],check=True)
        check_seal(stage)
        for p in blind.iterdir():
            p.unlink()
        blind.rmdir()
        stage.rename(LOCAL)


def run(vault,phase):
    if OUTPUT.exists() or OUTPUT.is_symlink():
        raise FileExistsError(OUTPUT)
    paths = inputs()[1]+[p for d in (DEST,GEN) for p in d.rglob("*") if p.is_file()]
    monitor = prior.baseline._AccessAudit(ROOT,paths)
    sys.addaudithook(monitor)
    try:
        before = prior.scaling._sha_snapshot(paths)
        if phase!="evaluate":
            infer(vault)
        if phase!="infer":
            seal = check_seal(LOCAL)
            runs = preflight(vault)
            from synthetic_metrics import evaluate
            with TemporaryDirectory(dir=OUTPUT.parent) as tmp:
                stage = Path(tmp)/"result"
                stage.mkdir()
                monitor.stage = stage
                evaluate(stage,LOCAL,vault,runs,seal)
                check_seal(LOCAL)
                if monitor.denied or before!=prior.scaling._sha_snapshot(paths):
                    raise RuntimeError("Protected access or changed artifact")
                dump(stage/"integrity_verification.json",dict(sha256={str(p.relative_to(ROOT)):h for p,h in before.items()},
                    preserved=True,protected_attempts=0,verified_csv=110,uid_rows=550000,alias="F06=F04"))
                prior.publishing._publish_stage(stage,OUTPUT)
        if monitor.denied or before!=prior.scaling._sha_snapshot(paths):
            raise RuntimeError("Audit failure")
    finally:
        monitor.active=False


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vault",type=Path,default=ROOT/"protected_exp017")
    parser.add_argument("--phase",choices=["infer","evaluate","all"],default="all")
    args=parser.parse_args()
    run(args.vault.resolve(),args.phase)