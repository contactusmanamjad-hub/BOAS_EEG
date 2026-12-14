"""Step 3: train the source-only CNN, BiGRU and optional published benchmarks."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import subprocess
from src.workflow import ROOT,workspace_arg,workspace,run,upstream,SEEDS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    workspace_arg(p)
    p.add_argument("--gpu",type=int,default=0,help="Physical CUDA device index")
    p.add_argument("--models",choices=("proposed","all"),default="all",help="all includes adapted benchmark models")
    p.add_argument("--run",action="store_true",help="Explicit confirmation to start training")
    a=p.parse_args()
    if not a.run:
        print("Reuse mode: verifying the existing selected checkpoints; no training.", flush=True)
        subprocess.run([sys.executable, "-B", "-u", str(ROOT / "boas.py"), "verify"], cwd=ROOT, check=True)
        print("EXISTING_CHECKPOINTS_VERIFIED")
        return
    w=workspace(a.workspace)
    if not (w/"outputs/data_audit/boas_preprocessing_audit.json").is_file():
        raise SystemExit("Complete stage 02 first.")
    audit=json.loads((w/"outputs/data_audit/boas_preprocessing_audit.json").read_text())
    if audit.get("recordings_failed")!=0 or not audit.get("matches_historical_epochs"):
        raise SystemExit("BOAS preprocessing verification failed.")
    def go(script,*args): run(w,script,*args,gpu=a.gpu)
    go("04b_cnn_train_full_data.py","--prepare-cache")
    go("04c_cnn_loss_ablation.py","--loss-mode","L1","--seeds",*SEEDS)
    go("04c_cnn_loss_ablation.py","--loss-mode","L1","--summary")
    go("05b_prepare_temporal_features.py","--audit")
    for seed in SEEDS:
        go("05b_prepare_temporal_features.py","--seed",seed)
        go("05c_train_temporal_controls.py","--seed",seed,"--models","bigru","mlp")
    go("12b_source_coral_calibration.py","--prepare")
    for seed in SEEDS: go("12b_source_coral_calibration.py","--seed",seed)
    go("12b_source_coral_calibration.py","--summary")
    if a.models=="all":
        upstream(w)
        for model in ("tiny","deep"):
            for seed in (7,2025): go("14a_published_benchmark_pilot.py","--model",model,"--seed",seed)
        for seed in SEEDS:
            for model in ("tiny","deep"): go("14b_train_published_benchmarks.py","--model",model,"--seed",seed)
            # Fixed, validation-selected historical configuration; this does not repeat the selection study.
            go("25_deep_validation_sensitivity.py","--worker","frozen_encoder","--seed",seed)
            go("16_sleepdg_backbone_benchmark.py","--train","--model","sleepdg","--seed",seed)
    print("SOURCE_TRAINING_COMPLETED | selected benchmark configuration fixed in advance")

if __name__=="__main__": main()
