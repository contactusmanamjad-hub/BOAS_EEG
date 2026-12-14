"""Step 4: fresh BOAS held-out evaluation or frozen external prediction replay."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import subprocess
from src.workflow import ROOT,workspace_arg,workspace,run,SEEDS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    workspace_arg(p)
    p.add_argument("--mode",choices=("source","saved"),default="saved",help="source: fresh CNN/MLP/BiGRU held-out inference; saved: verified external prediction replay")
    p.add_argument("--gpu",type=int,default=0)
    a=p.parse_args()
    if a.mode=="saved":
        subprocess.run([sys.executable,"-B","-u",str(ROOT/"boas.py"),"replay"],cwd=ROOT,check=True)
        return
    w=workspace(a.workspace)
    for seed in SEEDS:
        for model in ("bigru","mlp"):
            if not (w/f"outputs/second_paper/boas_temporal_controls_L1_v1/{model}/seed_{seed}/validation_summary.json").is_file():
                raise SystemExit("Complete stage 03 first.")
    run(w,"06b_optimized_boas_evaluation.py","--prepare",gpu=a.gpu)
    for seed in SEEDS: run(w,"06b_optimized_boas_evaluation.py","--seed",seed,gpu=a.gpu)
    run(w,"06b_optimized_boas_evaluation.py","--summary",gpu=a.gpu)
    print("SOURCE_HELDOUT_EVALUATION_COMPLETED")

if __name__=="__main__": main()
