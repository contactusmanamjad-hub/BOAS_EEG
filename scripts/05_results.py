"""Step 5: display verified frozen external results or fresh source metrics."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
from src.workflow import ROOT,workspace_arg,workspace,sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    workspace_arg(p)
    p.add_argument("--mode",choices=("source","saved"),default="saved")
    p.add_argument("--publication",action="store_true",help="Generate publication figures and tables from verified frozen results")
    p.add_argument("--additional-inference",action="store_true",help="Run separate frozen-checkpoint BOAS gap ablation and matched GPU timing before publication")
    p.add_argument("--gpu",type=int,default=0,help="CUDA device index for optional inference")
    a=p.parse_args()
    if a.additional_inference and not a.publication: p.error("--additional-inference requires --publication")
    if a.publication:
        if a.mode != "saved": p.error("--publication requires saved mode")
        from src.visualization import generate
        if a.additional_inference:
            from src.visualization import load_data
            load_data(ROOT)  # Fail before new inference if frozen publication evidence is invalid.
            from src.publication_experiments import run
            try:
                run(ROOT, a.gpu)
            except Exception:
                # A new GPU experiment must never prevent frozen-results publication.
                print("Additional inference failed; generating the verified frozen-results package before reporting the error.",flush=True)
                generate(ROOT)
                raise
        generate(ROOT)
        return
    import pandas as pd
    if a.mode=="saved":
        folder=ROOT/"outputs/final_results"
        m=json.loads((folder/"PROVENANCE.json").read_text())
        for name,digest in m["files"].items():
            if sha(folder/name)!=digest: raise SystemExit(f"Checksum mismatch: {name}")
        d=pd.read_csv(folder/"external_summary.csv")
        d=d.loc[d.population.eq("strict_qc"),["model","condition","accuracy_mean","macro_f1_mean","macro_f1_std"]]
        for col in ("accuracy_mean","macro_f1_mean","macro_f1_std"): d[col]*=100
        print("Historical external results (strict QC, percentages):")
        print(d.sort_values("macro_f1_mean",ascending=False).to_string(index=False,float_format=lambda x:f"{x:.3f}"))
    else:
        w=workspace(a.workspace)
        folder=w/"outputs/second_paper/boas_heldout/optimized_five_seed_L1_v1"
        # Read only the five verified, seed-specific source prediction metric outputs.
        frames=[]
        from src.workflow import SEEDS
        for seed in SEEDS:
            d=folder/f"seed_{seed}"
            m=json.loads((d/"EVALUATION_COMPLETED.json").read_text())
            name="pooled_metrics.csv"
            if sha(d/name)!=m["files"][name]: raise SystemExit(f"Checksum mismatch: {d/name}")
            frames.append(pd.read_csv(d/name))
        d=pd.concat(frames,ignore_index=True)
        print("Fresh BOAS held-out CNN/MLP/BiGRU pooled five-seed metrics (fractions):")
        print(d.groupby("model")[["accuracy","macro_f1"]].agg(["mean","std"]).to_string())

if __name__=="__main__": main()
