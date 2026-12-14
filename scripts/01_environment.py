"""Step 1: check the Python environment and CUDA devices."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import importlib
import subprocess
from src.workflow import ROOT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--require-gpu",action="store_true")
    args=p.parse_args()
    print("Project:", ROOT)
    print("Python:",sys.version.split()[0])
    for name in ("numpy","pandas","scipy","mne","torch","sklearn","matplotlib","h5py","openpyxl"):
        mod=importlib.import_module(name)
        print(name,getattr(mod,"__version__","available"))
    subprocess.run([sys.executable,"-m","pip","check"],check=True,timeout=60)
    import torch
    print("CUDA available:",torch.cuda.is_available(),"| PyTorch CUDA:",torch.version.cuda)
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    if args.require_gpu and not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for the original training protocol.")
    print("ENVIRONMENT_CHECK_PASSED")

if __name__=="__main__": main()
