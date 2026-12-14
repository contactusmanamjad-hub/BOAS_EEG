"""Shared execution helpers. Original experiment implementations are immutable."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION = ROOT / "src/implementation/scripts"
SEEDS = (7, 42, 99, 123, 2025)
SOURCE = ('03_boas_preprocessing.py', '04_cnn_train_randomseeds.py', '04b_cnn_train_full_data.py', '04c_cnn_loss_ablation.py', '04d_cnn_multiscale.py', '05_bigru_train_randomseeds.py', '05b_prepare_temporal_features.py', '05c_train_temporal_controls.py', '05d_train_gated_bigru.py', '06_boas_test_evaluate.py', '06b_optimized_boas_evaluation.py', '09_external_protocol_audit.py', '10_external_preprocess.py', '11_external_scientific_review.py', '12_external_evaluation.py', '12b_source_coral_calibration.py', '12c_external_generalization.py', '13_external_statistical_analysis.py', '13_integrated_acquisition_heterogeneity.py', '14a_published_benchmark_pilot.py', '14b_train_published_benchmarks.py', '15_overnight_benchmarks.py', '16_sleepdg_backbone_benchmark.py', '17_benchmark_audit_efficiency.py', '18_eesm17_corrected_evaluation.py', '20_combined_clock_correction.py', '21_combined_external_evaluation.py', '22_combined_error_analysis.py', '23_isruc_tail_sensitivity.py', '24_epctl23_clock_sensitivity.py', '25_deep_validation_sensitivity.py', '26_deep_selected_evaluation.py', '27_cross_dataset_heterogeneity.py', '28_covariance_heterogeneity.py', '29b_stage_spectral_heterogeneity.py', '30_isruc_scorer_agreement.py')
UPSTREAM = {
    "TinySleepNet": ("https://github.com/akaraspt/tinysleepnet.git", "70f45cff92ac0bf0a718e522bc27cca2c63ceff7"),
    "DeepSleepNet": ("https://github.com/akaraspt/deepsleepnet.git", "eb72f9b27af54e6caa1f1bd89a285c58ebfe7779"),
    "SleepDG": ("https://github.com/wjq-learning/SleepDG.git", "01d209d4fda874933a277a88bccdca6e3835e884"),
}

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()

def workspace_arg(parser):
    parser.add_argument("--workspace", type=Path, default=ROOT/"runs/rebuild",
                        help="Dedicated fresh-run directory (default: runs/rebuild)")

def workspace(path, create=False):
    path = path.expanduser().resolve()
    runs = (ROOT/"runs").resolve()
    if runs != ROOT/"runs" or not path.is_relative_to(runs) or path == runs:
        raise SystemExit("Workspace must be a dedicated directory under runs/.")
    marker = path/"WORKSPACE.json"
    if not marker.is_file():
        if not create or (path.exists() and any(path.iterdir())):
            raise SystemExit("Use a new empty workspace or one initialized by stage 02.")
        path.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"kind":"BOAS_FRESH_SOURCE_RUN", "schema":1})+"\n")
    if json.loads(marker.read_text()) != {"kind":"BOAS_FRESH_SOURCE_RUN", "schema":1}:
        raise SystemExit("Invalid workspace marker.")
    # Never copy over existing code or allow symlinked write destinations.
    for dirname in ("scripts", "data", "outputs", "external_models"):
        folder = path/dirname
        if folder.is_symlink():
            raise SystemExit(f"Symlinked workspace directory: {folder}")
        if folder.exists() and any(p.is_symlink() for p in folder.rglob("*")):
            raise SystemExit(f"Workspace contains symlinks: {folder}")
    registry = json.loads((ROOT/"configs/artifact_registry.json").read_text())
    scripts = path/"scripts"
    scripts.mkdir(exist_ok=True)
    for name in SOURCE:
        src = IMPLEMENTATION/name
        expected = registry["original_source_hashes"]["scripts/"+name]
        if sha(src) != expected:
            raise SystemExit(f"Implementation changed: {src}")
        dst = scripts/name
        if dst.exists():
            if sha(dst) != expected:
                raise SystemExit(f"Workspace implementation differs: {dst}")
        else:
            shutil.copy2(src,dst)
    return path

def run(path, script, *args, gpu=None):
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    cmd = [sys.executable,"-B","-u",str(path/"scripts"/script),*map(str,args)]
    print("\n>>> "+" ".join(cmd[3:]), flush=True)
    subprocess.run(cmd,cwd=path,env=env,check=True)

def upstream(path):
    # Reuse local clean pinned repositories if available; otherwise fetch from upstream.
    directory = path/"external_models"
    directory.mkdir(exist_ok=True)
    for name,(url,commit) in UPSTREAM.items():
        dst = directory/name
        if not dst.exists():
            local = ROOT/"external_models"/name
            subprocess.run(["git","clone","--no-hardlinks",str(local) if local.is_dir() else url,str(dst)],check=True)
            subprocess.run(["git","-C",str(dst),"checkout","--detach",commit],check=True)
        actual = subprocess.check_output(["git","-C",str(dst),"rev-parse","HEAD"],text=True).strip()
        dirty = subprocess.check_output(["git","-C",str(dst),"status","--porcelain","--untracked-files=no"],text=True).strip()
        if actual != commit or dirty:
            raise SystemExit(f"Upstream repository mismatch: {dst}")
