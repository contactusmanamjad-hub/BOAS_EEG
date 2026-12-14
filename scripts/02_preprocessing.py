"""Step 2: reuse existing BOAS data or explicitly rebuild preprocessing."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import runpy
import zipfile
from collections import Counter
from src.workflow import ROOT, IMPLEMENTATION, workspace_arg, workspace, run, sha


def reuse(full=False):
    import numpy as np
    import pandas as pd
    registry = json.loads((ROOT / "configs/artifact_registry.json").read_text())
    impl = IMPLEMENTATION / "03_boas_preprocessing.py"
    if sha(impl) != registry["original_source_hashes"]["scripts/03_boas_preprocessing.py"]:
        raise SystemExit("Original preprocessing implementation checksum mismatch")
    funcs = runpy.run_path(str(impl))
    raw = ROOT / "data/raw/BOAS"
    split_path = ROOT / "data/splits/subject_split_pid_grouped.csv"
    cache = ROOT / "data/processed/boas_epochs"
    if not all(p.exists() for p in (raw / "participants.tsv", split_path, cache)):
        raise SystemExit("Existing BOAS data missing. Use --rebuild or --download for a fresh workspace.")
    if sha(split_path) != registry["protocols"]["source_split"]["sha256"]:
        raise SystemExit("Frozen split checksum mismatch")
    split = funcs["make_split"](funcs["read_participants"](raw / "participants.tsv"))
    if funcs["check_existing_split"](split_path, split) != "validated-existing":
        raise SystemExit("Existing split mismatch")
    manifest = funcs["recording_manifest"](raw, split)
    record_counts = Counter(manifest.split)
    if dict(record_counts) != funcs["EXPECTED_RECORDINGS"]:
        raise SystemExit("Recording counts mismatch")
    counts = Counter()
    for i, row in enumerate(manifest.itertuples(index=False), 1):
        path = cache / f"{row.participant_id}.npz"
        # Read only the signal header in fast mode, never decompress X itself.
        with zipfile.ZipFile(path) as z, z.open("X.npy") as f:
            version = np.lib.format.read_magic(f)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(f)
            elif version == (2, 0):
                shape, _, dtype = np.lib.format.read_array_header_2_0(f)
            else:
                raise ValueError(f"Unsupported NPY header: {path}: {version}")
        with np.load(path, allow_pickle=False) as z:
            y, ix = z["y"], z["original_indices"]
        if (y.ndim != 1 or ix.ndim != 1 or len(y) == 0 or len(ix) != len(y)
                or shape != (len(y), 6, 3840) or dtype != np.dtype("float32")
                or not np.issubdtype(y.dtype, np.integer)
                or not np.issubdtype(ix.dtype, np.integer)
                or not np.isin(y, np.arange(5)).all()
                or ix.min() < 0 or not (np.diff(ix.astype(np.int64)) > 0).all()):
            raise ValueError(f"Invalid array geometry or labels: {path}")
        events = pd.read_csv(raw / row.events_relpath, sep="\t")
        labels = pd.to_numeric(events["stage_hum"], errors="coerce").to_numpy()
        if ix.max() >= len(labels) or not np.array_equal(labels[ix], y):
            raise ValueError(f"Raw annotation mismatch: {path}")
        if full:
            funcs["validate_npz"](path)
        counts[row.split] += len(y)
        if i % 16 == 0 or i == len(manifest):
            print(f"Existing recordings checked: {i}/{len(manifest)}", flush=True)
    if dict(counts) != funcs["EXPECTED_EPOCHS"]:
        raise SystemExit(f"Epoch counts mismatch: {dict(counts)}")
    print("Existing BOAS recordings:", len(manifest))
    print("Epoch counts:", dict(counts))
    print("Signal arrays:", "full validation" if full else "header only; signal payload not rechecked")
    print("No download, data copy or preprocessing performed.")
    print("BOAS_EXISTING_PREPROCESSING_REUSE_READY")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    workspace_arg(p)
    p.add_argument("--rebuild", action="store_true", help="Prepare data in an isolated fresh workspace")
    p.add_argument("--download", action="store_true", help="Download pinned BOAS and build in a fresh workspace")
    p.add_argument("--verify-only", action="store_true", help="Full validation of existing arrays; with --rebuild, validate workspace arrays")
    a = p.parse_args()
    if a.download and a.verify_only:
        p.error("--download and --verify-only are mutually exclusive")
    if not (a.rebuild or a.download):
        reuse(full=a.verify_only)
        return
    w = workspace(a.workspace, create=True)
    if a.download:
        run(w, "03_boas_preprocessing.py", "download")
    if not (w / "data/raw/BOAS/participants.tsv").is_file():
        raise SystemExit(f"Populate {w/'data/raw/BOAS'} with raw data, or rerun with --download.")
    run(w, "03_boas_preprocessing.py", "prepare", "--mode", "verify" if a.verify_only else "build")
    print("BOAS_PREPROCESSING_COMPLETED")

if __name__ == "__main__":
    main()
