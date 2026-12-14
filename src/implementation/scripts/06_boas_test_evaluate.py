#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BOAS EEG | Paper 2 | Step 06: frozen BOAS held-out TEST evaluation.

Reuses the EXACT Step-04 CNN and Step-05 residual BiGRU definitions by
importing their local source files, rather than writing new model classes.

Evaluates the validation-selected seed-2025 CNN and corresponding seed-2025
BiGRU ONCE on 17 BOAS held-out recordings / 15 participants / 17,045 epochs.
The BiGRU receives each WHOLE recording as one sequence, matching Step 05.
Neither model is retrained. No external data are opened. Test performance
must never be used for checkpoint selection or parameter adjustment.

From D:\\BOAS_EEG, with the 'boas_eeg' environment activated:

  python scripts\\06_boas_test_evaluate.py --preflight
  python scripts\\06_boas_test_evaluate.py --evaluate 

The evaluation reserves a NEW output directory before reading TEST EEG.
Existing output files are never overwritten. If the run fails, inspect the
partial directory before choosing a new versioned output name.

Note: BOAS test results have been examined in historical Paper-1 work.
'Test untouched' refers to this new training and checkpoint-selection cycle,
not to the research project's entire history.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score, classification_report, cohen_kappa_score,
    confusion_matrix, f1_score,
)

SEED = 2025
EXPECTED_SPLIT_RECORDINGS = {"train": 92, "validation": 19, "test": 17}
EXPECTED_SPLIT_PEOPLE = {"train": 70, "validation": 15, "test": 15}
EXPECTED_TEST_EPOCHS = 17045
CLASSES = list(range(5))
STAGE_NAMES = ("Wake", "N1", "N2", "N3", "REM")
SPLIT_REL = "data/splits/subject_split_pid_grouped.csv"
CNN_DIR = "outputs/second_paper/boas_cnn_five_seeds_paper_capped_v1"
BIGRU_DIR = "outputs/second_paper/boas_bigru_five_seeds_paper_protocol_v1"
RESULT_REL = "outputs/second_paper/boas_heldout/cnn2025_bigru2025_v1"


def project_root() -> Path:
    src = Path(__file__).resolve().parent
    return src.parent if src.name.lower() == "scripts" else src


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_new(path: Path, obj: dict) -> None:
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def import_source(path: Path, name: str):
    if not path.is_file():
        raise FileNotFoundError(f"Missing training script required for EXACT architecture: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import training source: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def require(condition: bool, why: str) -> None:
    if not condition:
        raise RuntimeError(why)


def metric_scores(y: np.ndarray, pred: np.ndarray) -> dict[str, float | None]:
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    require(y.shape == pred.shape and len(y) > 0, "Invalid truth/prediction sizes")
    result = {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=CLASSES, zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", labels=CLASSES, zero_division=0)),
        "cohen_kappa": float(cohen_kappa_score(y, pred, labels=CLASSES)),
        "n1_f1": float(f1_score(y, pred, average="macro", labels=[1], zero_division=0)),
    }
    return {key: (v if math.isfinite(v) else None) for key, v in result.items()}


def preflight(root: Path) -> dict:
    """Verify provenance/paths WITHOUT opening BOAS TEST NPZ contents."""
    files = {
        "split": root / SPLIT_REL,
        "cnn_selected": root / CNN_DIR / "five_seed_selection.json",
        "bigru_selected": root / BIGRU_DIR / "five_seed_bigru_selection.json",
        "cnn_checkpoint": root / CNN_DIR / f"seed_{SEED}" / "best_validation_model.pt",
        "cnn_summary": root / CNN_DIR / f"seed_{SEED}" / "validation_summary.json",
        "bigru_checkpoint": root / BIGRU_DIR / f"seed_{SEED}" / "best_validation_bigru.pt",
        "bigru_summary": root / BIGRU_DIR / f"seed_{SEED}" / "validation_summary.json",
    }
    for name, p in files.items():
        require(p.is_file(), f"Missing {name}: {p}")

    cnn_mod = import_source(root / "scripts" / "04_cnn_train_randomseeds.py", "boas_p2_step04")
    bigru_mod = import_source(root / "scripts" / "05_bigru_train_randomseeds.py", "boas_p2_step05")
    require(tuple(cnn_mod.FIVE_SEEDS) == tuple(bigru_mod.SEEDS), "Step 04/05 seeds disagree")
    require(SEED in cnn_mod.FIVE_SEEDS, "Selected seed not found in Step 04")

    split = pd.read_csv(files["split"], dtype=str)
    require({"participant_id", "pid", "split"}.issubset(split.columns), "BOAS split columns are incomplete")
    require(split.participant_id.notna().all() and not split.participant_id.duplicated().any(),
            "Duplicate/missing recording ID in BOAS split")
    require(split.pid.notna().all() and split.split.isin(EXPECTED_SPLIT_RECORDINGS).all(),
            "Invalid PIDs or partition names")
    require(not split.groupby("pid")["split"].nunique().gt(1).any(), "BOAS participant leakage")
    for part in EXPECTED_SPLIT_RECORDINGS:
        grp = split.loc[split.split == part]
        require(len(grp) == EXPECTED_SPLIT_RECORDINGS[part],
                f"{part}: unexpected recording count {len(grp)}")
        require(grp.pid.nunique() == EXPECTED_SPLIT_PEOPLE[part],
                f"{part}: unexpected participant count {grp.pid.nunique()}")
    test = split.loc[split.split == "test", ["participant_id", "pid"]].copy()
    # IMPORTANT: Existence check ONLY. No test labels or EEG are opened here.
    for rec in test.participant_id:
        require((root / "data" / "processed" / "boas_epochs" / f"{rec}.npz").is_file(),
                f"Missing test recording: {rec}")

    split_hash = sha256(files["split"])
    cnn_hash = sha256(files["cnn_checkpoint"])
    bigru_hash = sha256(files["bigru_checkpoint"])
    cnn_selection = read_json(files["cnn_selected"])
    bigru_selection = read_json(files["bigru_selected"])
    cnn_summary = read_json(files["cnn_summary"])
    bigru_summary = read_json(files["bigru_summary"])

    require(cnn_selection.get("all_five_complete") is True and
            cnn_selection.get("best_seed_validation_macro_f1") == SEED and
            cnn_selection.get("boas_test_used") is False,
            "Step 04 CNN seed selection does not match seed 2025")
    require(bigru_selection.get("all_complete") is True and
            bigru_selection.get("best_seed_by_validation_kappa") == SEED and
            bigru_selection.get("boas_test_used") is False and
            bigru_selection.get("best_pair_selected_using_external_data") is False,
            "Step 05 hybrid selection differs or used external data")
    require(cnn_summary.get("seed") == SEED and
            cnn_summary.get("architecture") == cnn_mod.ARCHITECTURE and
            cnn_summary.get("train_scope") == "paper-capped" and
            cnn_summary.get("train_epochs") == 23000 and
            cnn_summary.get("validation_epochs") == 17187 and
            cnn_summary.get("split_sha256") == split_hash and
            cnn_summary.get("checkpoint_sha256") == cnn_hash and
            cnn_summary.get("boas_test_used") is False,
            "Step 04 CNN provenance/hash does not match")
    require(bigru_summary.get("cnn_seed") == SEED and
            bigru_summary.get("bigru_seed") == SEED and
            bigru_summary.get("architecture") == bigru_mod.ARCH and
            bigru_summary.get("cnn_sha256") == cnn_hash and
            bigru_summary.get("bigru_sha256") == bigru_hash and
            bigru_summary.get("split_sha256") == split_hash and
            bigru_summary.get("train_epochs") == 85527 and
            bigru_summary.get("validation_epochs") == 17187 and
            bigru_summary.get("sequence_policy") == "whole_recording" and
            bigru_summary.get("boas_test_used") is False,
            "Step 05 BiGRU provenance/hash/sequence policy does not match")
    require(bigru_selection.get("split_sha256") == split_hash,
            "Step 05 selected split differs from current BOAS split")

    # Checkpoint payload integrity: still NO TEST NPZ access.
    cnn_payload = torch.load(files["cnn_checkpoint"], map_location="cpu", weights_only=True)
    hybrid_payload = torch.load(files["bigru_checkpoint"], map_location="cpu", weights_only=True)
    require(cnn_payload.get("seed") == SEED and
            cnn_payload.get("architecture") == cnn_mod.ARCHITECTURE and
            cnn_payload.get("split_sha256") == split_hash and
            cnn_payload.get("boas_test_used") is False,
            "Invalid CNN checkpoint payload")
    require(hybrid_payload.get("cnn_seed") == SEED and
            hybrid_payload.get("bigru_seed") == SEED and
            hybrid_payload.get("architecture") == bigru_mod.ARCH and
            hybrid_payload.get("source_cnn_sha256") == cnn_hash and
            hybrid_payload.get("split_sha256") == split_hash and
            hybrid_payload.get("configuration", {}).get("sequence_policy") == "whole_recording" and
            hybrid_payload.get("boas_test_used") is False,
            "Invalid hybrid checkpoint payload")
    cnn = cnn_mod.SupervisedEEGCNN()
    cnn.load_state_dict(cnn_payload["model_state_dict"], strict=True)
    bigru = bigru_mod.ResidualBiGRU()
    bigru.load_state_dict(hybrid_payload["model_state_dict"], strict=True)
    cnn.eval(); bigru.eval()
    return {
        "files": files, "cnn_sha256": cnn_hash, "bigru_sha256": bigru_hash,
        "split_sha256": split_hash, "split_df": split, "test_df": test,
        "cnn_module": cnn_mod, "bigru_module": bigru_mod,
        "cnn_validation": cnn_summary["validation"],
        "hybrid_validation": bigru_summary["validation"],
        "cnn_epoch": cnn_summary["best_epoch"],
        "bigru_epoch": bigru_summary["best_epoch"],
    }


def read_test_record(root: Path, recording_id: str):
    """Called only AFTER --evaluate and output reservation."""
    path = root / "data" / "processed" / "boas_epochs" / f"{recording_id}.npz"
    with np.load(path, allow_pickle=False) as z:
        required = {"X", "y", "original_indices"}
        require(required.issubset(z.files), f"Test NPZ missing fields: {path}")
        x = np.asarray(z["X"], dtype=np.float32)
        y = np.asarray(z["y"], dtype=np.int64)
        ix = np.asarray(z["original_indices"], dtype=np.int64)
    n = len(y)
    require(n > 0 and x.shape == (n, 6, 3840) and ix.shape == (n,),
            f"Unexpected shapes: {path}")
    require(np.isfinite(x).all() and np.isin(y, CLASSES).all(),
            f"Invalid test input or stage labels: {path}")
    require(len(set(ix.tolist())) == n and (n < 2 or np.all(np.diff(ix) > 0)),
            f"Non-monotonic test epoch indices: {path}")
    return x, y, ix


@torch.inference_mode()
def infer_one(cnn, bigru, x: np.ndarray, device: torch.device, batch_size: int):
    """Exactly same CNN.features + CNN.classifier + whole-recording GRU as Step 05."""
    cnn.eval(); bigru.eval()
    features, baseline_logits = [], []
    for start in range(0, len(x), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(x[start:start + batch_size])).to(device)
        ff = cnn.features(xb)
        ll = cnn.classifier(ff)
        require(tuple(ff.shape[1:]) == (128, 1) and tuple(ll.shape[1:]) == (5, 1),
                "Unexpected CNN feature or classifier shape")
        features.append(ff.squeeze(-1).cpu())
        baseline_logits.append(ll.squeeze(-1).cpu())
    feat = torch.cat(features, dim=0)
    base = torch.cat(baseline_logits, dim=0)
    require(len(feat) == len(x) == len(base), "CNN inference lost test epochs")
    hybrid_logits = bigru(feat.unsqueeze(0).to(device), base.to(device))
    return (base.argmax(-1).numpy().astype(np.int64),
            hybrid_logits.argmax(-1).cpu().numpy().astype(np.int64))


def confusion_rows(model: str, y: np.ndarray, pred: np.ndarray, scope: str = "pooled"):
    cm = confusion_matrix(y, pred, labels=CLASSES)
    return [
        {"scope": scope, "model": model, "true_stage": STAGE_NAMES[i],
         "predicted_stage": STAGE_NAMES[j], "count": int(cm[i, j])}
        for i in CLASSES for j in CLASSES
    ]


def evaluate(root: Path, info: dict, device: torch.device, batch_size: int, output: Path) -> None:
    # Refuse ALL overwrites and reserve destination BEFORE opening test labels.
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    write_json_new(output / "RUN_STATUS.json", {
        "status": "IN_PROGRESS", "started_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Directory reserved before loading held-out test; never overwrite outputs",
    })

    cnn = info["cnn_module"].SupervisedEEGCNN().to(device)
    bigru = info["bigru_module"].ResidualBiGRU().to(device)
    cnn_payload = torch.load(info["files"]["cnn_checkpoint"], map_location="cpu", weights_only=True)
    hybrid_payload = torch.load(info["files"]["bigru_checkpoint"], map_location="cpu", weights_only=True)
    cnn.load_state_dict(cnn_payload["model_state_dict"], strict=True)
    bigru.load_state_dict(hybrid_payload["model_state_dict"], strict=True)
    cnn.eval(); bigru.eval()
    for m in (cnn, bigru):
        for p in m.parameters():
            p.requires_grad_(False)

    test_rows, recording_rows = [], []
    participant_data = {}
    truth_all, cnn_all, hybrid_all = [], [], []
    expected_test_ids = info["test_df"].participant_id.tolist()
    print(f"STEP 06 | BOAS held-out test on {len(expected_test_ids)} recordings | seed={SEED} | {device}", flush=True)
    for i, row in enumerate(info["test_df"].itertuples(index=False), 1):
        x, y, ix = read_test_record(root, row.participant_id)
        pred_c, pred_h = infer_one(cnn, bigru, x, device, batch_size)
        del x
        require(y.shape == pred_c.shape == pred_h.shape, "Unequal test prediction lengths")
        for index, label, c, h in zip(ix, y, pred_c, pred_h):
            test_rows.append({"recording_id": row.participant_id, "pid": row.pid,
                              "original_epoch_index": int(index), "y_true": int(label),
                              "cnn_prediction": int(c), "hybrid_prediction": int(h)})
        for name, pred in (("cnn", pred_c), ("hybrid", pred_h)):
            recording_rows.append({"recording_id": row.participant_id, "pid": row.pid,
                                   "model": name, "n_epochs": len(y), **metric_scores(y, pred)})
        participant_data.setdefault(row.pid, []).append((y, pred_c, pred_h))
        truth_all.append(y); cnn_all.append(pred_c); hybrid_all.append(pred_h)
        print(f"  {i:02d}/{len(expected_test_ids)} {row.participant_id}: {len(y)} epochs", flush=True)

    y = np.concatenate(truth_all)
    pred_c = np.concatenate(cnn_all)
    pred_h = np.concatenate(hybrid_all)
    require(len(y) == EXPECTED_TEST_EPOCHS,
            f"BOAS held-out expected {EXPECTED_TEST_EPOCHS} epochs, got {len(y)}")
    require(len(test_rows) == EXPECTED_TEST_EPOCHS and
            len({(r['recording_id'], r['original_epoch_index']) for r in test_rows}) == EXPECTED_TEST_EPOCHS,
            "Duplicate/missing epoch keys in paired test predictions")
    require(len(participant_data) == EXPECTED_SPLIT_PEOPLE["test"],
            "BOAS held-out participant count changed")

    pooled = []
    reports = {}
    confusion = []
    for name, pred in (("cnn", pred_c), ("hybrid", pred_h)):
        pooled.append({"model": name, "n_subjects": len(participant_data),
                       "n_recordings": len(expected_test_ids), "n_epochs": len(y),
                       **metric_scores(y, pred)})
        reports[name] = classification_report(y, pred, labels=CLASSES,
                                              target_names=STAGE_NAMES, output_dict=True,
                                              zero_division=0)
        confusion.extend(confusion_rows(name, y, pred))

    subject_rows = []
    for pid, entries in participant_data.items():
        yy = np.concatenate([v[0] for v in entries])
        cc = np.concatenate([v[1] for v in entries])
        hh = np.concatenate([v[2] for v in entries])
        for name, pred in (("cnn", cc), ("hybrid", hh)):
            subject_rows.append({"pid": pid, "model": name, "n_recordings": len(entries),
                                 "n_epochs": len(yy), **metric_scores(yy, pred)})

    def csv_new(name: str, rows: list[dict]) -> None:
        require(bool(rows), f"Nothing to write to {name}")
        with (output / name).open("x", newline="", encoding="utf-8") as f:
            pd.DataFrame(rows).to_csv(f, index=False)

    csv_new("paired_epoch_predictions.csv", test_rows)
    csv_new("pooled_metrics.csv", pooled)
    csv_new("per_recording_metrics.csv", recording_rows)
    csv_new("per_subject_metrics.csv", subject_rows)
    csv_new("confusion_matrices_long.csv", confusion)
    write_json_new(output / "classification_report.json", reports)
    write_json_new(output / "experiment_provenance.json", {
        "experiment": "Paper2_BOAS_heldout_selected_pair",
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "selected_cnn_seed": SEED, "selected_bigru_seed": SEED,
        "selection_rule": "BOAS validation Cohen kappa of paired BiGRU; no TEST-based selection",
        "cnn_validation": info["cnn_validation"],
        "hybrid_validation": info["hybrid_validation"],
        "cnn_best_epoch": info["cnn_epoch"], "hybrid_best_epoch": info["bigru_epoch"],
        "cnn_checkpoint": str(info["files"]["cnn_checkpoint"].relative_to(root)).replace("\\", "/"),
        "bigru_checkpoint": str(info["files"]["bigru_checkpoint"].relative_to(root)).replace("\\", "/"),
        "cnn_checkpoint_sha256": info["cnn_sha256"],
        "bigru_checkpoint_sha256": info["bigru_sha256"],
        "split_sha256": info["split_sha256"],
        "cnn_architecture": info["cnn_module"].ARCHITECTURE,
        "hybrid_architecture": info["bigru_module"].ARCH,
        "cnn_train_epochs": 23000, "bigru_train_epochs": 85527,
        "test_recordings": len(expected_test_ids), "test_subjects": len(participant_data),
        "test_epochs": len(y), "test_recording_ids": expected_test_ids,
        "channel_order": ["F3", "F4", "C3", "C4", "O1", "O2"],
        "class_names": list(STAGE_NAMES), "sequence_policy": "whole_recording",
        "device": str(device), "cnn_batch_size": batch_size,
        "torch": torch.__version__, "python": platform.python_version(),
        "notes": [
            "All CNN and BiGRU weights frozen; labels used only for scoring",
            "Whole-recording BiGRU sequences match Step05; indices may contain QC gaps",
            "No external data or EESM19 are read in this step",
            "Original historical Paper1 custom model source not independently verified",
            "Historical Paper1 BOAS test previously inspected in this project",
        ],
    })
    (output / "RUN_STATUS.json").write_text(json.dumps({
        "status": "COMPLETED", "finished_utc": datetime.now(timezone.utc).isoformat(),
        "paired_test_epochs": len(y), "selected_seed": SEED,
    }, indent=2) + "\n", encoding="utf-8")
    print("\nBOAS HELD-OUT TEST RESULTS (frozen selected pair):", flush=True)
    print(pd.DataFrame(pooled).to_string(index=False), flush=True)
    print(f"\nSTEP 06 COMPLETE: {output}", flush=True)
    print("Do not adjust selected models or preprocessing using BOAS test outcomes.", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, default=project_root())
    parser.add_argument("--preflight", action="store_true", help="Inspect checkpoints and file existence only; no TEST data opened")
    parser.add_argument("--evaluate", action="store_true", help="Run frozen-model held-out BOAS evaluation ONCE")
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path(RESULT_REL),
                        help="NEW, nonexistent result folder. Never replace a previous evaluation.")
    args = parser.parse_args()
    if args.preflight == args.evaluate:
        parser.error("Specify exactly one of --preflight or --evaluate")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    root = args.project_root.resolve()
    info = preflight(root)
    print(f"PREFLIGHT PASSED: selected CNN+BiGRU seed={SEED}; checkpoints, split and hashes verified.")
    print("BOAS TEST EEG and labels have NOT been read by preflight.")
    print(f"Expecting: {EXPECTED_SPLIT_PEOPLE['test']} participants / "
          f"{EXPECTED_SPLIT_RECORDINGS['test']} recordings / {EXPECTED_TEST_EPOCHS} epochs")
    if args.preflight:
        return 0
    resolved = "cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device)
    if resolved == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    out = args.output if args.output.is_absolute() else root / args.output
    evaluate(root, info, torch.device(resolved), args.batch_size, out.resolve())
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, KeyError, IndexError) as err:
        print(f"ERROR: {type(err).__name__}: {err}", file=sys.stderr, flush=True)
        raise SystemExit(2) from err
