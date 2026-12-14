#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Step 04 | BOAS CNN: five seeded runs using the Paper-1 training protocol.

Paper 2 repeats the training methodology described in EEG_Sleep_Staging.pdf.
The intended study change is FULL EXTERNAL DATA (in later steps), NOT using
all BOAS training epochs for CNN optimization.

Source (BOAS): 92 training recordings / 70 participants / 85,527 eligible
source epochs. As in Paper 1, cap each training recording at 250 epochs using
its fixed, deterministic sampler: 23,000 CNN training epochs in total.
Validation uses all 17,187 epochs from 19 recordings / 15 participants.
Held-out BOAS test is never opened.

Five prespecified initialization seeds: 42, 123, 2025, 7, 99.
CNN, losses, class weighting, optimizer, checkpoint selection, and stopping
follow the PREVIOUS MANUSCRIPT DESCRIPTION: 3 conv blocks (6-32-64-128,
kernels 15/9/7), BN+GELU, first two max-pool, 128-64-5 head with 0.40
dropout; class-balanced CE (N1 x1.5); AdamW LR=0.001, WD=0.0001;
max 30 epochs, batch 32, patience 6, clip norm 5; best val macro-F1.

Important provenance limit: the ORIGINAL custom SupervisedEEGCNN Python class
has not been recovered. This implementation matches the architecture DESCRIBED
in the manuscript but assumes stride=1 and max-pool kernel=2. It is NOT
proven bit-for-bit identical to the originally trained Paper-1 CNN.

Safe single-command workflow (in D:\BOAS_EEG):
    python scripts\04_cnn_train_randomseeds.py --preflight
    python scripts\04_cnn_train_randomseeds.py

The training command builds an internal disk-backed cache if necessary,
without renaming an open Windows memmap directory (fixes WinError 5), and
runs all five seeds SEQUENTIALLY on one CUDA GPU. Output is in a fresh
Paper-2 location, leaving Paper-1 and earlier full-BOAS experiments intact.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import random
import re
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

FIVE_SEEDS = (42, 123, 2025, 7, 99)
EXPECTED_RECORDINGS = {"train": 92, "validation": 19}
EXPECTED_PARTICIPANTS = {"train": 70, "validation": 15}
EXPECTED_EPOCHS = {"train": 85527, "validation": 17187}
EXPECTED_PAPER_CAPPED = 23000
CLASS_NAMES = ("W", "N1", "N2", "N3", "REM")
ARCHITECTURE = "second_paper_cnn_3conv_bn_gelu_pool2_dense64_dropout040_v1"
SPLIT_REL = "data/splits/subject_split_pid_grouped.csv"
CNN_INPUT_SHAPE = (6, 3840)
N1_MULTIPLIER = 1.5
MIN_DELTA = 0.001
PATIENCE = 6
MAX_EPOCHS = 30
POOL_KERNEL = 2
CACHE_RESERVE_GIB = 5.0


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def project_root() -> Path:
    p = Path(__file__).resolve().parent
    return p.parent if p.name.lower() == "scripts" else p


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".writing")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def set_seed(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Some CUDA operations lack deterministic kernels on certain PyTorch builds.
    torch.use_deterministic_algorithms(True, warn_only=True)


class SupervisedEEGCNN(nn.Module):
    """Paper-described 3-convolution, 128-feature CNN.

    The paper specifies widths 6->32->64->128, kernels 15/9/7, BN/GELU,
    pooling in blocks 1 and 2, a 128->64->5 head, and dropout 0.40.
    Pool size 2 and stride 1 are explicit reconstruction assumptions because
    the unavailable historical custom class was not provided.

    Interface for the new temporal model:
      features(x).squeeze(-1) -> [N,128]
      classifier(features(x)) -> [N,5,1]
    """

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(6, 32, kernel_size=15, stride=1, padding=7),
            nn.BatchNorm1d(32), nn.GELU(), nn.MaxPool1d(POOL_KERNEL),
            nn.Conv1d(32, 64, kernel_size=9, stride=1, padding=4),
            nn.BatchNorm1d(64), nn.GELU(), nn.MaxPool1d(POOL_KERNEL),
            nn.Conv1d(64, 128, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm1d(128), nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Conv1d(128, 64, kernel_size=1),
            nn.GELU(), nn.Dropout(p=0.40),
            nn.Conv1d(64, 5, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x)).squeeze(-1)


@dataclass(frozen=True)
class Record:
    partition: str
    subject: str
    recording: str
    path: Path
    total_epochs: int
    used_epochs: int
    bytes: int
    mtime_ns: int


def load_split(root: Path) -> tuple[pd.DataFrame, str]:
    path = root / SPLIT_REL
    if not path.is_file():
        raise FileNotFoundError(f"BOAS subject split missing: {path}")
    df = pd.read_csv(path, dtype=str)
    needed = {"participant_id", "pid", "split"}
    if not needed.issubset(df.columns):
        raise ValueError(f"Split columns missing: {sorted(needed - set(df.columns))}")
    if df["participant_id"].isna().any() or df["participant_id"].duplicated().any():
        raise ValueError("Duplicate/empty BOAS recording identifiers")
    if df["pid"].isna().any():
        raise ValueError("Missing PID in BOAS split")
    if df.groupby("pid")["split"].nunique().gt(1).any():
        raise ValueError("BOAS participant leakage across splits")
    for part in ("train", "validation"):
        section = df.loc[df["split"] == part]
        if len(section) != EXPECTED_RECORDINGS[part]:
            raise ValueError(f"Expected {EXPECTED_RECORDINGS[part]} {part} recordings, got {len(section)}")
        if section.pid.nunique() != EXPECTED_PARTICIPANTS[part]:
            raise ValueError(f"Expected {EXPECTED_PARTICIPANTS[part]} {part} people, got {section.pid.nunique()}")
    print("BOAS train/validation split: 92/19 recordings, 70/15 people, PID-disjoint")
    return df, sha256(path)


def capped_indices(name: str, n: int) -> np.ndarray:
    """Same deterministic per-recording sampling as user's prior script."""
    if n <= 250:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(42 + sum(map(ord, name)))
    return np.sort(rng.choice(n, 250, replace=False))


def inspect_sources(root: Path, df: pd.DataFrame, train_scope: str,
                    detailed: bool = True) -> tuple[list[Record], dict]:
    """Only read BOAS TRAIN and VALIDATION NPZs; never access held-out test."""
    records: list[Record] = []
    stage_counts = {"train": np.zeros(5, dtype=np.int64),
                    "validation": np.zeros(5, dtype=np.int64)}
    full_counts: Counter[str] = Counter()
    included_counts: Counter[str] = Counter()
    for part in ("train", "validation"):
        section = df.loc[df["split"] == part]
        for i, row in enumerate(section.itertuples(index=False), 1):
            rec_id = str(row.participant_id)
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", rec_id):
                raise ValueError(f"Unsafe/unsupported BOAS identifier: {rec_id!r}")
            path = root / "data" / "processed" / "boas_epochs" / f"{rec_id}.npz"
            if not path.is_file():
                raise FileNotFoundError(f"Missing BOAS {part} NPZ: {path}")
            with np.load(path, allow_pickle=False) as z:
                if "X" not in z.files or "y" not in z.files:
                    raise ValueError(f"NPZ missing X/y: {path}")
                x = z["X"]
                y = np.asarray(z["y"])
                if x.ndim != 3 or tuple(x.shape[1:]) != CNN_INPUT_SHAPE:
                    raise ValueError(f"Bad shape: {path} X={x.shape}")
                if y.ndim != 1 or len(y) != len(x) or y.dtype.kind not in "iu":
                    raise ValueError(f"Invalid labels shape/dtype in {path}")
                if len(y) == 0 or not np.isin(y, np.arange(5)).all():
                    raise ValueError(f"Empty/out-of-range staging in {path}")
                if not np.isfinite(x).all():
                    raise ValueError(f"Nonfinite EEG: {path}")
                if x.dtype != np.float32:
                    raise ValueError(f"Expected preprocessed float32 EEG, got {x.dtype}: {path}")
                choice = (capped_indices(rec_id, len(y)) if part == "train" and
                          train_scope == "paper-capped" else slice(None))
                used = len(y[choice])
                full_counts[part] += len(y)
                included_counts[part] += used
                stage_counts[part] += np.bincount(y[choice].astype(np.int64), minlength=5)
            st = path.stat()
            records.append(Record(part, str(row.pid), rec_id, path, len(y), used,
                                  int(st.st_size), int(st.st_mtime_ns)))
            if detailed and (i % 10 == 0 or i == len(section)):
                print(f"  {part}: inspected {i}/{len(section)} recordings", flush=True)
    for part in ("train", "validation"):
        if full_counts[part] != EXPECTED_EPOCHS[part]:
            raise ValueError(f"{part} changed: {full_counts[part]} vs expected {EXPECTED_EPOCHS[part]}")
    if train_scope == "paper-capped" and included_counts["train"] != EXPECTED_PAPER_CAPPED:
        raise ValueError(f"Paper-capped train size changed: {included_counts['train']}")
    return records, {"train_scope": train_scope,
                     "source_train_epochs": int(full_counts["train"]),
                     "source_validation_epochs": int(full_counts["validation"]),
                     "train_epochs": int(included_counts["train"]),
                     "validation_epochs": int(included_counts["validation"]),
                     "train_stage_counts": stage_counts["train"].tolist(),
                     "validation_stage_counts": stage_counts["validation"].tolist()}


def records_manifest(records: list[Record]) -> list[dict]:
    result = []
    for r in records:
        result.append({"partition": r.partition, "subject_pid": r.subject,
                       "recording": r.recording, "source_rel_path":
                       f"data/processed/boas_epochs/{r.recording}.npz",
                       "source_epochs": r.total_epochs, "used_epochs": r.used_epochs,
                       "source_file_bytes": r.bytes, "source_mtime_ns": r.mtime_ns})
    return result


def root_for_run(root: Path, scope: str) -> Path:
    if scope != "paper-capped":
        raise ValueError("Step 04 is locked to Paper-1's 250/recording CNN training protocol")
    return root / "outputs" / "second_paper" / "boas_cnn_five_seeds_paper_capped_v1"


def read_cache(run_root: Path, split_digest: str, scope: str) -> dict:
    cache = run_root / "cache"
    manifest_file = cache / "cache_manifest.json"
    if (cache / ".incomplete").exists():
        raise RuntimeError(f"Incomplete cache, do not reuse: {cache}. Inspect/archive this directory before rerunning.")
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Cache not built: {manifest_file}")
    meta = json.loads(manifest_file.read_text(encoding="utf-8"))
    if meta.get("split_sha256") != split_digest or meta.get("train_scope") != scope:
        raise RuntimeError("Cache metadata does not match split or training scope; do not reuse")
    if meta.get("architecture") != ARCHITECTURE:
        raise RuntimeError("Cache architecture metadata mismatch")
    for part in ("train", "validation"):
        xfile, yfile = cache / f"{part}_X.npy", cache / f"{part}_y.npy"
        if not xfile.is_file() or not yfile.is_file():
            raise RuntimeError(f"Partial cache: {xfile} / {yfile}")
        x = np.load(xfile, mmap_mode="r")
        y = np.load(yfile, mmap_mode="r")
        count = meta["epoch_counts"][part]
        if x.shape != (count, 6, 3840) or y.shape != (count,):
            raise RuntimeError(f"Incorrect cached shapes: {part} {x.shape} {y.shape}")
        if x.dtype != np.float32 or y.dtype != np.int64:
            raise RuntimeError("Wrong cache dtypes")
        del x, y
    # Ensure input recordings have not changed since the cache was built.
    root = run_root.parents[2]  # <project>/outputs/second_paper/<run>
    for entry in meta["source_records"]:
        p = root / entry["source_rel_path"]
        if not p.is_file() or p.stat().st_size != entry["source_file_bytes"] or \
           p.stat().st_mtime_ns != entry["source_mtime_ns"]:
            raise RuntimeError(f"BOAS source changed after cache creation: {p}")
    return meta


def create_cache(root: Path, df: pd.DataFrame, split_digest: str, scope: str,
                 run_root: Path) -> None:
    """Write cache in its final directory; commit manifest last.

    On Windows os.replace(directory, directory) fails when NumPy memmap
    handles remain open. A directory rename is not required here: the marker
    and manifest gate reuse of an otherwise immutable write-once cache.
    """
    cache = run_root / "cache"
    if cache.exists():
        if (cache / "cache_manifest.json").is_file() and not (cache / ".incomplete").exists():
            meta = read_cache(run_root, split_digest, scope)
            print(f"CACHE ALREADY READY: {cache} ({meta['epoch_counts']})", flush=True)
            return
        raise RuntimeError(
            f"Incomplete cache directory exists: {cache}. Do not delete blindly; "
            "inspect/archive it before rebuilding."
        )
    print("Verifying BOAS TRAIN and VALIDATION (held-out test excluded)...", flush=True)
    records, info = inspect_sources(root, df, scope)
    bytes_needed = (info["train_epochs"] + info["validation_epochs"]) * (6 * 3840 * 4 + 8)
    run_root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(run_root).free
    if free < bytes_needed + CACHE_RESERVE_GIB * 1024**3:
        raise RuntimeError(
            f"Cache needs {bytes_needed/1024**3:.2f} GiB plus "
            f"{CACHE_RESERVE_GIB:.0f} GiB reserve; free={free/1024**3:.2f} GiB")
    cache.mkdir()
    (cache / ".incomplete").write_text("Uncommitted cache build; do not use.\n", encoding="utf-8")
    print(f"Writing disk-backed, paper-capped cache ({bytes_needed/1024**3:.2f} GiB): {cache}", flush=True)
    try:
        # Own all NumPy mmap objects in this scope, then release before commit.
        arrays = {}
        for part in ("train", "validation"):
            n = int(info[f"{part}_epochs"])
            x_arr = np.lib.format.open_memmap(cache / f"{part}_X.npy", mode="w+",
                                              dtype=np.float32, shape=(n, 6, 3840))
            y_arr = np.lib.format.open_memmap(cache / f"{part}_y.npy", mode="w+",
                                              dtype=np.int64, shape=(n,))
            arrays[part] = (x_arr, y_arr)
        del x_arr, y_arr
        ptr = {"train": 0, "validation": 0}
        for i, rec in enumerate(records, 1):
            with np.load(rec.path, allow_pickle=False) as z:
                eeg = z["X"]
                stages = z["y"]
                choose = (capped_indices(rec.recording, len(stages))
                          if rec.partition == "train" else slice(None))
                count = rec.used_epochs
                left, right = ptr[rec.partition], ptr[rec.partition] + count
                if len(stages[choose]) != count:
                    raise RuntimeError(f"Source count changed: {rec.path}")
                arrays[rec.partition][0][left:right] = eeg[choose]
                arrays[rec.partition][1][left:right] = stages[choose].astype(np.int64, copy=False)
                ptr[rec.partition] = right
            if i % 10 == 0 or i == len(records):
                print(f"  cached {i}/{len(records)} recordings", flush=True)
        for part in ("train", "validation"):
            if ptr[part] != int(info[f"{part}_epochs"]):
                raise RuntimeError(f"Cache length mismatch ({part}): {ptr[part]}")
            arrays[part][0].flush()
            arrays[part][1].flush()
        arrays.clear()
        gc.collect()
        meta = {
            "created_utc": now_utc(), "train_scope": scope,
            "split_sha256": split_digest, "architecture": ARCHITECTURE,
            "epoch_counts": {"train": info["train_epochs"],
                             "validation": info["validation_epochs"]},
            "stage_counts": {"train": info["train_stage_counts"],
                             "validation": info["validation_stage_counts"]},
            "source_records": records_manifest(records),
            "heldout_boas_test_opened": False,
            "note": "Write-once paper-capped cache; committed only when manifest exists",
        }
        # Verify shapes and dtypes BEFORE committing manifest.
        for part in ("train", "validation"):
            xx = np.load(cache / f"{part}_X.npy", mmap_mode="r")
            yy = np.load(cache / f"{part}_y.npy", mmap_mode="r")
            assert xx.shape == (info[f"{part}_epochs"], 6, 3840)
            assert yy.shape == (info[f"{part}_epochs"],)
            assert xx.dtype == np.float32 and yy.dtype == np.int64
            del xx, yy
        gc.collect()
        atomic_json(cache / "cache_manifest.json", meta)
        (cache / ".incomplete").unlink()
        print(f"CACHE READY: {cache}", flush=True)
    except BaseException:
        print(f"Cache build interrupted. Scratch cache remains at {cache}; no source "
              "files or checkpoints were modified.", file=sys.stderr)
        raise


class DiskEEG(Dataset):
    def __init__(self, cache: Path, partition: str) -> None:
        self.x = np.load(cache / f"{partition}_X.npy", mmap_mode="r")
        self.y = np.load(cache / f"{partition}_y.npy", mmap_mode="r")
        assert self.x.shape[0] == self.y.shape[0]

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        # Copy one 6x3840 epoch into a writable array; keeps RAM low and avoids
        # PyTorch's warning on read-only np.memmap buffers.
        return torch.from_numpy(np.array(self.x[idx], copy=True)), int(self.y[idx])


def metric_values(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=range(5), average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=range(5), average="weighted", zero_division=0)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred, labels=range(5))),
        "n1_f1": float(f1_score(y_true, y_pred, labels=[1], average="macro", zero_division=0)),
    }


@torch.inference_mode()
def predict(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    actual, predicted = [], []
    for x, labels in loader:
        x = x.to(device, non_blocking=(device.type == "cuda"))
        logits = model(x)
        actual.append(labels.numpy())
        predicted.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(actual), np.concatenate(predicted)


def resolve_device(wanted: str) -> torch.device:
    if wanted == "auto":
        wanted = "cuda" if torch.cuda.is_available() else "cpu"
    if wanted == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but PyTorch CUDA is unavailable")
    return torch.device(wanted)


def atomically_save_checkpoint(state: dict, path: Path) -> None:
    temp = path.with_name(path.name + ".writing")
    torch.save(state, temp)
    os.replace(temp, path)


def summary_all(run_root: Path, scope: str, required: tuple[int, ...] = FIVE_SEEDS) -> dict:
    entries = []
    for seed in required:
        p = run_root / f"seed_{seed}" / "validation_summary.json"
        if not p.is_file():
            continue
        obj = json.loads(p.read_text(encoding="utf-8"))
        if obj.get("seed") != seed or obj.get("architecture") != ARCHITECTURE or \
           obj.get("train_scope") != scope or obj.get("boas_test_used") is not False:
            raise ValueError(f"Unexpected saved-seed provenance: {p}")
        entries.append(obj)
    complete = len(entries) == len(required)
    best = (sorted(entries, key=lambda a: (-a["validation"]["macro_f1"], a["seed"]))[0]
            if complete else None)
    report = {"created_utc": now_utc(), "architecture": ARCHITECTURE,
              "train_scope": scope, "requested_seeds": list(required),
              "finished_seeds": [p["seed"] for p in entries],
              "all_five_complete": complete,
              "best_seed_validation_macro_f1": best["seed"] if best else None,
              "best_checkpoint": best["checkpoint"] if best else None,
              "boas_test_used": False}
    run_root.mkdir(parents=True, exist_ok=True)
    atomic_json(run_root / "five_seed_selection.json", report)
    metrics = ["accuracy", "macro_f1", "weighted_f1", "cohen_kappa", "n1_f1"]
    with (run_root / "five_seed_validation_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "best_epoch", "train_epochs", *metrics]); w.writeheader()
        for e in entries:
            w.writerow({"seed": e["seed"], "best_epoch": e["best_epoch"],
                        "train_epochs": e["train_epochs"], **e["validation"]})
    print(f"Five-seed progress: {len(entries)}/5 complete")
    if best:
        print(f"Selected by BOAS validation macro-F1 only: seed {best['seed']}")
        print(f"Selected checkpoint: {best['checkpoint']}")
    return report


def train_seed(seed: int, root: Path, run_root: Path, cache_meta: dict,
               args: argparse.Namespace, device: torch.device) -> None:
    destination = run_root / f"seed_{seed}"
    checkpoint = destination / "best_validation_model.pt"
    record = destination / "validation_summary.json"
    if checkpoint.is_file() and record.is_file():
        old = json.loads(record.read_text(encoding="utf-8"))
        if old.get("seed") != seed or old.get("architecture") != ARCHITECTURE or \
           old.get("train_scope") != args.train_scope or old.get("boas_test_used") is not False:
            raise RuntimeError(f"Found incompatible existing seed output: {destination}")
        print(f"Seed {seed} already complete: preserving previous checkpoint")
        return
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Incomplete seed directory; inspect before continuing: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    train = DiskEEG(run_root / "cache", "train")
    valid = DiskEEG(run_root / "cache", "validation")
    counts = np.asarray(cache_meta["stage_counts"]["train"], dtype=np.float64)
    if counts.shape != (5,) or np.any(counts <= 0):
        raise RuntimeError(f"Train classes missing: {counts}")
    weights = counts.sum() / (5 * counts)
    weights[1] *= N1_MULTIPLIER
    weights /= weights.mean()
    training_loader = DataLoader(
        train, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed), num_workers=0,
        pin_memory=(device.type == "cuda"), drop_last=False)
    validation_loader = DataLoader(
        valid, batch_size=args.batch_size, shuffle=False, num_workers=0,
        pin_memory=(device.type == "cuda"), drop_last=False)
    model = SupervisedEEGCNN().to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim, mode="max", factor=0.5, patience=2, min_lr=1e-6)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device, dtype=torch.float32))
    state = {"architecture": ARCHITECTURE, "architecture_status":
             "matches_manuscript_described_blocks_not_verified_historical_class",
             "seed": seed, "train_scope": args.train_scope,
             "split_sha256": cache_meta["split_sha256"],
             "training_epochs": int(len(train)), "validation_epochs": int(len(valid)),
             "configuration": {
                 "max_epochs": args.epochs, "batch_size": args.batch_size,
                 "optimizer": "AdamW", "learning_rate": 1e-3,
                 "weight_decay": 1e-4, "gradient_clip": 5.0,
                 "scheduler": "ReduceLROnPlateau", "scheduler_patience": 2,
                 "early_stop_patience": PATIENCE, "min_delta": MIN_DELTA,
                 "class_weighted_ce": True, "n1_weight_multiplier": N1_MULTIPLIER,
                 "validation_selection": "macro_f1", "heldout_test_used": False,
                 "conv_stride": 1, "first_two_pool_kernel": POOL_KERNEL,
                 "dropout": 0.40,
             }, "class_weights": weights.tolist(), "boas_test_used": False}
    history = []
    best_macro, best_ep, patience_wait = -1.0, 0, 0
    print(f"Training seed={seed}, paper-capped BOAS train={len(train)} and full validation={len(valid)}, device={device}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, seen = 0.0, 0
        start_epoch = time.monotonic()
        for xb, yb in training_loader:
            xb = xb.to(device, non_blocking=(device.type == "cuda"))
            yb = yb.to(device, non_blocking=(device.type == "cuda"))
            optim.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()
            loss_sum += float(loss.item()) * len(yb)
            seen += len(yb)
        if seen != len(train):
            raise RuntimeError(f"Partial training epoch: {seen} != {len(train)}")
        truth, preds = predict(model, validation_loader, device)
        metrics = metric_values(truth, preds)
        scheduler.step(metrics["macro_f1"])
        elapsed = time.monotonic() - start_epoch
        history.append({"epoch": epoch, "train_loss": loss_sum / seen,
                        **{f"validation_{k}": v for k, v in metrics.items()},
                        "learning_rate": optim.param_groups[0]["lr"],
                        "epoch_runtime_sec": round(elapsed, 2)})
        pd.DataFrame(history).to_csv(destination / "training_history.csv", index=False)
        print(f"Seed {seed} epoch {epoch:02d}/{args.epochs} "
              f"loss={loss_sum/seen:.4f} acc={metrics['accuracy']:.4f} "
              f"macro-F1={metrics['macro_f1']:.4f} N1-F1={metrics['n1_f1']:.4f} "
              f"sec={elapsed:.1f}", flush=True)
        if metrics["macro_f1"] > best_macro + MIN_DELTA:
            best_macro, best_ep, patience_wait = metrics["macro_f1"], epoch, 0
            atomically_save_checkpoint({**state, "epoch": epoch,
                                       "model_state_dict": model.state_dict(),
                                       "best_validation_metrics": metrics}, checkpoint)
        else:
            patience_wait += 1
        if patience_wait >= PATIENCE:
            print(f"Early stopping seed {seed}: epoch {epoch}, best epoch {best_ep}")
            break
    # Only BOAS validation is read to verify the saved checkpoint's predictions.
    loaded = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(loaded["model_state_dict"], strict=True)
    actual, predicted = predict(model, validation_loader, device)
    metrics = metric_values(actual, predicted)
    summary = {"seed": seed, "architecture": ARCHITECTURE,
               "train_scope": args.train_scope,
               "train_epochs": int(len(train)), "validation_epochs": int(len(valid)),
               "best_epoch": best_ep, "epochs_run": len(history),
               "validation": metrics,
               "checkpoint": str(checkpoint.relative_to(root)).replace("\\", "/"),
               "checkpoint_sha256": sha256(checkpoint),
               "split_sha256": cache_meta["split_sha256"], "boas_test_used": False,
               "finished_utc": now_utc()}
    atomic_json(record, summary)
    print(f"COMPLETE seed {seed}: BOAS validation macro-F1={metrics['macro_f1']:.6f}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project-root", type=Path, default=project_root())
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="Read-only BOAS split and shape checks")
    mode.add_argument("--summary", action="store_true", help="Summarize previously trained seeds")
    p.add_argument("--seeds", nargs="+", type=int, default=list(FIVE_SEEDS),
                   help="Which of the five seeds to train (default: all five sequentially)")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    args.train_scope = "paper-capped"
    args.epochs = MAX_EPOCHS
    args.batch_size = 32
    if len(set(args.seeds)) != len(args.seeds) or not set(args.seeds).issubset(FIVE_SEEDS):
        p.error(f"Seeds must be unique members of {FIVE_SEEDS}")
    root = args.project_root.resolve()
    run_root = root_for_run(root, args.train_scope)
    print(f"PAPER 2 | BOAS CNN Paper-1 protocol | device={args.device}", flush=True)
    print(f"Outputs: {run_root}", flush=True)
    print("BOAS CNN train capped to 250 epochs/recording (23,000 total); validation 17,187.", flush=True)
    print("Only future EXTERNAL evaluation will expand to full datasets.", flush=True)
    print("Architecture is the manuscript-described 3-block GELU reconstruction; original class unavailable.", flush=True)
    print("Held-out BOAS TEST and ALL external labels are never opened.", flush=True)
    df, split_digest = load_split(root)
    if args.preflight:
        _, info = inspect_sources(root, df, args.train_scope)
        print(json.dumps(info, indent=2))
        with torch.no_grad():
            sample = torch.zeros((1, 6, 3840), dtype=torch.float32)
            model = SupervisedEEGCNN().eval()
            assert model(sample).shape == (1, 5)
            assert model.features(sample).shape == (1, 128, 1)
        print("PREFLIGHT PASSED: Paper-1 CNN training protocol; five seeds; NO test data.")
        return 0
    if args.summary:
        summary_all(run_root, args.train_scope)
        return 0
    device = resolve_device(args.device)
    # No separate --prepare-cache run is needed. The cache is built once here.
    create_cache(root, df, split_digest, args.train_scope, run_root)
    cache_meta = read_cache(run_root, split_digest, args.train_scope)
    print(f"Training seeds {tuple(args.seeds)} SEQUENTIALLY on {device}.", flush=True)
    atomic_json(run_root / "environment.json", {
        "created_utc": now_utc(), "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "architecture": ARCHITECTURE, "split_sha256": split_digest,
        "train_scope": args.train_scope, "boas_test_used": False,
        "seeds": list(FIVE_SEEDS)})
    for seed in args.seeds:
        train_seed(seed, root, run_root, cache_meta, args, device)
        summary_all(run_root, args.train_scope)
    print("STEP 04 COMPLETE. No BOAS held-out test or external EEG opened.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
