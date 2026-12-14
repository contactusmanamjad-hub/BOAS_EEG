#!/usr/bin/env python3
"""BOAS Paper 2 | Step 05: five seed-paired frozen CNN + residual BiGRU runs.

Designed to follow the Paper-1 residual BiGRU protocol while comparing the five
CNN seeds trained in 04_cnn_train_randomseeds.py. CNNs remain FROZEN. For each
CNN seed s in (42,123,2025,7,99), train ONE BiGRU initialized with seed s.

CNN TRAINING in Step 04 was capped at 250 epochs/recording (23,000 selected).
BiGRU TRAINING here uses ALL 85,527 BOAS training epochs as whole-recording
sequences and all 17,187 BOAS validation epochs. Select the final pair by BOAS
validation Cohen's kappa. No BOAS test or external records are read.

Architecture (documented Paper-1 implementation): 128-D CNN features ->
1-layer bidirectional GRU(hidden=64 per direction) -> Linear(128,64) -> GELU
-> Dropout(0.15) -> Linear(64,5); add frozen CNN logits as residual.
The historical original BiGRU class is unavailable, so the exact original
implementation cannot be independently confirmed.

Commands (from D:\\BOAS_EEG with boas_eeg conda activated):
  python scripts\\05_bigru_train_randomseeds.py --preflight
  python scripts\\05_bigru_train_randomseeds.py --device cuda
  python scripts\\05_bigru_train_randomseeds.py --summary

A separate feature cache and hybrid checkpoint is written for each CNN seed.
Existing completed checkpoints are preserved; incomplete experiment folders
must be investigated manually, never silently replaced.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import platform
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

SEEDS = (42, 123, 2025, 7, 99)
COUNT = {"train": (92, 85527), "validation": (19, 17187)}
CNN_RUN = "outputs/second_paper/boas_cnn_five_seeds_paper_capped_v1"
BIGRU_RUN = "outputs/second_paper/boas_bigru_five_seeds_paper_protocol_v1"
SPLIT = "data/splits/subject_split_pid_grouped.csv"
ARCH = "second_paper_residual_bigru_1layer_bidirectional_64_gelu_drop015_v1"
CLASSES = list(range(5))


def root_from_script() -> Path:
    p = Path(__file__).resolve().parent
    return p.parent if p.name.lower() == "scripts" else p


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".writing")
    temp.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(temp, path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_cnn_definition(root: Path):
    """Import the ACTUAL Step-04 CNN class, eliminating architecture drift."""
    file = root / "scripts" / "04_cnn_train_randomseeds.py"
    if not file.is_file():
        raise FileNotFoundError(f"Step-04 CNN architecture source missing: {file}")
    spec = importlib.util.spec_from_file_location("boas_paper2_cnn_step04", file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {file}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    if not hasattr(mod, "SupervisedEEGCNN") or not hasattr(mod, "ARCHITECTURE"):
        raise ValueError("Unexpected Step-04 code: missing CNN class or architecture signature")
    if tuple(mod.FIVE_SEEDS) != SEEDS:
        raise ValueError(f"Step-04 seed list differs from expected {SEEDS}")
    return mod


def read_split(root: Path) -> tuple[pd.DataFrame, str]:
    path = root / SPLIT
    if not path.is_file():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, dtype=str)
    if not {"participant_id", "pid", "split"}.issubset(df.columns):
        raise ValueError("BOAS split must contain participant_id, pid, split")
    if df.participant_id.isna().any() or df.participant_id.duplicated().any():
        raise ValueError("Empty/duplicate BOAS recording IDs")
    if df.pid.isna().any() or df.groupby("pid").split.nunique().gt(1).any():
        raise ValueError("BOAS split has missing PIDs or participant leakage")
    for part, (nrec, _) in COUNT.items():
        if int((df.split == part).sum()) != nrec:
            raise ValueError(f"{part}: expected {nrec} recordings")
    if df.loc[df.split == "train", "pid"].nunique() != 70 or df.loc[df.split == "validation", "pid"].nunique() != 15:
        raise ValueError("BOAS development participant counts have changed")
    return df, sha256(path)


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, labels=CLASSES, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, p, labels=CLASSES, average="weighted", zero_division=0)),
        "cohen_kappa": float(cohen_kappa_score(y, p, labels=CLASSES)),
        "n1_f1": float(f1_score(y, p, labels=[1], average="macro", zero_division=0)),
    }


class ResidualBiGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(input_size=128, hidden_size=64, num_layers=1,
                          batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(128, 64), nn.GELU(),
                                  nn.Dropout(0.15), nn.Linear(64, 5))

    def forward(self, features: torch.Tensor, cnn_logits: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3 or features.shape[0] != 1 or features.shape[2] != 128:
            raise ValueError(f"Expected [1,T,128], got {tuple(features.shape)}")
        hidden, _ = self.gru(features)
        residual = self.head(hidden.squeeze(0))
        if cnn_logits.shape != residual.shape:
            raise ValueError(f"CNN logits shape {tuple(cnn_logits.shape)} != residual {tuple(residual.shape)}")
        return cnn_logits + residual


@dataclass(frozen=True)
class Config:
    max_epochs: int = 35
    patience: int = 8
    min_improvement: float = 0.001
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    n1_multiplier: float = 1.5
    sequence_policy: str = "whole_recording"
    model_selection: str = "cohen_kappa"
    feature_batch_size: int = 32


def source_cnn(root: Path, mod, seed: int, split_hash: str, device: torch.device):
    folder = root / CNN_RUN / f"seed_{seed}"
    cp = folder / "best_validation_model.pt"
    summary = folder / "validation_summary.json"
    if not cp.is_file() or not summary.is_file():
        raise FileNotFoundError(f"Step 04 incomplete for CNN seed {seed}: {folder}")
    s = read_json(summary)
    if (s.get("seed") != seed or s.get("architecture") != mod.ARCHITECTURE or
        s.get("train_scope") != "paper-capped" or s.get("boas_test_used") is not False or
        s.get("train_epochs") != 23000 or s.get("validation_epochs") != 17187 or
        s.get("split_sha256") != split_hash):
        raise ValueError(f"CNN seed {seed} provenance mismatch: {summary}")
    digest = sha256(cp)
    if s.get("checkpoint_sha256") != digest:
        raise ValueError(f"CNN checkpoint altered since Step 04: {cp}")
    payload = torch.load(cp, map_location="cpu", weights_only=True)
    if (payload.get("seed") != seed or payload.get("architecture") != mod.ARCHITECTURE or
        payload.get("split_sha256") != split_hash or payload.get("boas_test_used") is not False):
        raise ValueError(f"Checkpoint contents don't match Step 04: {cp}")
    model = mod.SupervisedEEGCNN().to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, cp, digest, s


def npz_source(root: Path, recording: str) -> Path:
    return root / "data" / "processed" / "boas_epochs" / f"{recording}.npz"


def load_raw_recording(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as z:
        required = {"X", "y", "original_indices"}
        if not required.issubset(z.files):
            raise ValueError(f"Missing {required - set(z.files)} from {path}")
        x = np.asarray(z["X"], dtype=np.float32)
        y = np.asarray(z["y"], dtype=np.int64)
        ix = np.asarray(z["original_indices"], dtype=np.int64)
    n = len(y)
    if x.shape != (n, 6, 3840) or ix.shape != (n,) or not n:
        raise ValueError(f"Invalid BOAS NPZ shapes in {path}")
    if not np.isin(y, CLASSES).all() or not np.isfinite(x).all():
        raise ValueError(f"Nonfinite EEG or invalid labels in {path}")
    if n > 1 and not np.all(np.diff(ix) > 0):
        raise ValueError(f"Nonmonotonic epoch indices in {path}")
    return x, y, ix


def check_cache_record(cache_path: Path, source: Path, cnn_hash: str) -> tuple[int, int]:
    st = source.stat()
    with np.load(cache_path, allow_pickle=False) as z:
        fields = {"features", "logits", "y", "original_indices", "source_bytes", "source_mtime_ns", "cnn_sha256"}
        if not fields.issubset(z.files):
            raise ValueError(f"Incomplete feature cache: {cache_path}")
        f = np.asarray(z["features"])
        l = np.asarray(z["logits"])
        y = np.asarray(z["y"])
        ix = np.asarray(z["original_indices"])
        orig_bytes = int(z["source_bytes"])
        orig_mtime = int(z["source_mtime_ns"])
        orig_hash = str(z["cnn_sha256"].item())
    n = len(y)
    if (f.shape != (n, 128) or l.shape != (n, 5) or ix.shape != (n,) or
        n <= 0 or not np.isfinite(f).all() or not np.isfinite(l).all() or
        (n > 1 and not np.all(np.diff(ix) > 0))):
        raise ValueError(f"Bad cached features: {cache_path}")
    if orig_bytes != st.st_size or orig_mtime != st.st_mtime_ns or orig_hash != cnn_hash:
        raise ValueError(f"Stale cache source/CNN fingerprint: {cache_path}")
    return n, int(np.count_nonzero(np.diff(ix) != 1))


def cache_features(root: Path, df: pd.DataFrame, cnn: nn.Module, device: torch.device,
                   seed: int, cnn_hash: str, split_hash: str, cfg: Config, out_root: Path):
    croot = out_root / "feature_cache" / f"seed_{seed}"
    prov = croot / "provenance.json"
    statement = {
        "seed": seed, "cnn_sha256": cnn_hash, "split_sha256": split_hash,
        "architecture": ARCH, "train_validation_only": True,
        "all_epochs_not_paper_capped": True, "feature_dim": 128,
        "feature_batch_size": cfg.feature_batch_size,
    }
    if prov.exists():
        if read_json(prov) != statement:
            raise ValueError(f"Feature-cache provenance mismatch for seed {seed}: {prov}")
    else:
        if croot.exists() and any(croot.rglob("*.npz")):
            raise ValueError(f"Unprovenanced feature cache: {croot}")
        json_atomic(prov, statement)
    for part, (expected_recs, expected_epochs) in COUNT.items():
        dest = croot / part
        dest.mkdir(parents=True, exist_ok=True)
        recording_ids = df.loc[df.split == part, "participant_id"].tolist()
        counts, n_gaps = 0, 0
        for i, rec in enumerate(recording_ids, 1):
            source = npz_source(root, rec)
            target = dest / f"{rec}.npz"
            if not target.is_file():
                x, y, ix = load_raw_recording(source)
                ff, ll = [], []
                cnn.eval()
                with torch.inference_mode():
                    for start in range(0, len(x), cfg.feature_batch_size):
                        xb = torch.from_numpy(np.ascontiguousarray(x[start:start + cfg.feature_batch_size])).to(device)
                        features = cnn.features(xb)
                        logits = cnn.classifier(features)
                        ff.append(features.squeeze(-1).cpu().numpy().astype(np.float32))
                        ll.append(logits.squeeze(-1).cpu().numpy().astype(np.float32))
                f = np.concatenate(ff, axis=0)
                l = np.concatenate(ll, axis=0)
                del ff, ll, x
                stat = source.stat()
                tmp = target.with_name(target.name + ".partial")
                if tmp.exists():
                    raise RuntimeError(f"Leftover incomplete cache file; inspect before retrying: {tmp}")
                try:
                    with tmp.open("xb") as fh:
                        np.savez_compressed(fh, features=f, logits=l, y=y, original_indices=ix,
                                            cnn_sha256=np.array(cnn_hash),
                                            source_bytes=np.array(stat.st_size),
                                            source_mtime_ns=np.array(stat.st_mtime_ns))
                    os.replace(tmp, target)
                finally:
                    if tmp.exists():
                        tmp.unlink()
                del f, l, y, ix
            n, gaps = check_cache_record(target, source, cnn_hash)
            counts += n
            n_gaps += gaps
            if i == 1 or i % 10 == 0 or i == len(recording_ids):
                print(f"  seed={seed} {part} features {i}/{len(recording_ids)} recordings; epochs={counts}", flush=True)
        if len(recording_ids) != expected_recs or counts != expected_epochs:
            raise ValueError(f"seed={seed} {part} cache totals mismatch: {len(recording_ids)}/{counts}")
        json_atomic(dest / "feature_manifest.json", {
            "seed": seed, "partition": part, "cnn_sha256": cnn_hash,
            "recordings": expected_recs, "epochs": counts, "index_gaps": n_gaps,
            "split_sha256": split_hash, "boas_test_used": False,
        })
        print(f"CACHE READY seed={seed} {part}: {counts} epochs; {n_gaps} index gaps", flush=True)
    return croot


def load_sequences(root: Path, df: pd.DataFrame, part: str, croot: Path, policy: str):
    seq = []
    class_counts = np.zeros(5, dtype=np.int64)
    epochs = 0
    for rec in df.loc[df.split == part, "participant_id"]:
        path = croot / part / f"{rec}.npz"
        with np.load(path, allow_pickle=False) as z:
            f = np.asarray(z["features"], dtype=np.float32).copy()
            l = np.asarray(z["logits"], dtype=np.float32).copy()
            y = np.asarray(z["y"], dtype=np.int64).copy()
            ix = np.asarray(z["original_indices"], dtype=np.int64).copy()
        if policy == "whole_recording":
            ranges = [(0, len(y))]
        else:
            cuts = np.where(np.diff(ix) != 1)[0] + 1
            ranges = list(zip(np.r_[0, cuts].tolist(), np.r_[cuts, len(y)].tolist()))
        for j, (start, stop) in enumerate(ranges):
            if stop <= start:
                raise ValueError(f"Empty sequence in {path}")
            seq.append((f"{rec}#{j}", torch.from_numpy(f[start:stop].copy()),
                        torch.from_numpy(l[start:stop].copy()),
                        torch.from_numpy(y[start:stop].copy())))
        class_counts += np.bincount(y, minlength=5)
        epochs += len(y)
    if epochs != COUNT[part][1]:
        raise RuntimeError(f"Wrong feature epoch count {part}={epochs}")
    print(f"{part}: {len(seq)} sequences, {epochs} epochs, stage counts {class_counts.tolist()}", flush=True)
    return seq, class_counts


def cnn_baseline(sequences):
    y = np.concatenate([item[3].numpy() for item in sequences])
    p = np.concatenate([item[2].argmax(-1).numpy() for item in sequences])
    return metrics(y, p)


@torch.inference_mode()
def evaluate(model: nn.Module, sequences: list, device: torch.device):
    model.eval()
    yt, yp = [], []
    for _, f, base, y in sequences:
        logits = model(f.unsqueeze(0).to(device), base.to(device))
        yt.append(y.numpy())
        yp.append(logits.argmax(-1).cpu().numpy())
    return metrics(np.concatenate(yt), np.concatenate(yp))


def train_seed(root: Path, df: pd.DataFrame, mod, seed: int, device: torch.device,
               split_hash: str, cfg: Config, out_root: Path):
    out = out_root / f"seed_{seed}"
    summary_file = out / "validation_summary.json"
    ckpt_file = out / "best_validation_bigru.pt"
    if summary_file.is_file() and ckpt_file.is_file():
        saved = read_json(summary_file)
        if saved.get("cnn_seed") != seed or saved.get("bigru_seed") != seed or saved.get("architecture") != ARCH:
            raise RuntimeError(f"Existing BiGRU summary incompatible: {summary_file}")
        current_cnn = root / CNN_RUN / f"seed_{seed}" / "best_validation_model.pt"
        if saved.get("cnn_sha256") != sha256(current_cnn) or saved.get("split_sha256") != split_hash:
            raise RuntimeError(f"Existing BiGRU/CNN parent checkpoint changed: {out}")
        print(f"SKIP completed BiGRU seed {seed} (preserved)", flush=True)
        return
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"Incomplete BiGRU run directory (will not overwrite): {out}")
    cnn, cp, cnn_hash, cnn_summary = source_cnn(root, mod, seed, split_hash, device)
    print(f"CNN seed {seed}: frozen checkpoint {cp}; extracting ALL BOAS train+val features", flush=True)
    croot = cache_features(root, df, cnn, device, seed, cnn_hash, split_hash, cfg, out_root)
    del cnn
    if device.type == "cuda":
        torch.cuda.empty_cache()
    tr, train_counts = load_sequences(root, df, "train", croot, cfg.sequence_policy)
    va, _ = load_sequences(root, df, "validation", croot, cfg.sequence_policy)
    baseline = cnn_baseline(va)
    saved_baseline = cnn_summary["validation"]
    if abs(baseline["macro_f1"] - float(saved_baseline["macro_f1"])) > 1e-4 or abs(baseline["accuracy"] - float(saved_baseline["accuracy"])) > 1e-4:
        raise ValueError(f"CNN seed {seed}: cached validation predictions differ from Step 04. Abort.")
    out.mkdir(parents=True, exist_ok=False)
    set_seed(seed)
    net = ResidualBiGRU().to(device)
    weights = train_counts.sum() / (5 * train_counts.astype(np.float64))
    if not np.all(np.isfinite(weights)) or np.any(train_counts <= 0):
        raise ValueError("Missing class in BOAS training data")
    weights[1] *= cfg.n1_multiplier
    weights /= weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device, dtype=torch.float32))
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5,
                                                           patience=2, min_lr=1e-6)
    generator = np.random.default_rng(seed)
    best, best_ep, wait = -float("inf"), 0, 0
    history = []
    print(f"TRAIN BiGRU seed={seed} | CNN frozen | train={COUNT['train'][1]} val={COUNT['validation'][1]} | device={device}", flush=True)
    for epoch in range(1, cfg.max_epochs + 1):
        t = time.monotonic()
        net.train()
        order = generator.permutation(len(tr))
        loss_sum, seen = 0.0, 0
        for idx in order:
            _, feat, base, truth = tr[int(idx)]
            x = feat.unsqueeze(0).to(device)
            b = base.to(device)
            y = truth.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = net(x, b)
            loss = criterion(logits, y)
            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError(f"Non-finite BiGRU loss seed {seed} epoch {epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
            optimizer.step()
            loss_sum += loss.item() * len(y)
            seen += len(y)
        if seen != COUNT["train"][1]:
            raise RuntimeError(f"BiGRU epoch processed {seen} not {COUNT['train'][1]}")
        val = evaluate(net, va, device)
        scheduler.step(val["cohen_kappa"])
        good = val["cohen_kappa"] > best + cfg.min_improvement
        history.append({"epoch": epoch, "train_loss": loss_sum / seen,
                        **{f"val_{k}": v for k, v in val.items()},
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        "best": good, "elapsed_seconds": round(time.monotonic() - t, 1)})
        pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
        if good:
            best, best_ep, wait = val["cohen_kappa"], epoch, 0
            payload = {
                "architecture": ARCH, "epoch": epoch, "seed": seed,
                "cnn_seed": seed, "bigru_seed": seed,
                "model_state_dict": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                "source_cnn_checkpoint": str(cp.relative_to(root)).replace("\\", "/"),
                "source_cnn_sha256": cnn_hash, "split_sha256": split_hash,
                "validation_metrics": val, "configuration": asdict(cfg),
                "loss_weights": weights.tolist(), "boas_test_used": False,
                "architecture_status": "paper_described_residual_bigru_not_original_class",
            }
            tmp = ckpt_file.with_name(ckpt_file.name + ".writing")
            torch.save(payload, tmp)
            os.replace(tmp, ckpt_file)
        else:
            wait += 1
        print(f"seed={seed} epoch={epoch:02d}/{cfg.max_epochs} loss={loss_sum/seen:.4f} "
              f"val_acc={val['accuracy']:.4f} macroF1={val['macro_f1']:.4f} "
              f"kappa={val['cohen_kappa']:.4f} N1F1={val['n1_f1']:.4f} "
              f"elapsed={time.monotonic()-t:.1f}s", flush=True)
        if wait >= cfg.patience:
            print(f"Early stopping seed {seed} at epoch {epoch}; best epoch {best_ep}", flush=True)
            break
    best_state = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    net.load_state_dict(best_state["model_state_dict"], strict=True)
    final = evaluate(net, va, device)
    if abs(final["cohen_kappa"] - best_state["validation_metrics"]["cohen_kappa"]) > 1e-8:
        raise RuntimeError(f"Reload verification failed for BiGRU seed {seed}")
    json_atomic(summary_file, {
        "cnn_seed": seed, "bigru_seed": seed, "architecture": ARCH,
        "architecture_status": "paper_described_residual_bigru_not_original_class",
        "cnn_sha256": cnn_hash, "bigru_sha256": sha256(ckpt_file),
        "split_sha256": split_hash, "best_epoch": best_ep,
        "epochs_completed": len(history), "cnn_validation": baseline,
        "validation": final, "train_epochs": COUNT["train"][1],
        "validation_epochs": COUNT["validation"][1],
        "sequence_policy": cfg.sequence_policy, "boas_test_used": False,
        "configuration": asdict(cfg), "finished_utc": datetime.now(timezone.utc).isoformat(),
    })
    print(f"COMPLETE BiGRU seed {seed}: validation kappa={final['cohen_kappa']:.6f}", flush=True)


def summary_all(root: Path, out_root: Path, split_hash: str):
    rows = []
    for seed in SEEDS:
        file = out_root / f"seed_{seed}" / "validation_summary.json"
        ckpt = out_root / f"seed_{seed}" / "best_validation_bigru.pt"
        if not file.is_file() or not ckpt.is_file():
            continue
        val = read_json(file)
        if (val.get("cnn_seed") != seed or val.get("bigru_seed") != seed or
            val.get("split_sha256") != split_hash or val.get("architecture") != ARCH or
            val.get("boas_test_used") is not False or val.get("bigru_sha256") != sha256(ckpt)):
            raise RuntimeError(f"Invalid saved BiGRU provenance for seed {seed}")
        rows.append({"seed": seed, "best_epoch": val["best_epoch"],
                     **{f"cnn_{k}": val["cnn_validation"][k] for k in ("accuracy", "macro_f1", "cohen_kappa", "n1_f1")},
                     **{f"hybrid_{k}": val["validation"][k] for k in ("accuracy", "macro_f1", "cohen_kappa", "n1_f1")},
                     "delta_kappa": val["validation"]["cohen_kappa"] - val["cnn_validation"]["cohen_kappa"],
                     "delta_macro_f1": val["validation"]["macro_f1"] - val["cnn_validation"]["macro_f1"]})
    out_root.mkdir(parents=True, exist_ok=True)
    cols = ["seed", "best_epoch", "cnn_accuracy", "cnn_macro_f1", "cnn_cohen_kappa", "cnn_n1_f1",
            "hybrid_accuracy", "hybrid_macro_f1", "hybrid_cohen_kappa", "hybrid_n1_f1", "delta_kappa", "delta_macro_f1"]
    with (out_root / "five_seed_bigru_validation_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    best = sorted(rows, key=lambda r: (-r["hybrid_cohen_kappa"], r["seed"]))[0] if len(rows) == len(SEEDS) else None
    json_atomic(out_root / "five_seed_bigru_selection.json", {
        "seeds_requested": list(SEEDS), "completed_seeds": [r["seed"] for r in rows],
        "all_complete": len(rows) == len(SEEDS),
        "best_seed_by_validation_kappa": best["seed"] if best else None,
        "best_pair_selected_using_external_data": False,
        "selected_cnn_checkpoint": str(Path(CNN_RUN) / f"seed_{best['seed']}" / "best_validation_model.pt") if best else None,
        "selected_bigru_checkpoint": str(Path(BIGRU_RUN) / f"seed_{best['seed']}" / "best_validation_bigru.pt") if best else None,
        "split_sha256": split_hash, "boas_test_used": False,
    })
    print(f"Five seed-paired BiGRUs: {len(rows)}/5 completed", flush=True)
    if rows:
        print(pd.DataFrame(rows).to_string(index=False), flush=True)
    if best:
        print(f"SELECTED pair: CNN seed {best['seed']} + BiGRU seed {best['seed']} "
              f"based on validation kappa={best['hybrid_cohen_kappa']:.6f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project-root", type=Path, default=root_from_script())
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--device", choices=("cuda", "cpu", "auto"), default="cuda")
    p.add_argument("--feature-batch-size", type=int, default=32)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if len(a.seeds) != len(set(a.seeds)) or not set(a.seeds).issubset(SEEDS):
        p.error(f"--seeds must contain unique values from {SEEDS}")
    if a.feature_batch_size < 1:
        p.error("--feature-batch-size must be positive")
    root = a.project_root.resolve()
    mod = load_cnn_definition(root)
    df, split_hash = read_split(root)
    out_root = root / BIGRU_RUN
    if a.summary:
        summary_all(root, out_root, split_hash)
        return 0
    device_choice = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if device_choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable")
    device = torch.device(device_choice)
    cfg = Config(feature_batch_size=a.feature_batch_size)
    print("STEP 05 — five seed-paired residual BiGRUs", flush=True)
    print(f"CUDA device={device} | CNN seed s -> frozen CNN seed s, BiGRU initialized with s", flush=True)
    print("Training: full 85,527 BOAS train epochs, 17,187 validation, whole-recording BiGRU sequences", flush=True)
    print("NO BOAS held-out TEST and NO EXTERNAL cohorts are read", flush=True)
    for seed in a.seeds:
        cnn, cp, cphash, summ = source_cnn(root, mod, seed, split_hash, torch.device("cpu") if a.preflight else device)
        del cnn
        print(f"CNN seed={seed} verified: macro-F1={summ['validation']['macro_f1']:.6f}, SHA256={cphash[:12]}...", flush=True)
    with torch.no_grad():
        tiny = ResidualBiGRU().to(device)
        output = tiny(torch.zeros(1, 3, 128, device=device), torch.zeros(3, 5, device=device))
        if tuple(output.shape) != (3, 5):
            raise RuntimeError("Residual BiGRU model shape mismatch")
        del tiny
    if a.preflight:
        print("PREFLIGHT PASSED: all selected CNN checkpoints match Step 04; no features cached or models trained")
        return 0
    json_atomic(out_root / "environment.json", {
        "script": "05_bigru_train_randomseeds.py", "torch": torch.__version__,
        "python": platform.python_version(), "cuda_available": torch.cuda.is_available(),
        "source_cnn_architecture": mod.ARCHITECTURE, "bigru_architecture": ARCH,
        "seed_pairs": list(SEEDS), "split_sha256": split_hash, "boas_test_used": False,
        "configuration": asdict(cfg),
    })
    for seed in a.seeds:
        train_seed(root, df, mod, seed, device, split_hash, cfg, out_root)
        summary_all(root, out_root, split_hash)
    print("STEP 05 COMPLETE. All requested seed pairs processed; no TEST/external dataset access.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, KeyError) as err:
        print(f"ERROR: {type(err).__name__}: {err}", file=sys.stderr)
        raise SystemExit(2) from err
