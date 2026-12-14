#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BOAS EEG | Step 12 | Frozen external Raw / Diagonal / Full CORAL evaluation.

Grounded in EEG_Sleep_Staging.pdf, sections 2.1, 2.3--2.7:
  * BOAS VALIDATION (19 recordings / 17,187 epochs), never BOAS test,
    supplies the source 6x6 covariance.
  * LOSO donor covariance pools ALL unlabeled signal-QC epochs of OTHER
    participants in the same external cohort, including unscored epochs.
    It reads signal_qc_scatter/count metadata created by Step 10; no target
    sleep-stage label is touched during --fit.
  * Raw / positive diagonal / full CORAL use the SAME scored rows and labels.
    A = Cs^(1/2) @ Ct,-subject^(-1/2), eigenvalue floor 1e-4;
    transformed epochs are again standardized per epoch and channel.
  * The frozen selected Step 04 seed-2025 CNN and its paired Step 05 seed-2025
    residual BiGRU are loaded by IMPORTING THEIR ACTUAL TRAINING CLASSES.
  * For BiGRU, consecutive epochs are grouped within a recording, and a
    gap whose onset increment differs from 30 s by >0.25 s resets context.
    Sessions and subjects are NEVER concatenated into GRU sequences.
  * Scored predictions only; no target-label fine-tuning or model selection.

Paper 1 evaluated only a 32-person pilot and used a different checkpoint;
this script evaluates the FULL eligible six-cohort Paper 2 set, excluding
EESM19. Its results MUST NOT be labelled Paper 1 replication.

IMPORTANT SCIENTIFIC LIMITS:
  Stage reference/montage decisions remain provisional per Step 11, including
  RichSleep numeric codebook/onset and ANPHY artifact masks (NOT applied).
  Step 10 stores signal-QC covariance over unscored epochs but not all those
  waveforms. Therefore scored-epoch post-CORAL covariance diagnostics below
  are NOT identical to Paper 1's all-signal-QC post-CORAL diagnostics.
  CNN feature-SMD diagnostics likewise use available SCORED epochs only on
  the external side (not all signal-QC waveforms as in Paper 1).
  Results are explicitly EXPLORATORY until source-level certification.

PowerShell, from D:\\BOAS_EEG:
  python scripts\\12_external_evaluation.py --self-test
  python scripts\\12_external_evaluation.py --preflight
  python scripts\\12_external_evaluation.py --fit
  python scripts\\12_external_evaluation.py --evaluate --allow-provisional --device cuda

The --fit and --evaluate phases are deliberately separate. --fit NEVER reads
external y. The run name is reserved permanently; use --run-name v2 for
another experiment. No NPZ, checkpoint, or previous Step 11 file is changed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

COHORTS = ("EESM17", "Surrey", "EESM23", "ISRUC_III", "ANPHY", "RichSleep")
EXPECTED_RECORDS = {"EESM17": 9, "Surrey": 19, "EESM23": 17,
                    "ISRUC_III": 10, "ANPHY": 29, "RichSleep": 24}
EXPECTED_SCORING = {"EESM17": 7410, "Surrey": 26642, "EESM23": 13598,
                    "ISRUC_III": 8889, "ANPHY": 24193, "RichSleep": 29352}
STAGES = ("Wake", "N1", "N2", "N3", "REM")
ROOT_NPZ = Path("data/processed/external_paper2_reprocessed")
QC_CSV = Path("outputs/second_paper/external_preprocessing/preprocessing_qc/npz_qc_manifest.csv")
QC_JSON = Path("outputs/second_paper/external_preprocessing/preprocessing_qc/qc_summary.json")
REVIEW_JSON = Path("outputs/second_paper/external_preprocessing/scientific_review/combined_step11/summary.json")
RUN_PARENT = Path("outputs/second_paper/external_evaluation")
SEED = 2025
EIG_FLOOR = 1e-4
CONTINUITY_TOL = 0.25
N_SAMPLES = 3840
CLASSES = np.arange(5)


def fail_unless(cond, message):
    if not cond:
        raise RuntimeError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def root_default():
    p = Path(__file__).resolve().parent
    return p.parent if p.name.lower() == "scripts" else p


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def stamp(path):
    p = Path(path)
    stat = p.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def jread(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def jcreate(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def csvread(path):
    with Path(path).open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def csvwrite(path, records, fields):
    with Path(path).open("x", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)


def import_py(path, name):
    fail_unless(path.is_file(), "Missing model training source: " + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    fail_unless(spec is not None and spec.loader is not None, "Cannot import " + str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def scalar(z, key, fallback=""):
    if key not in z.files:
        return fallback
    v = np.asarray(z[key])
    return str(v.item()) if v.size == 1 else fallback


def subject_from_npz(ds, z, name):
    if ds == "EESM23":
        sub, ses = scalar(z, "bids_subject"), scalar(z, "bids_session")
        fail_unless(re.fullmatch(r"sub-\d{3}", sub) is not None and
                    re.fullmatch(r"ses-\d{3}", ses) is not None,
                    f"Invalid EESM23 participant/session: {name}")
        fail_unless(scalar(z,"scoring_time_origin") == "BIDS_RECORDING_START" and
                    abs(float(scalar(z,"applied_onset_shift_seconds","nan"))) < 1e-8 and
                    len(scalar(z,"annotation_sha256")) == 64,
                    f"EESM23 missing BIDS recording-relative origin evidence: {name}")
        return sub
    if ds == "ANPHY":
        m = re.search(r"EPCTL0*(\d+)", name, flags=re.I)
        fail_unless(m is not None, "Cannot infer ANPHY identity: " + name)
        return f"EPCTL{int(m.group(1)):02d}"
    if ds == "RichSleep":
        m = re.search(r"xn\d{3}", name, flags=re.I)
        fail_unless(m is not None, "Cannot infer RichSleep identity: " + name)
        return m.group(0).lower()
    if ds == "ISRUC_III":
        m = re.search(r"(?:sub-III\d+|sub-\d+)", name, flags=re.I)
    else:
        m = re.search(r"sub-\d{3}", name, flags=re.I)
    fail_unless(m is not None, f"Cannot infer {ds} identity: {name}")
    return m.group(0).lower()


def model_preflight(root):
    """Reuse Step 06's audited Step 04/05 pairing, rather than defining new NN classes."""
    mod6 = import_py(root / "scripts/06_boas_test_evaluate.py", "boas_step06_p2_external")
    details = mod6.preflight(root)
    return mod6, details


def scan_population(root, selected):
    qc_path = root / QC_CSV
    summary_path = root / QC_JSON
    fail_unless(qc_path.is_file() and summary_path.is_file(), "Run Step 10 --qc-only first")
    summary = jread(summary_path)
    fail_unless(summary.get("full_scan") is True and summary.get("qc_fail") == 0 and
                summary.get("unresolved_step10_records") == 0,
                "Full source QC is not clean. Run 10_external_preprocess.py --qc-only")
    rows = csvread(qc_path)
    selected_set = set(selected)
    chosen = [r for r in rows if r.get("dataset") in selected_set]
    fail_unless(chosen and all(r.get("status") == "QC_PASS_PROVISIONAL" for r in chosen),
                "All selected NPZ must be QC_PASS_PROVISIONAL")
    base = root / ROOT_NPZ
    records = []
    seen_files = set()
    for ds in selected:
        dsrows = [r for r in chosen if r["dataset"] == ds]
        fail_unless(len(dsrows) == EXPECTED_RECORDS[ds],
                    f"{ds}: expected {EXPECTED_RECORDS[ds]} NPZ, found {len(dsrows)}")
        disk_files = {p.resolve() for p in (base / ds).glob("*.npz")}
        fail_unless(len(disk_files) == len(dsrows),
                    f"{ds}: QC manifest does not match active NPZ folder")
        epochs_total = 0
        for r in dsrows:
            path = Path(r["file"])
            if not path.is_absolute():
                path = root / path
            path = path.resolve()
            fail_unless(path.is_file() and path in disk_files and path not in seen_files,
                        f"Missing, stale or duplicate NPZ: {path}")
            seen_files.add(path)
            with np.load(path, allow_pickle=False) as z:
                need = {"dataset","sfreq","channel_names","original_indices","onset_seconds",
                        "signal_qc_scatter","signal_qc_epoch_count","signal_qc_sample_count",
                        "signal_qc_policy","X","y"}
                fail_unless(need.issubset(z.files), f"Missing provenance in {path}")
                fail_unless(scalar(z,"dataset") == ds, f"Dataset identity mismatch: {path}")
                fail_unless(abs(float(scalar(z,"sfreq","nan")) - 128.) < 1e-6,
                            f"Sampling mismatch: {path}")
                names = [re.search(r"(?:F3|F4|C3|C4|O1|O2)", str(v), re.I)
                         for v in np.asarray(z["channel_names"]).tolist()]
                fail_unless(all(v is not None for v in names) and
                            [v.group().upper() for v in names] == ["F3","F4","C3","C4","O1","O2"],
                            f"Invalid six-channel order: {path}")
                person = subject_from_npz(ds, z, path.name)
                # Do NOT open EEG X or target stage y during scan/fit.
                n_scored = int(r["epochs"])
                n_qc = int(np.asarray(z["signal_qc_epoch_count"]).item())
                n_samples = int(np.asarray(z["signal_qc_sample_count"]).item())
                stat = np.asarray(z["signal_qc_scatter"],dtype=np.float64)
                fail_unless(stat.shape == (6,6) and np.isfinite(stat).all() and
                            np.allclose(stat, stat.T, rtol=1e-7, atol=1e-5) and
                            n_qc > 0 and n_samples == n_qc * N_SAMPLES,
                            f"Invalid label-free signal-QC covariance: {path}")
                fail_unless(scalar(z,"signal_qc_policy") ==
                            "INDEPENDENT_LABEL_FREE_30S_GRID_START_0",
                            f"Unexpected signal-QC fitting grid: {path}")
            fail_unless(n_scored > 0 and n_qc >= 1, f"Empty scored/QC recording: {path}")
            epochs_total += n_scored
            records.append({"dataset":ds,"subject":person,"file":str(path),
                            "name":path.name,"scored_epochs":n_scored,
                            "signal_qc_epochs":n_qc,"stamp":stamp(path)})
        fail_unless(epochs_total == EXPECTED_SCORING[ds],
                    f"{ds}: expected {EXPECTED_SCORING[ds]} scored epochs but found {epochs_total}")
        fail_unless(len({r["subject"] for r in records if r["dataset"]==ds}) > 1,
                    f"{ds}: LOSO needs >=2 distinct participants")
    fail_unless(sum(r["scored_epochs"] for r in records) ==
                sum(EXPECTED_SCORING[d] for d in selected), "Scored count mismatch")
    return sorted(records, key=lambda r:(COHORTS.index(r["dataset"]),r["subject"],r["name"]))


def source_validation_files(root, details):
    split = details["split_df"]
    selected = split.loc[split["split"] == "validation", "participant_id"].tolist()
    fail_unless(len(selected) == 19, "BOAS validation must contain 19 recordings")
    return [root / "data/processed/boas_epochs" / f"{rec}.npz" for rec in selected]


def source_covariance(paths):
    """Equal sample weight across every standardised BOAS validation epoch."""
    acc = np.zeros((6,6), dtype=np.float64)
    epochs = 0
    for p in paths:
        with np.load(p,allow_pickle=False) as z:
            x = z["X"]  # BOAS validation signal ONLY; never load validation y.
        fail_unless(x.ndim==3 and x.shape[1:]==(6,N_SAMPLES) and np.isfinite(x).all(),
                    f"Invalid BOAS validation signal: {p}")
        for off in range(0,len(x),32):
            chunk = np.asarray(x[off:off+32],dtype=np.float64)
            acc += np.einsum("nct,ndt->cd",chunk,chunk,optimize=True)
        epochs += len(x)
    fail_unless(epochs==17187, f"BOAS source expected 17187 epochs; got {epochs}")
    return symmetric(acc/(epochs*N_SAMPLES)), epochs


def symmetric(c):
    x = np.asarray(c,dtype=np.float64)
    return (x+x.T)*0.5


def root_matrix(c,inverse=False):
    vals, vecs = np.linalg.eigh(symmetric(c))
    fail_unless(np.isfinite(vals).all(), "Nonfinite covariance eigenvalues")
    vals = np.maximum(vals,EIG_FLOOR)
    scale = np.power(vals,-0.5 if inverse else 0.5)
    return (vecs*scale)@vecs.T


def make_transforms(cs,ct):
    full = root_matrix(cs)@root_matrix(ct,inverse=True)
    diag = np.sqrt(np.maximum(np.diag(cs),EIG_FLOOR)/
                   np.maximum(np.diag(ct),EIG_FLOOR))
    fail_unless(np.isfinite(full).all() and np.isfinite(diag).all() and
                np.all(diag>0), "Invalid CORAL transform")
    return np.diag(diag), full


def fit(root,run_dir,selected,records, details):
    path = run_dir/"label_free_frozen_matrices.json"
    fail_unless(not path.exists(), f"Matrices already frozen: {path}")
    validation = source_validation_files(root,details)
    print("Fitting source covariance from BOAS validation X only...",flush=True)
    cs, epochs = source_covariance(validation)
    # ONLY these three NPZ fields are accessed from external records in fitting.
    group = defaultdict(lambda: {"scatter":np.zeros((6,6),np.float64),"n":0,"epochs":0})
    full_group = defaultdict(lambda: {"scatter":np.zeros((6,6),np.float64),"n":0,"epochs":0})
    for k, rec in enumerate(records,1):
        with np.load(rec["file"],allow_pickle=False) as z:
            s = np.asarray(z["signal_qc_scatter"],dtype=np.float64)
            n = int(np.asarray(z["signal_qc_sample_count"]).item())
            ep = int(np.asarray(z["signal_qc_epoch_count"]).item())
        for bucket in (group[(rec["dataset"],rec["subject"])], full_group[rec["dataset"]]):
            bucket["scatter"] += s
            bucket["n"] += n
            bucket["epochs"] += ep
        print(f"  [{k}/{len(records)}] {rec['dataset']} {rec['subject']}: {ep} signal-QC epochs",flush=True)
    transforms = {}
    raw_signal_reference = {}
    for ds in selected:
        all_bucket = full_group[ds]
        raw_signal_reference[ds] = symmetric(all_bucket["scatter"]/all_bucket["n"]).tolist()
        transforms[ds] = {}
        participants = sorted(k[1] for k in group if k[0]==ds)
        for sub in participants:
            own = group[(ds,sub)]
            donor_n = all_bucket["n"]-own["n"]
            donor_epochs = all_bucket["epochs"]-own["epochs"]
            fail_unless(donor_n>0 and donor_epochs>0,
                        f"Cannot fit LOSO: {ds} {sub} has no donors")
            ct = symmetric((all_bucket["scatter"]-own["scatter"])/donor_n)
            diag,coral = make_transforms(cs,ct)
            transforms[ds][sub] = {
                "donor_participants":len(participants)-1,
                "donor_signal_qc_epochs":donor_epochs,
                "excluded_subject_signal_qc_epochs":own["epochs"],
                "target_loso_covariance":ct.tolist(),
                "diagonal_matrix":diag.tolist(),
                "full_coral_matrix":coral.tolist(),
            }
        print(f"  FROZEN {ds}: {len(participants)} subject-excluded matrices",flush=True)
    source_meta = {
        "cnn_sha256":details["cnn_sha256"],
        "bigru_sha256":details["bigru_sha256"],
        "split_sha256":details["split_sha256"],
        "step04_sha256":digest(root/"scripts/04_cnn_train_randomseeds.py"),
        "step05_sha256":digest(root/"scripts/05_bigru_train_randomseeds.py"),
    }
    run_dir.mkdir(parents=True,exist_ok=True)
    record = {
        "created_utc":utc(),"step":12,"status":"FROZEN_X_ONLY_NO_EXTERNAL_LABELS",
        "source":"BOAS validation standardized six-channel X (NOT test)",
        "source_epoch_count":epochs,"source_recordings":19,
        "source_covariance":cs.tolist(),
        "scored_epoch_count_target_total":sum(r["scored_epochs"] for r in records),
        "raw_signal_qc_covariance":raw_signal_reference,
        "loso_matrices":transforms,"model_hashes":source_meta,
        "selected_datasets":list(selected),"input_recordings":records,
        "source_recording_stamps":[{"file":str(p),"stamp":stamp(p)} for p in validation],
        "formula":"Cs^1/2 @ Ct,-subject^-1/2; diagonal sqrt(diag(Cs)/diag(Ct,-subject))",
        "covariance_estimator":"population second moment sum(x*x.T)/all_samples",
        "target_donor_source":"stored Step10 signal-QC scatter including unscored epochs",
        "target_donor_excludes":"ALL sessions of the evaluated participant",
        "eigenvalue_floor":EIG_FLOOR,"post_transform":"per-epoch/channel z-score",
        "external_stage_arrays_opened_during_fit":False,
        "annotation_and_reference_certified":False,"evaluation_status":"EXPLORATORY_ONLY",
        "limitations":["Step11 reports zero scientific certifications",
                       "ANPHY artifact masks were reviewed but NOT applied",
                       "RichSleep numeric stage codebook/annotation clock source decisions still provisional",
                       "Unscored waveforms not retained; post-CORAL covariance diagnostics apply to scored rows only"]
    }
    jcreate(path,record)
    print("\nFROZEN label-free LOSO matrices:",path,flush=True)
    print("No external stage labels read. To proceed use --evaluate --allow-provisional.")


def verify_fit(root,run_dir,selected,records,details):
    f = run_dir/"label_free_frozen_matrices.json"
    fail_unless(f.is_file(), "Run --fit first")
    obj = jread(f)
    fail_unless(obj.get("status")=="FROZEN_X_ONLY_NO_EXTERNAL_LABELS" and
                obj.get("selected_datasets")==list(selected),"Frozen-fit selection/status changed")
    for key,sourcekey in (("cnn_sha256","cnn_sha256"),("bigru_sha256","bigru_sha256"),
                          ("split_sha256","split_sha256")):
        fail_unless(obj["model_hashes"][key] == details[sourcekey],"Checkpoint/split modified since fit")
    for k,n in (("step04_sha256","04_cnn_train_randomseeds.py"),
                ("step05_sha256","05_bigru_train_randomseeds.py")):
        fail_unless(obj["model_hashes"][k] == digest(root/"scripts"/n),"Model class changed since fit")
    prior={(r["dataset"],r["subject"],r["name"]):r for r in obj["input_recordings"]}
    now={(r["dataset"],r["subject"],r["name"]):r for r in records}
    fail_unless(prior.keys()==now.keys(),"Population changed after label-free fit")
    for k,r in now.items():
        fail_unless(r==prior[k] and stamp(r["file"])==r["stamp"],
                    f"NPZ has changed after label-free fitting: {r['file']}")
    for r in obj["source_recording_stamps"]:
        fail_unless(stamp(r["file"])==r["stamp"],"Source validation NPZ changed")
    return obj


def normalise(x):
    x = np.asarray(x,dtype=np.float64)
    mu = x.mean(axis=2,keepdims=True)
    sd = x.std(axis=2,keepdims=True)
    fail_unless(np.isfinite(x).all() and np.all(sd > 1e-6), "Nonfinite/flat transformed EEG")
    return np.asarray((x-mu)/sd,dtype=np.float32)


def transform(x,matrix):
    mm = np.asarray(matrix,dtype=np.float64)
    fail_unless(mm.shape==(6,6),"Wrong 6-channel transform shape")
    return normalise(np.einsum("ij,njt->nit",mm,np.asarray(x,dtype=np.float64),optimize=True))


def continuity_blocks(onsets):
    """Paper 1 threshold: onset delta deviates from 30 sec by >0.25 sec."""
    t = np.asarray(onsets,dtype=np.float64)
    fail_unless(t.ndim==1 and len(t)>0 and np.isfinite(t).all(),"Bad recording onset geometry")
    if len(t)==1:
        return [(0,1)]
    fail_unless(np.all(np.diff(t)>=29.75),"Duplicate/overlapping epochs are not allowed")
    cuts = (np.where(np.abs(np.diff(t)-30.)>CONTINUITY_TOL)[0]+1).tolist()
    edges = [0]+cuts+[len(t)]
    return list(zip(edges[:-1],edges[1:]))


def read_scored(path):
    with np.load(path,allow_pickle=False) as z:
        x = np.asarray(z["X"],dtype=np.float32)
        y = np.asarray(z["y"],dtype=np.int64)
        ix = np.asarray(z["original_indices"],dtype=np.int64)
        onset = np.asarray(z["onset_seconds"],dtype=np.float64)
    n = len(y)
    fail_unless(n>0 and x.shape==(n,6,N_SAMPLES) and ix.shape==(n,) and onset.shape==(n,),
                f"Scored NPZ shape mismatch: {path}")
    fail_unless(np.isfinite(x).all() and np.isin(y,CLASSES).all() and
                np.isfinite(onset).all() and len(set(ix.tolist()))==n,
                f"Nonfinite EEG or invalid stage metadata: {path}")
    fail_unless(np.all(np.diff(onset)>=29.75), f"Out-of-order or overlapping scored epochs: {path}")
    return x,y,ix,onset


def load_models(root,details,device):
    import torch
    cnn_cls = details["cnn_module"].SupervisedEEGCNN
    hybrid_cls = details["bigru_module"].ResidualBiGRU
    cnn_state = torch.load(details["files"]["cnn_checkpoint"],map_location="cpu",weights_only=True)
    hybrid_state = torch.load(details["files"]["bigru_checkpoint"],map_location="cpu",weights_only=True)
    cnn = cnn_cls().to(device).eval()
    gru = hybrid_cls().to(device).eval()
    cnn.load_state_dict(cnn_state["model_state_dict"],strict=True)
    gru.load_state_dict(hybrid_state["model_state_dict"],strict=True)
    cnn.requires_grad_(False)
    gru.requires_grad_(False)
    return cnn,gru


def infer(cnn,gru,x,onset,device,batch_size):
    import torch
    feature_list=[];logit_list=[]
    with torch.inference_mode():
        for a in range(0,len(x),batch_size):
            b = torch.from_numpy(np.ascontiguousarray(x[a:a+batch_size])).to(device)
            f = cnn.features(b)
            l = cnn.classifier(f)
            fail_unless(f.shape[1:] == (128,1) and l.shape[1:] == (5,1),
                        "Step04 CNN features/logits are not 128/5")
            feature_list.append(f.squeeze(-1).cpu())
            logit_list.append(l.squeeze(-1).cpu())
        ff = torch.cat(feature_list,dim=0)
        ll = torch.cat(logit_list,dim=0)
        cnn_pred = ll.argmax(dim=1).numpy().astype(np.int64)
        hpred = np.empty(len(x),dtype=np.int64)
        for a,b in continuity_blocks(onset):
            yy = gru(ff[a:b].unsqueeze(0).to(device),ll[a:b].to(device))
            hpred[a:b] = yy.argmax(-1).cpu().numpy()
    features=ff.numpy()
    return cnn_pred,hpred,features,len(continuity_blocks(onset))


def measure(y,p):
    from sklearn.metrics import accuracy_score,cohen_kappa_score,f1_score
    kappa = float(cohen_kappa_score(y,p,labels=CLASSES))
    return {"accuracy":float(accuracy_score(y,p)),
            "macro_f1":float(f1_score(y,p,labels=CLASSES,average="macro",zero_division=0)),
            "weighted_f1":float(f1_score(y,p,labels=CLASSES,average="weighted",zero_division=0)),
            "cohen_kappa":kappa if math.isfinite(kappa) else None,
            **{f"f1_{s.lower()}":float(f1_score(y,p,labels=[i],average="macro",zero_division=0))
               for i,s in enumerate(STAGES)}}


class Moments:
    def __init__(self,n):
        self.n=0
        self.sum=np.zeros(n,dtype=np.float64)
        self.sum_sq=np.zeros(n,dtype=np.float64)
    def add(self,x):
        v=np.asarray(x,dtype=np.float64)
        fail_unless(v.ndim==2 and v.shape[1]==len(self.sum),"Feature moments mismatch")
        self.n+=len(v);self.sum+=v.sum(axis=0);self.sum_sq+=np.square(v).sum(axis=0)
    def stats(self):
        fail_unless(self.n>0,"Empty feature-moment accumulator")
        mu=self.sum/self.n
        sd=np.sqrt(np.maximum(self.sum_sq/self.n-mu**2,0.))
        return mu,sd


class CovMoments:
    def __init__(self):
        self.n=0; self.cross=np.zeros((6,6),np.float64)
    def add(self,x):
        v=np.asarray(x,dtype=np.float64)
        fail_unless(v.ndim==3 and v.shape[1:]==(6,N_SAMPLES),"Cov moments shape invalid")
        for k in range(0,len(v),16):
            self.cross+=np.einsum("nct,ndt->cd",v[k:k+16],v[k:k+16],optimize=True)
        self.n+=len(v)*N_SAMPLES
    def covariance(self):
        return symmetric(self.cross/self.n)


def source_features(cnn,root,details,device,batch_size):
    import torch
    moments=Moments(128)
    for k,p in enumerate(source_validation_files(root,details),1):
        with np.load(p,allow_pickle=False) as z:
            x = np.asarray(z["X"],dtype=np.float32)
        with torch.inference_mode():
            for a in range(0,len(x),batch_size):
                v=torch.from_numpy(np.ascontiguousarray(x[a:a+batch_size])).to(device)
                f=cnn.features(v).squeeze(-1).cpu().numpy()
                moments.add(f)
        print(f"  BOAS validation feature baseline {k}/19",flush=True)
    return moments


def smd(target,source):
    mt,st=target.stats()
    ms,ss=source.stats()
    return float(np.mean(np.abs(mt-ms)/np.sqrt(np.maximum((st**2+ss**2)*0.5,1e-12))))


def evaluate(root,run_dir,selected,records,details,fitted,device,batch_size):
    import torch
    from sklearn.metrics import confusion_matrix
    fail_unless(not (run_dir/"EVALUATION_STARTED.json").exists() and
                not (run_dir/"EVALUATION_COMPLETED.json").exists(),
                "Evaluation already attempted. Do not overwrite; choose new --run-name.")
    if device=="auto":
        device="cuda" if torch.cuda.is_available() else "cpu"
    if device=="cuda":
        fail_unless(torch.cuda.is_available(),"CUDA selected but not available")
    models_device=torch.device(device)
    cnn,gru=load_models(root,details,models_device)
    run_dir.mkdir(parents=True,exist_ok=True)
    jcreate(run_dir/"EVALUATION_STARTED.json",{"created_utc":utc(),"device":device,
          "provisional_stage_labels":True,"frozen_fit_sha256":digest(run_dir/"label_free_frozen_matrices.json")})
    print("Computing 128-D BOAS validation CNN feature reference (no test)...",flush=True)
    src_feat=source_features(cnn,root,details,models_device,batch_size)
    pooled=defaultdict(lambda:{"y":[],"p":[]})
    subject_pooled=defaultdict(lambda:{"y":[],"p":[]})
    pooled_cm=defaultdict(lambda:np.zeros((5,5),np.int64))
    shifts=defaultdict(lambda:{"raw":Moments(128),"coral":Moments(128)})
    scored_cov=defaultdict(lambda:{"raw":CovMoments(),"coral":CovMoments()})
    record_metrics=[]; subject_metrics=[];pooled_metrics=[];paired_rows=[]
    changed_counter=Counter()
    pred_columns=["dataset","subject","recording","original_index","onset_seconds",
                  "true_stage","condition","model","predicted_stage"]
    pred_path=run_dir/"paired_epoch_predictions.csv"
    with pred_path.open("x",newline="",encoding="utf-8-sig") as out:
        writer=csv.DictWriter(out,pred_columns)
        writer.writeheader()
        for n,rec in enumerate(records,1):
            ds,person=rec["dataset"],rec["subject"]
            print(f"[{n}/{len(records)}] {ds} {person} {rec['name']}",flush=True)
            x,y,ix,onset=read_scored(rec["file"])
            fail_unless(len(y)==rec["scored_epochs"],f"Changed scored epoch count: {rec['name']}")
            matrices=fitted["loso_matrices"][ds][person]
            signal_sets={"raw":x,
                         "diagonal":transform(x,matrices["diagonal_matrix"]),
                         "coral":transform(x,matrices["full_coral_matrix"])}
            allpred={}
            for condition, signal in signal_sets.items():
                pc,ph,feat,nsegments=infer(cnn,gru,signal,onset,models_device,batch_size)
                allpred[condition]={"cnn":pc,"hybrid":ph}
                if condition in ("raw","coral"):
                    shifts[ds][condition].add(feat)
                    scored_cov[ds][condition].add(signal)
                for model,p in allpred[condition].items():
                    pooled[(ds,condition,model)]["y"].append(y)
                    pooled[(ds,condition,model)]["p"].append(p)
                    subject_pooled[(ds,person,condition,model)]["y"].append(y)
                    subject_pooled[(ds,person,condition,model)]["p"].append(p)
                    pooled_cm[(ds,condition,model)] += confusion_matrix(y,p,labels=CLASSES)
                    record_metrics.append({"dataset":ds,"subject":person,
                        "recording":rec["name"],"condition":condition,"model":model,
                        "epochs":len(y),"gru_segments":nsegments,**measure(y,p)})
                    # CSV is written as we progress; partial runs stay marked INCOMPLETE.
                    writer.writerows({"dataset":ds,"subject":person,"recording":rec["name"],
                        "original_index":int(ix[j]),"onset_seconds":float(onset[j]),
                        "true_stage":int(y[j]),"condition":condition,"model":model,
                        "predicted_stage":int(p[j])} for j in range(len(y)))
            for model in ("cnn","hybrid"):
                changed_counter[(ds,model,"raw_vs_diag")] += int(np.count_nonzero(
                    allpred["raw"][model]!=allpred["diagonal"][model]))
                changed_counter[(ds,model,"raw_vs_coral")] += int(np.count_nonzero(
                    allpred["raw"][model]!=allpred["coral"][model]))
                for condition in ("diagonal","coral"):
                    a=allpred["raw"][model];b=allpred[condition][model]
                    paired_rows.append({"dataset":ds,"subject":person,"recording":rec["name"],
                        "model":model,"contrast":"raw_to_"+condition,"epochs":len(y),
                        "prediction_changes":int(np.count_nonzero(a!=b)),
                        "raw_accuracy":measure(y,a)["accuracy"],
                        "comparison_accuracy":measure(y,b)["accuracy"]})
            out.flush()
    for (ds,person,condition,model),data in sorted(subject_pooled.items()):
        y=np.concatenate(data["y"]);p=np.concatenate(data["p"])
        subject_metrics.append({"dataset":ds,"subject":person,"condition":condition,
                                "model":model,"epochs":len(y),**measure(y,p)})
    for (ds,condition,model),data in sorted(pooled.items()):
        y=np.concatenate(data["y"]);p=np.concatenate(data["p"])
        pooled_metrics.append({"dataset":ds,"condition":condition,"model":model,
                               "participants":len({r["subject"] for r in records if r["dataset"]==ds}),
                               "recordings":sum(r["dataset"]==ds for r in records),
                               "epochs":len(y),**measure(y,p)})
    cmrows=[]
    for (ds,condition,model),cm in sorted(pooled_cm.items()):
        for i in range(5):
            for j in range(5):
                cmrows.append({"dataset":ds,"condition":condition,"model":model,
                               "true_stage":STAGES[i],"predicted_stage":STAGES[j],
                               "count":int(cm[i,j])})
    diagnostics=[]
    source_c=np.asarray(fitted["source_covariance"],dtype=np.float64)
    for ds in selected:
        raw_smd=smd(shifts[ds]["raw"],src_feat)
        coral_smd=smd(shifts[ds]["coral"],src_feat)
        c_raw=scored_cov[ds]["raw"].covariance()
        c_coral=scored_cov[ds]["coral"].covariance()
        d_raw=float(np.linalg.norm(c_raw-source_c,ord="fro"))
        d_coral=float(np.linalg.norm(c_coral-source_c,ord="fro"))
        # Only the raw all-signal-QC covariance is available, and is DISTINCT
        # from scored-only before/after CORAL diagnostics.
        c_all_raw=np.asarray(fitted["raw_signal_qc_covariance"][ds],dtype=np.float64)
        diagnostics.append({"dataset":ds,"sample_population":"SCORED_ONLY_FOR_PRE_AND_POST_CORAL",
            "raw_scored_cov_distance":d_raw,"coral_scored_cov_distance":d_coral,
            "scored_cov_reduction_pct":100*(d_raw-d_coral)/max(d_raw,1e-12),
            "raw_all_signal_qc_cov_distance":float(np.linalg.norm(c_all_raw-source_c,ord="fro")),
            "post_coral_all_signal_qc_cov_distance":"NOT_AVAILABLE_UNSCORED_WAVEFORMS_NOT_CACHED",
            "raw_scored_feature_smd":raw_smd,"coral_scored_feature_smd":coral_smd,
            "scored_feature_smd_reduction_pct":100*(raw_smd-coral_smd)/max(raw_smd,1e-12)})
    common=["accuracy","macro_f1","weighted_f1","cohen_kappa",
            "f1_wake","f1_n1","f1_n2","f1_n3","f1_rem"]
    csvwrite(run_dir/"pooled_metrics.csv",pooled_metrics,
             ["dataset","condition","model","participants","recordings","epochs"]+common)
    csvwrite(run_dir/"per_subject_metrics.csv",subject_metrics,
             ["dataset","subject","condition","model","epochs"]+common)
    csvwrite(run_dir/"per_recording_metrics.csv",record_metrics,
             ["dataset","subject","recording","condition","model","epochs","gru_segments"]+common)
    csvwrite(run_dir/"confusion_matrices.csv",cmrows,
             ["dataset","condition","model","true_stage","predicted_stage","count"])
    csvwrite(run_dir/"paired_recording_changes.csv",paired_rows,
             ["dataset","subject","recording","model","contrast","epochs","prediction_changes",
              "raw_accuracy","comparison_accuracy"])
    csvwrite(run_dir/"label_free_diagnostics.csv",diagnostics,list(diagnostics[0].keys()))
    summary={"completed_utc":utc(),"status":"EXPLORATORY_COMPLETE_NOT_SCIENTIFICALLY_CERTIFIED",
             "models":"frozen Step04 CNN seed2025 + paired Step05 BiGRU seed2025",
             "total_recordings":len(records),"total_scored_epochs":sum(r["scored_epochs"] for r in records),
             "conditions":["raw","diagonal","coral"],"eigenvalue_floor":EIG_FLOOR,
             "continuity_onset_tolerance_sec":CONTINUITY_TOL,
             "loso_excludes_evaluated_subject_all_sessions":True,
             "external_labels_during_covariance_fit":False,
             "diagonal_prediction_changes":{f"{d}/{m}":int(v) for (d,m,k),v in changed_counter.items()
                                            if k=="raw_vs_diag"},
             "full_coral_prediction_changes":{f"{d}/{m}":int(v) for (d,m,k),v in changed_counter.items()
                                               if k=="raw_vs_coral"},
             "anphy_mask_applied":False,"scientific_certifications":0,
             "diagnostic_note":"Post-CORAL covariance AND external feature SMD reported on SCORED ONLY; all-signal-QC raw covariance available",
             "output_files":["paired_epoch_predictions.csv","pooled_metrics.csv",
                             "per_subject_metrics.csv","per_recording_metrics.csv",
                             "confusion_matrices.csv","paired_recording_changes.csv",
                             "label_free_diagnostics.csv"]}
    jcreate(run_dir/"EVALUATION_COMPLETED.json",summary)
    print("\n======= STEP 12 EXTERNAL EVALUATION: EXPLORATORY =======",flush=True)
    for r in pooled_metrics:
        if r["model"]=="hybrid":
            print(f"{r['dataset']:<11} {r['condition']:<9} acc={r['accuracy']:.4f} "
                  f"kappa={r['cohen_kappa']} macroF1={r['macro_f1']:.4f} N1={r['f1_n1']:.4f}",flush=True)
    print("Saved:",run_dir)
    print("NOT publication-certified: dataset-specific source codebooks/references/clock remain provisional.")


def self_test():
    cs=np.eye(6)
    ct=np.eye(6)*4
    diag,full=make_transforms(cs,ct)
    fail_unless(np.allclose(diag,np.eye(6)*0.5) and
                np.allclose(full,np.eye(6)*0.5),"CORAL algebra test failed")
    rng=np.random.default_rng(2025)
    x=rng.normal(size=(3,6,N_SAMPLES)).astype(np.float32)
    x=normalise(x)
    y=transform(x,diag)
    fail_unless(np.allclose(x,y,atol=2e-6),"Diagonal zscore cancellation failed")
    a=np.asarray([0.,30.,60.,120.,150.,180.,241.])
    fail_unless(continuity_blocks(a)==[(0,3),(3,6),(6,7)],
                "0.25s time gap segmentation failed")
    full_mix=make_transforms(np.eye(6), np.eye(6)+0.1*np.ones((6,6)))[1]
    v=transform(x,full_mix)
    fail_unless(v.shape==x.shape and np.isfinite(v).all(),"Full CORAL test failed")
    print("SELF-TEST PASSED: matrix formula, diagonal cancellation, timing segments, valid CORAL signals")


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test",action="store_true")
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--fit",action="store_true")
    mode.add_argument("--evaluate",action="store_true")
    ap.add_argument("--project-root",type=Path,default=None)
    ap.add_argument("--datasets",nargs="+",choices=COHORTS,default=list(COHORTS))
    ap.add_argument("--run-name",default="six_cohort_cnn2025_bigru2025_v1")
    ap.add_argument("--allow-provisional",action="store_true",
                    help="Explicitly accept unresolved Step11 science for exploratory evaluation")
    ap.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    ap.add_argument("--batch-size",type=int,default=32)
    args=ap.parse_args()
    if args.self_test:
        self_test();return 0
    fail_unless(args.batch_size>0,"Batch size must be positive")
    fail_unless(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,85}",args.run_name) is not None,
                "--run-name must be a safe single directory name")
    root=(args.project_root or root_default()).resolve()
    chosen=tuple(ds for ds in COHORTS if ds in args.datasets)
    run_dir=root/RUN_PARENT/args.run_name
    mod6,details=model_preflight(root)
    records=scan_population(root,chosen)
    print("\n=== STEP 12 PAPER-ALIGNED EXTERNAL EVALUATION ===")
    print(f"Full cohort: {len(records)} recordings, {len(set((r['dataset'],r['subject']) for r in records))} unique cohort-person identities")
    for ds in chosen:
        print(f"  {ds:<11} {sum(r['dataset']==ds for r in records):2d} recordings, "
              f"{sum(r['scored_epochs'] for r in records if r['dataset']==ds):6d} scored epochs")
    print("BOAS validation source only; CORAL donor excludes evaluated subject (ALL sessions).")
    print("Step 11 science: provisional. ANPHY artifact mask not applied. EESM19 excluded.")
    if args.preflight:
        print("PREFLIGHT OK. Next command: --fit")
        return 0
    if args.fit:
        fit(root,run_dir,chosen,records,details)
        return 0
    fail_unless(args.allow_provisional,
                "Step11 source scientific certifications=0. For EXPLORATORY inference, pass --allow-provisional")
    fitted=verify_fit(root,run_dir,chosen,records,details)
    evaluate(root,run_dir,chosen,records,details,fitted,args.device,args.batch_size)
    return 0


if __name__=="__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}",file=sys.stderr)
        sys.exit(2)
