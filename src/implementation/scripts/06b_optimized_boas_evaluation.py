
"""Frozen five-seed BOAS held-out evaluation."""

import argparse
import hashlib
import json
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/second_paper"

OUT = BASE / "boas_heldout/optimized_five_seed_L1_v1"

SEEDS = [7, 42, 99, 123, 2025]
MODELS = ["cnn", "mlp", "bigru"]
STAGES = ["Wake", "N1", "N2", "N3", "REM"]

CNN_SCRIPT = ROOT / "scripts/04c_cnn_loss_ablation.py"
GRU_SCRIPT = ROOT / "scripts/05c_train_temporal_controls.py"
CAL_SCRIPT = ROOT / "scripts/12b_source_coral_calibration.py"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        assert path.read_text() == content, path
    else:
        with path.open("x") as f:
            f.write(content)


def save_json(path, obj):
    save(path, json.dumps(obj, indent=2))


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def prepare():

    cnn_mod = load_module(CNN_SCRIPT, "heldout_cnn")

    df, split_hash = cnn_mod.load_split(ROOT)

    assert split_hash == (
        "65d78a5ba88161b4ec4073cf03242a38"
        "ca0e4fc4f8a5e867b298deb703889a6a"
    )

    test = df[df.split == "test"].copy()

    assert len(test) == 17
    assert test.pid.nunique() == 15
    assert not test.participant_id.duplicated().any()

    assert not set(test.pid).intersection(
        df.loc[df.split != "test", "pid"]
    )

    candidates = sorted(
        p for p in (ROOT / "data").rglob("*events.tsv*")
        if p.is_file()
        and (
            p.name.endswith(".tsv")
            or p.name.endswith(".tsv.gz")
        )
    )

    records = []

    for r in test.itertuples(index=False):

        rec = str(r.participant_id)

        path = (
            ROOT / "data/processed/boas_epochs"
            / f"{rec}.npz"
        )

        with np.load(path, allow_pickle=False) as z:
            y = z["y"].astype(np.int64)
            ix = z["original_indices"].astype(np.int64)

        assert len(y) == len(ix) > 0
        assert ix.min() >= 0
        assert np.all(np.diff(ix) > 0)
        assert np.isin(y, range(5)).all()

        matches = [
            p for p in candidates
            if p.name.startswith(rec + "_")
            or rec in p.parts
        ]

        psg = [
            p for p in matches
            if "acq-psg" in p.name.lower()
        ]

        if psg:
            matches = psg

        valid = []

        for p in matches:

            events = pd.read_csv(p, sep="\t")

            if not {"stage_hum", "onset"}.issubset(
                events.columns
            ):
                continue

            if ix.max() >= len(events):
                continue

            label = pd.to_numeric(
                events.stage_hum, errors="coerce"
            ).to_numpy()[ix]

            onset = pd.to_numeric(
                events.onset, errors="coerce"
            ).to_numpy()[ix]

            if (
                np.array_equal(label, y)
                and np.isfinite(onset).all()
                and np.all(np.diff(onset) >= 29.75)
            ):
                valid.append((p, onset))

        assert len(valid) == 1, (
            rec, "Ambiguous or missing event source", matches
        )

        event, onset = valid[0]

        cuts = (
            (np.diff(ix) != 1)
            | (np.abs(np.diff(onset)-30) > 0.25)
        )

        records.append({
            "recording": rec,
            "pid": str(r.pid),
            "file": str(path.relative_to(ROOT)),
            "source_bytes": path.stat().st_size,
            "source_mtime_ns": path.stat().st_mtime_ns,
            "event_file": str(event.relative_to(ROOT)),
            "event_sha256": sha(event),
            "epochs": len(y),
            "indices": ix.tolist(),
            "labels": y.tolist(),
            "onsets": onset.tolist(),
            "segments": int(cuts.sum() + 1)
        })

        print(
            rec, "| epochs:", len(y),
            "| segments:", int(cuts.sum()+1)
        )

    assert sum(r["epochs"] for r in records) == 17045

    counts = np.bincount(
        np.concatenate([r["labels"] for r in records]),
        minlength=5
    )

    assert counts.tolist() == [2775, 614, 10269, 735, 2652]

    save_json(
        OUT / "test_geometry.json",
        {
            "split_sha256": split_hash,
            "script_sha256": sha(__file__),
            "records": records,
            "class_counts": counts.tolist(),
            "status": "RETROSPECTIVE_HELDOUT",
            "adaptation": False
        }
    )

    print("\nHeld-out geometry verified.")
    print("17 recordings | 15 participants | 17,045 epochs")


@torch.inference_mode()
def evaluate(seed):

    cal = load_module(CAL_SCRIPT, "heldout_calibration")
    temporal = load_module(GRU_SCRIPT, "heldout_temporal")

    device = cal.gpu()

    cnn, gru, cs, gs, metric_fn = cal.load_models(
        seed, device
    )

    mlp_folder = BASE / (
        f"boas_temporal_controls_L1_v1/mlp/seed_{seed}"
    )

    ms = read(mlp_folder / "validation_summary.json")
    mp = mlp_folder / "best_validation_model.pt"

    assert sha(mp) == ms["checkpoint_sha256"]
    assert ms["cnn_sha256"] == cs["checkpoint_sha256"]
    assert ms["split_sha256"] == cs["split_sha256"]
    assert ms["script_sha256"] == sha(GRU_SCRIPT)
    assert ms["boas_test_used"] is False
    assert ms["seed"] == seed
    assert ms["model"] == "mlp"

    mlp = temporal.ResidualMLP().to(device)

    mlp.load_state_dict(
        torch.load(
            mp, map_location="cpu", weights_only=True
        )["model_state_dict"],
        strict=True
    )

    mlp.eval().requires_grad_(False)

    geometry_path = OUT / "test_geometry.json"
    geometry = read(geometry_path)

    assert geometry["split_sha256"] == cs["split_sha256"]
    assert geometry["script_sha256"] == sha(__file__)

    folder = OUT / f"seed_{seed}"
    done = folder / "EVALUATION_COMPLETED.json"

    fingerprint = {
        "seed": seed,
        "geometry_sha256": sha(geometry_path),
        "cnn_sha256": cs["checkpoint_sha256"],
        "mlp_sha256": ms["checkpoint_sha256"],
        "bigru_sha256": gs["checkpoint_sha256"],
        "cnn_script_sha256": sha(CNN_SCRIPT),
        "temporal_script_sha256": sha(GRU_SCRIPT),
        "calibration_script_sha256": sha(CAL_SCRIPT),
        "evaluator_sha256": sha(__file__)
    }

    if done.exists():
        prior = read(done)

        assert prior["fingerprint"] == fingerprint

        for name, digest in prior["files"].items():
            assert sha(folder / name) == digest

        print(f"Seed {seed}: completed and verified.")
        return

    tables = []

    for r in geometry["records"]:

        path = ROOT / r["file"]

        assert path.stat().st_size == r["source_bytes"]
        assert path.stat().st_mtime_ns == r["source_mtime_ns"]
        assert sha(ROOT / r["event_file"]) == r["event_sha256"]

        with np.load(path, allow_pickle=False) as z:
            x = z["X"]
            y = z["y"].astype(np.int64)
            ix = z["original_indices"]

        assert np.array_equal(y, r["labels"])
        assert np.array_equal(ix, r["indices"])
        assert x.shape == (len(y), 6, 3840)
        assert x.dtype == np.float32
        assert np.isfinite(x).all()

        onset = np.asarray(r["onsets"])

        cuts = (
            (np.diff(ix) != 1)
            | (np.abs(np.diff(onset)-30) > 0.25)
        )

        edges = np.r_[
            0, np.flatnonzero(cuts)+1, len(y)
        ]

        features, logits = [], []

        for start in range(0, len(x), 32):

            xb = torch.from_numpy(
                np.ascontiguousarray(x[start:start+32])
            ).to(device)

            f = cnn.features(xb)

            l = cnn.classifier(f)

            features.append(f.squeeze(-1))
            logits.append(l.squeeze(-1))

        f = torch.cat(features)
        l = torch.cat(logits)

        assert f.shape == (len(y), 128)
        assert l.shape == (len(y), 5)

        pred = {
            "cnn": l.argmax(-1).cpu().numpy(),
            "mlp": mlp(f, l).argmax(-1).cpu().numpy(),
            "bigru": np.empty(len(y), dtype=np.int64)
        }

        for a, b in zip(edges[:-1], edges[1:]):

            output = gru(f[a:b], l[a:b])

            pred["bigru"][a:b] = (
                output.argmax(-1).cpu().numpy()
            )

        tables.append(pd.DataFrame({
            "recording": r["recording"],
            "pid": r["pid"],
            "original_index": ix,
            "onset_seconds": onset,
            "true_stage": y,
            **pred
        }))

        print(
            f"Seed {seed} | {r['recording']} | "
            f"{len(y)} epochs",
            flush=True
        )

    df = pd.concat(tables, ignore_index=True)

    assert len(df) == 17045

    assert not df.duplicated([
        "recording", "original_index"
    ]).any()

    pooled = []
    subjects = []
    stages = []

    y = df.true_stage.to_numpy()

    for model in MODELS:

        pred = df[model].to_numpy()

        pooled.append({
            "seed": seed,
            "model": model,
            **metric_fn(y, pred)
        })

        stage_f1 = f1_score(
            y, pred, labels=range(5),
            average=None, zero_division=0
        )

        stages.append({
            "seed": seed,
            "model": model,
            **dict(zip(STAGES, stage_f1.tolist()))
        })

        for pid, g in df.groupby("pid"):

            subjects.append({
                "seed": seed,
                "model": model,
                "pid": pid,
                "epochs": len(g),
                **metric_fn(
                    g.true_stage.to_numpy(),
                    g[model].to_numpy()
                )
            })

    outputs = {
        "paired_epoch_predictions.csv": df,
        "pooled_metrics.csv": pd.DataFrame(pooled),
        "per_subject_metrics.csv": pd.DataFrame(subjects),
        "stage_f1.csv": pd.DataFrame(stages)
    }

    for name, table in outputs.items():
        save(folder / name, table.to_csv(index=False))

    save_json(
        done,
        {
            "fingerprint": fingerprint,
            "epochs": 17045,
            "participants": 15,
            "boas_test_used": True,
            "adaptation": False,
            "status": "RETROSPECTIVE_HELDOUT",
            "files": {
                name: sha(folder / name)
                for name in outputs
            }
        }
    )

    print(f"COMPLETE held-out evaluation: seed {seed}")


def summarize():

    combined = {}

    for name in [
        "pooled_metrics.csv",
        "per_subject_metrics.csv",
        "stage_f1.csv"
    ]:

        tables = []

        for seed in SEEDS:

            folder = OUT / f"seed_{seed}"
            done = read(folder / "EVALUATION_COMPLETED.json")

            assert done["boas_test_used"] is True
            assert done["adaptation"] is False
            assert done["fingerprint"]["seed"] == seed

            for file, digest in done["files"].items():
                assert sha(folder / file) == digest

            tables.append(pd.read_csv(folder / name))

        combined[name] = pd.concat(
            tables, ignore_index=True
        )

        save(
            OUT / ("all_" + name),
            combined[name].to_csv(index=False)
        )

    pooled = combined["pooled_metrics.csv"]
    subjects = combined["per_subject_metrics.csv"]
    stages = combined["stage_f1.csv"]

    assert len(pooled) == 15
    assert len(subjects) == 225
    assert len(stages) == 15

    metrics = [
        "accuracy", "macro_f1",
        "weighted_f1", "cohen_kappa", "n1_f1"
    ]

    print("\n=== INDIVIDUAL HELD-OUT RESULTS ===")
    print(pooled.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    ))

    print("\n=== FIVE-SEED POOLED MEAN AND SD ===")
    print(
        pooled.groupby("model")[metrics]
        .agg(["mean", "std"])
        .to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n=== PARTICIPANT-LEVEL MEAN PERFORMANCE ===")
    print(
        subjects.groupby("model")[metrics]
        .mean()
        .to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n=== STAGE-WISE MEAN F1 ===")
    print(
        stages.groupby("model")[STAGES]
        .mean()
        .to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )

    wide = subjects.pivot(
        index=["pid", "seed"],
        columns="model",
        values="macro_f1"
    )

    for candidate, baseline in [
        ("mlp", "cnn"),
        ("bigru", "cnn"),
        ("bigru", "mlp")
    ]:

        gain = (
            wide[candidate] - wide[baseline]
        ).groupby(level="pid").mean()

        print(
            f"{candidate} vs {baseline}: "
            f"macro-F1 gain={100*gain.mean():+.4f} | "
            f"participants improved={(gain>0).sum()}/15"
        )

    print("\n=== FINAL STATUS ===")
    print("All five seeds evaluated.")
    print("All 15 model evaluations verified.")
    print("17,045 held-out epochs evaluated per model.")
    print("No retraining or domain adaptation performed.")
    print("Status: RETROSPECTIVE HELD-OUT EVALUATION.")
    print("Results saved:", OUT)


def main():

    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--seed", type=int, choices=SEEDS)
    mode.add_argument("--summary", action="store_true")

    args = parser.parse_args()

    torch.set_num_threads(2)

    if args.prepare:
        prepare()
    elif args.summary:
        summarize()
    else:
        evaluate(args.seed)


if __name__ == "__main__":
    main()
