
"""BOAS EEG: shared frozen CNN features for E04-E06."""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]

CNN_SCRIPT = ROOT / "scripts/04c_cnn_loss_ablation.py"

CNN_RUN = ROOT / (
    "outputs/second_paper/"
    "boas_cnn_full_data_loss_L1_v1"
)

FULL_RUN = ROOT / (
    "outputs/second_paper/boas_cnn_full_data_v1"
)

OUT = ROOT / (
    "outputs/second_paper/"
    "boas_temporal_features_L1_v1"
)

NPZ_ROOT = ROOT / "data/processed/boas_epochs"

EXPECTED = {
    "train": (92, 85527),
    "validation": (19, 17187)
}

SEEDS = (42, 123, 2025, 7, 99)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024**2), b""
        ):
            h.update(block)
    return h.hexdigest()


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        if json.loads(path.read_text()) != obj:
            raise RuntimeError(
                f"Existing provenance differs: {path}"
            )
        return

    tmp = path.with_suffix(".json.partial")

    with tmp.open("x") as f:
        json.dump(obj, f, indent=2)

    os.replace(tmp, path)


def load_module():
    spec = importlib.util.spec_from_file_location(
        "boas_l1_cnn", CNN_SCRIPT
    )

    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    return mod


def read_population():
    mod = load_module()
    df, split_hash = mod.load_split(ROOT)

    df = df[df.split.isin(EXPECTED)].copy()

    assert split_hash == (
        "65d78a5ba88161b4ec4073cf03242a38"
        "ca0e4fc4f8a5e867b298deb703889a6a"
    )

    assert not df.participant_id.duplicated().any()

    train_pids = set(
        df.loc[df.split == "train", "pid"]
    )

    val_pids = set(
        df.loc[df.split == "validation", "pid"]
    )

    assert not train_pids.intersection(val_pids)

    mod.read_cache(
        FULL_RUN, split_hash, "full-data"
    )

    return mod, df, split_hash


def audit_geometry():
    print("=== TEMPORAL GEOMETRY AUDIT ===",
          flush=True)

    _, df, split_hash = read_population()

    candidates = sorted(
        p for p in ROOT.joinpath("data").rglob(
            "*events.tsv*"
        )
        if p.is_file() and (
            p.name.endswith(".tsv")
            or p.name.endswith(".tsv.gz")
        )
    )

    records = []

    for k, row in enumerate(
        df.itertuples(index=False), 1
    ):
        rec = str(row.participant_id)
        npz = NPZ_ROOT / f"{rec}.npz"

        with np.load(npz, allow_pickle=False) as z:
            y = z["y"].astype(np.int64)
            ix = z["original_indices"].astype(
                np.int64
            )

        assert len(y) == len(ix) > 0
        assert ix.min() >= 0
        assert np.all(np.diff(ix) > 0)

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

        for event_path in matches:
            events = pd.read_csv(
                event_path, sep="\t"
            )

            if not {
                "stage_hum", "onset"
            }.issubset(events.columns):
                continue

            if ix.max() >= len(events):
                continue

            labels = pd.to_numeric(
                events["stage_hum"],
                errors="coerce"
            ).to_numpy()[ix]

            onset = pd.to_numeric(
                events["onset"],
                errors="coerce"
            ).to_numpy()[ix]

            if not np.array_equal(labels, y):
                continue

            if not np.isfinite(onset).all():
                continue

            if not np.all(np.diff(onset) > 0):
                continue

            valid.append((event_path, onset))

        if len(valid) != 1:
            raise RuntimeError(
                f"{rec}: expected one matching event table; "
                f"found {len(valid)}. Candidates: {matches}"
            )

        event_path, onset = valid[0]

        index_break = np.diff(ix) != 1

        time_break = (
            np.abs(np.diff(onset) - 30.0) > 0.25
        )

        boundaries = index_break | time_break

        segments = np.r_[
            0, np.cumsum(boundaries)
        ].astype(np.int32)

        stat = npz.stat()

        records.append({
            "partition": row.split,
            "recording": rec,
            "pid": str(row.pid),
            "events_path": str(
                event_path.relative_to(ROOT)
            ),
            "events_sha256": sha256(event_path),
            "source_bytes": stat.st_size,
            "source_mtime_ns": stat.st_mtime_ns,
            "epochs": int(len(y)),
            "index_gaps": int(index_break.sum()),
            "time_gaps": int(time_break.sum()),
            "sequence_breaks": int(boundaries.sum()),
            "sequences": int(segments.max() + 1),
            "onsets": onset.tolist(),
            "original_indices": ix.tolist(),
            "labels": y.tolist()
        })

        if k % 10 == 0 or k == len(df):
            print(
                f"Geometry verified: {k}/{len(df)}",
                flush=True
            )

    for part, expected in EXPECTED.items():
        subset = [
            r for r in records
            if r["partition"] == part
        ]

        n = sum(r["epochs"] for r in subset)

        assert (len(subset), n) == expected

        print(
            part,
            "| recordings:", len(subset),
            "| epochs:", n,
            "| index gaps:",
            sum(r["index_gaps"] for r in subset),
            "| time gaps:",
            sum(r["time_gaps"] for r in subset),
            "| sequences:",
            sum(r["sequences"] for r in subset),
            flush=True
        )

    save_json(
        OUT / "temporal_geometry.json",
        {
            "split_sha256": split_hash,
            "continuity_tolerance_seconds": 0.25,
            "records": records,
            "boas_test_used": False
        }
    )

    print("TEMPORAL GEOMETRY VERIFIED.", flush=True)


def extract(seed):
    mod, df, split_hash = read_population()

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1

    device = torch.device("cuda:0")

    free, total = torch.cuda.mem_get_info(0)

    if free < 8 * 1024**3:
        raise RuntimeError(
            "Insufficient free GPU memory"
        )

    mod.set_seed(seed)

    print(
        f"Seed {seed} | GPU: "
        f"{torch.cuda.get_device_name(0)}",
        flush=True
    )

    folder = CNN_RUN / f"seed_{seed}"

    checkpoint = folder / "best_validation_model.pt"

    summary = json.loads(
        (folder / "validation_summary.json")
        .read_text()
    )

    cnn_hash = sha256(checkpoint)

    assert cnn_hash == summary["checkpoint_sha256"]
    assert summary["seed"] == seed
    assert summary["loss_mode"] == "L1"
    assert summary["weight_exponent"] == 0.5
    assert summary["n1_multiplier"] == 1.0
    assert summary["train_epochs"] == 85527
    assert summary["validation_epochs"] == 17187
    assert summary["split_sha256"] == split_hash
    assert summary["boas_test_used"] is False

    payload = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True
    )

    assert payload["seed"] == seed
    assert payload["architecture"] == mod.ARCHITECTURE
    assert payload["split_sha256"] == split_hash
    assert payload["boas_test_used"] is False

    cnn = mod.SupervisedEEGCNN().to(device)

    cnn.load_state_dict(
        payload["model_state_dict"], strict=True
    )

    cnn.eval()

    for p in cnn.parameters():
        p.requires_grad_(False)

    geometry_path = OUT / "temporal_geometry.json"

    geometry = json.loads(
        geometry_path.read_text()
    )

    assert geometry["split_sha256"] == split_hash

    croot = OUT / "feature_cache" / f"seed_{seed}"

    save_json(
        croot / "provenance.json",
        {
            "seed": seed,
            "cnn_sha256": cnn_hash,
            "cnn_script_sha256": sha256(CNN_SCRIPT),
            "extractor_sha256": sha256(Path(__file__)),
            "geometry_sha256": sha256(geometry_path),
            "split_sha256": split_hash,
            "architecture": mod.ARCHITECTURE,
            "loss_mode": "L1",
            "feature_dim": 128,
            "feature_batch_size": 32,
            "boas_test_used": False
        }
    )

    truth, predictions = [], []

    for part, (nrec, nepoch) in EXPECTED.items():

        records = [
            r for r in geometry["records"]
            if r["partition"] == part
        ]

        dest = croot / part
        dest.mkdir(parents=True, exist_ok=True)

        count = 0
        nsegments = 0

        for k, r in enumerate(records, 1):

            rec = r["recording"]

            source = NPZ_ROOT / f"{rec}.npz"
            target = dest / f"{rec}.npz"

            stat = source.stat()

            assert stat.st_size == r["source_bytes"]
            assert stat.st_mtime_ns == r["source_mtime_ns"]

            onset = np.asarray(
                r["onsets"], dtype=np.float64
            )

            expected_ix = np.asarray(
                r["original_indices"], dtype=np.int64
            )

            expected_y = np.asarray(
                r["labels"], dtype=np.int64
            )

            cuts = (
                (np.diff(expected_ix) != 1)
                | (np.abs(np.diff(onset)-30.0) > 0.25)
            )

            segment_id = np.r_[
                0, np.cumsum(cuts)
            ].astype(np.int32)

            if not target.exists():

                with np.load(
                    source, allow_pickle=False
                ) as z:
                    x = z["X"]
                    y = z["y"].astype(np.int64)
                    ix = z["original_indices"].astype(
                        np.int64
                    )

                assert np.array_equal(y, expected_y)
                assert np.array_equal(ix, expected_ix)
                assert x.shape == (len(y), 6, 3840)
                assert x.dtype == np.float32
                assert np.isfinite(x).all()

                features, logits = [], []

                with torch.inference_mode():

                    for start in range(0, len(x), 32):

                        xb = torch.from_numpy(
                            np.ascontiguousarray(
                                x[start:start+32]
                            )
                        ).to(device)

                        f = cnn.features(xb)
                        l = cnn.classifier(f)

                        features.append(
                            f.squeeze(-1).cpu().numpy()
                        )

                        logits.append(
                            l.squeeze(-1).cpu().numpy()
                        )

                f = np.concatenate(features)
                l = np.concatenate(logits)

                tmp = target.with_suffix(
                    ".npz.partial"
                )

                with tmp.open("xb") as fh:
                    np.savez_compressed(
                        fh,
                        features=f,
                        logits=l,
                        y=y,
                        original_indices=ix,
                        onset_seconds=onset,
                        segment_id=segment_id,
                        cnn_sha256=np.array(cnn_hash)
                    )

                os.replace(tmp, target)

                del x, features, logits, f, l

            with np.load(
                target, allow_pickle=False
            ) as z:

                f = z["features"]
                l = z["logits"]
                y = z["y"]

                assert f.shape == (len(y), 128)
                assert l.shape == (len(y), 5)
                assert np.isfinite(f).all()
                assert np.isfinite(l).all()

                assert np.array_equal(y, expected_y)

                assert np.array_equal(
                    z["original_indices"], expected_ix
                )

                assert np.array_equal(
                    z["onset_seconds"], onset
                )

                assert np.array_equal(
                    z["segment_id"], segment_id
                )

                assert str(
                    z["cnn_sha256"].item()
                ) == cnn_hash

                if part == "validation":
                    truth.append(y.copy())
                    predictions.append(l.argmax(axis=1))

            count += len(y)
            nsegments += int(segment_id.max() + 1)

            if k % 10 == 0 or k == len(records):
                print(
                    f"Seed {seed} | {part} | "
                    f"{k}/{nrec} recordings | "
                    f"{count} epochs",
                    flush=True
                )

        assert len(records) == nrec
        assert count == nepoch

        save_json(
            dest / "feature_manifest.json",
            {
                "recordings": nrec,
                "epochs": count,
                "sequences": nsegments,
                "cnn_sha256": cnn_hash,
                "boas_test_used": False
            }
        )

    measured = mod.metric_values(
        np.concatenate(truth),
        np.concatenate(predictions)
    )

    for metric, value in measured.items():

        expected = summary["validation"][metric]

        if abs(value - expected) > 1e-4:
            raise RuntimeError(
                f"Validation mismatch: {metric}: "
                f"{value} vs {expected}"
            )

    save_json(
        croot / "FEATURES_COMPLETED.json",
        {
            "seed": seed,
            "cnn_sha256": cnn_hash,
            "validation": measured,
            "training_epochs": 85527,
            "validation_epochs": 17187,
            "validation_metrics_verified": True,
            "boas_test_used": False
        }
    )

    print(
        f"COMPLETE seed {seed} | "
        f"validation macro-F1="
        f"{measured['macro_f1']:.6f}",
        flush=True
    )


def main():
    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--audit", action="store_true"
    )

    mode.add_argument(
        "--seed", type=int, choices=SEEDS
    )

    args = parser.parse_args()

    if args.audit:
        audit_geometry()
    else:
        extract(args.seed)


if __name__ == "__main__":
    main()
