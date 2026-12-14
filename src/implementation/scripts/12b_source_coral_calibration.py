
"""BOAS EEG E07: source-only synthetic CORAL calibration."""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/second_paper"

OUT = BASE / "boas_source_coral_calibration_v1"

CNN_RUN = BASE / "boas_cnn_full_data_loss_L1_v1"
GRU_RUN = BASE / "boas_temporal_controls_L1_v1/bigru"
FULL_RUN = BASE / "boas_cnn_full_data_v1"

GEOMETRY = (
    BASE / "boas_temporal_features_L1_v1"
    / "temporal_geometry.json"
)

CNN_SCRIPT = ROOT / "scripts/04c_cnn_loss_ablation.py"
GRU_SCRIPT = ROOT / "scripts/05c_train_temporal_controls.py"

NPZ_ROOT = ROOT / "data/processed/boas_epochs"

SEEDS = (7, 42, 99, 123, 2025)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)

EIG_FLOOR = 1e-4

CHANNELS = [
    "F3-A2", "F4-A1", "C3-A2",
    "C4-A1", "O1-A2", "O2-A1"
]

I = np.eye(6, dtype=np.float64)

# Mix left/right channel pairs.
P = I[[1, 0, 3, 2, 5, 4]]

# Mix spatial regions within each hemisphere.
R = I[[2, 3, 4, 5, 0, 1]]

SHIFTS = {
    "clean": I,
    "moderate": I + 0.20 * P,
    "strong": I + 0.40 * P,
    "cross_region": I - 0.30 * R
}


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024**2), b""
        ):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        assert read_json(path) == obj
        return

    with path.open("x") as f:
        json.dump(obj, f, indent=2)


def save_csv(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)

    content = df.to_csv(index=False)

    if path.exists():
        assert path.read_text() == content
        return

    with path.open("x") as f:
        f.write(content)


def import_module(path, name):
    spec = importlib.util.spec_from_file_location(
        name, path
    )

    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)

    return mod


def gpu():
    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1

    free, _ = torch.cuda.mem_get_info(0)

    if free < 3 * 1024**3:
        raise RuntimeError("Insufficient GPU memory")

    print(
        "GPU:", torch.cuda.get_device_name(0),
        flush=True
    )

    return torch.device("cuda:0")


def symmetric(c):
    return (c + c.T) / 2


def matrix_root(c, inverse=False):
    vals, vecs = np.linalg.eigh(symmetric(c))

    assert np.isfinite(vals).all()

    vals = np.maximum(vals, EIG_FLOOR)

    power = -0.5 if inverse else 0.5

    return (vecs * vals**power) @ vecs.T


def coral(cs, ct):
    return matrix_root(cs) @ matrix_root(
        ct, inverse=True
    )


def transform(x, matrix):
    m = torch.as_tensor(
        matrix,
        dtype=torch.float64,
        device=x.device
    )

    z = torch.matmul(m, x.double())

    mean = z.mean(dim=-1, keepdim=True)

    std = z.std(
        dim=-1,
        unbiased=False,
        keepdim=True
    )

    assert torch.isfinite(z).all().item()
    assert (std > 1e-6).all().item()

    return ((z - mean) / std).float()


def scatter(x):
    flat = (
        x.double()
        .permute(1, 0, 2)
        .reshape(6, -1)
    )

    return (
        (flat @ flat.T).cpu().numpy(),
        flat.shape[1]
    )


def validate_source(record):

    path = NPZ_ROOT / (
        record["recording"] + ".npz"
    )

    stat = path.stat()

    assert stat.st_size == record["source_bytes"]
    assert stat.st_mtime_ns == record["source_mtime_ns"]

    event = ROOT / record["events_path"]

    assert sha256(event) == record["events_sha256"]

    return path


@torch.inference_mode()
def prepare():

    device = gpu()

    cnn_mod = import_module(
        CNN_SCRIPT, "coral_prepare_cnn"
    )

    df, split_hash = cnn_mod.load_split(ROOT)

    cache = cnn_mod.read_cache(
        FULL_RUN, split_hash, "full-data"
    )

    assert cache["epoch_counts"]["train"] == 85527

    geometry = read_json(GEOMETRY)

    assert geometry["split_sha256"] == split_hash

    records = [
        r for r in geometry["records"]
        if r["partition"] == "validation"
    ]

    assert len(records) == 19

    assert len({
        r["pid"] for r in records
    }) == 15

    assert sum(
        r["epochs"] for r in records
    ) == 17187

    print(
        "=== SOURCE TRAINING COVARIANCE ===",
        flush=True
    )

    train_path = (
        FULL_RUN / "cache/train_X.npy"
    )

    train_x = np.load(
        train_path,
        mmap_mode="r",
        allow_pickle=False
    )

    assert train_x.shape == (85527, 6, 3840)

    cs_scatter = np.zeros((6, 6))
    sample_count = 0

    for start in range(0, len(train_x), 64):

        chunk = np.array(
            train_x[start:start+64],
            copy=True
        )

        x = torch.from_numpy(chunk).to(device)

        s, n = scatter(x)

        cs_scatter += s
        sample_count += n

        if start % 8192 == 0:
            print(
                f"Source epochs: {start}/{len(train_x)}",
                flush=True
            )

    assert sample_count == 85527 * 3840

    cs = symmetric(cs_scatter / sample_count)

    print("Source covariance:")
    print(cs)

    print(
        "Source eigenvalues:",
        np.linalg.eigvalsh(cs)
    )

    print(
        "=== SIMULATED TARGET COVARIANCES ===",
        flush=True
    )

    donors = {}

    # Signal-only covariance estimation.
    for condition, mixing in SHIFTS.items():

        donors[condition] = []

        for r in records:

            path = validate_source(r)

            with np.load(
                path, allow_pickle=False
            ) as z:
                data = z["X"]

            assert data.shape == (
                r["epochs"], 6, 3840
            )

            acc = np.zeros((6, 6))
            nsamples = 0

            for start in range(0, len(data), 64):

                x = torch.from_numpy(
                    data[start:start+64]
                ).to(device)

                if condition != "clean":
                    x = transform(x, mixing)

                s, n = scatter(x)

                acc += s
                nsamples += n

            donors[condition].append({
                "recording": r["recording"],
                "pid": r["pid"],
                "scatter": acc.tolist(),
                "samples": nsamples
            })

        print(
            f"{condition}: 19 recording scatters ready",
            flush=True
        )

    matrices = {}

    # Leave all sessions of the evaluated PID out.
    for condition, entries in donors.items():

        matrices[condition] = {}

        for pid in sorted({
            e["pid"] for e in entries
        }):

            eligible = [
                e for e in entries
                if e["pid"] != pid
            ]

            donor_pids = sorted({
                e["pid"] for e in eligible
            })

            assert len(donor_pids) == 14
            assert pid not in donor_pids

            ct = symmetric(
                sum(
                    np.asarray(e["scatter"])
                    for e in eligible
                )
                / sum(
                    e["samples"] for e in eligible
                )
            )

            A = coral(cs, ct)

            assert np.isfinite(A).all()

            matrices[condition][pid] = {
                "donor_pids": donor_pids,
                "donor_recordings": len(eligible),
                "target_covariance": ct.tolist(),
                "full_transform": A.tolist(),
                "target_condition_number":
                    float(np.linalg.cond(ct))
            }

    save_json(
        OUT / "calibration_matrices.json",
        {
            "source_partition": "train",
            "source_epochs": 85527,
            "source_samples": sample_count,
            "source_covariance": cs.tolist(),
            "channels": CHANNELS,
            "split_sha256": split_hash,
            "geometry_sha256": sha256(GEOMETRY),
            "script_sha256": sha256(Path(__file__)),
            "eigen_floor": EIG_FLOOR,
            "alphas": list(ALPHAS),
            "shifts": {
                k: v.tolist()
                for k, v in SHIFTS.items()
            },
            "matrices": matrices,
            "selection_rule": {
                "primary_model": "bigru",
                "primary_metric":
                    "mean_participant_macro_f1",
                "maximum_clean_loss": 0.005,
                "minimum_mean_gain": 0.002,
                "near_best_tolerance": 0.002
            },
            "boas_test_used": False,
            "external_data_used": False
        }
    )

    print(
        "SOURCE-ONLY CORAL MATRICES VERIFIED.",
        flush=True
    )


def load_models(seed, device):

    cnn_mod = import_module(
        CNN_SCRIPT, "coral_cnn"
    )

    gru_mod = import_module(
        GRU_SCRIPT, "coral_gru"
    )

    cnn_mod.set_seed(seed)

    cfolder = CNN_RUN / f"seed_{seed}"
    gfolder = GRU_RUN / f"seed_{seed}"

    cs = read_json(
        cfolder / "validation_summary.json"
    )

    gs = read_json(
        gfolder / "validation_summary.json"
    )

    cp = cfolder / "best_validation_model.pt"
    gp = gfolder / "best_validation_model.pt"

    assert sha256(cp) == cs["checkpoint_sha256"]
    assert sha256(gp) == gs["checkpoint_sha256"]

    assert gs["cnn_sha256"] == cs["checkpoint_sha256"]
    assert cs["split_sha256"] == gs["split_sha256"]

    assert cs["boas_test_used"] is False
    assert gs["boas_test_used"] is False

    assert cs["loss_mode"] == "L1"

    cnn = cnn_mod.SupervisedEEGCNN().to(device)

    gru = gru_mod.ResidualBiGRU().to(device)

    cnn.load_state_dict(
        torch.load(
            cp,
            map_location="cpu",
            weights_only=True
        )["model_state_dict"],
        strict=True
    )

    gru.load_state_dict(
        torch.load(
            gp,
            map_location="cpu",
            weights_only=True
        )["model_state_dict"],
        strict=True
    )

    cnn.eval().requires_grad_(False)
    gru.eval().requires_grad_(False)

    return cnn, gru, cs, gs, gru_mod.metrics


@torch.inference_mode()
def infer(cnn, gru, x, ranges):

    features = []
    logits = []

    for start in range(0, len(x), 32):

        f = cnn.features(x[start:start+32])

        l = cnn.classifier(f)

        features.append(f.squeeze(-1))
        logits.append(l.squeeze(-1))

    f = torch.cat(features)
    l = torch.cat(logits)

    cpred = l.argmax(dim=-1).cpu().numpy()

    gpred = np.empty(len(x), dtype=np.int64)

    for start, stop in ranges:

        output = gru(
            f[start:stop],
            l[start:stop]
        )

        gpred[start:stop] = (
            output.argmax(dim=-1).cpu().numpy()
        )

    return cpred, gpred


@torch.inference_mode()
def evaluate(seed):

    device = gpu()

    fitted = read_json(
        OUT / "calibration_matrices.json"
    )

    assert fitted["script_sha256"] == sha256(
        Path(__file__)
    )

    assert fitted["geometry_sha256"] == sha256(
        GEOMETRY
    )

    cnn, gru, cs, gs, metrics = load_models(
        seed, device
    )

    assert (
        cs["split_sha256"]
        == fitted["split_sha256"]
    )

    geometry = read_json(GEOMETRY)

    records = [
        r for r in geometry["records"]
        if r["partition"] == "validation"
    ]

    predictions = {}

    for condition, mixing in SHIFTS.items():

        print(
            f"Seed {seed} | condition={condition}",
            flush=True
        )

        for r in records:

            path = validate_source(r)

            with np.load(
                path, allow_pickle=False
            ) as z:

                data = z["X"]
                y = z["y"].astype(np.int64)
                ix = z["original_indices"]

            assert np.array_equal(y, r["labels"])
            assert np.array_equal(
                ix, r["original_indices"]
            )

            onset = np.asarray(r["onsets"])

            cuts = (
                (np.diff(ix) != 1)
                | (np.abs(np.diff(onset)-30) > 0.25)
            )

            edges = np.r_[
                0, np.flatnonzero(cuts)+1, len(y)
            ]

            ranges = list(zip(
                edges[:-1], edges[1:]
            ))

            x = torch.from_numpy(data).to(device)

            if condition != "clean":
                x = transform(x, mixing)

            A = np.asarray(
                fitted["matrices"]
                [condition][r["pid"]]
                ["full_transform"]
            )

            for alpha in ALPHAS:

                if alpha == 0:
                    xx = x
                else:
                    matrix = (
                        (1-alpha)*I + alpha*A
                    )

                    xx = transform(x, matrix)

                cpred, gpred = infer(
                    cnn, gru, xx, ranges
                )

                for model, pred in [
                    ("cnn", cpred),
                    ("bigru", gpred)
                ]:

                    key = (condition, alpha, model)

                    predictions.setdefault(
                        key, []
                    ).append((
                        r["pid"],
                        y.copy(),
                        pred.copy()
                    ))

                del xx

            del x

        print(
            f"Seed {seed} | {condition} complete",
            flush=True
        )

    participant_rows = []
    pooled_rows = []

    for key, entries in predictions.items():

        condition, alpha, model = key

        truth = np.concatenate([
            e[1] for e in entries
        ])

        pred = np.concatenate([
            e[2] for e in entries
        ])

        assert len(truth) == 17187

        pooled = metrics(truth, pred)

        if condition == "clean" and alpha == 0:

            reference = (
                cs["validation"]
                if model == "cnn"
                else gs["validation"]
            )

            for name, value in pooled.items():

                assert abs(
                    value-reference[name]
                ) <= 1e-4, (
                    seed, model, name,
                    value, reference[name]
                )

            print(
                f"Raw validation reproduced: "
                f"{model}, seed={seed}",
                flush=True
            )

        pooled_rows.append({
            "seed": seed,
            "condition": condition,
            "alpha": alpha,
            "model": model,
            "epochs": len(truth),
            **pooled
        })

        for pid in sorted({
            e[0] for e in entries
        }):

            selected = [
                e for e in entries
                if e[0] == pid
            ]

            yt = np.concatenate([
                e[1] for e in selected
            ])

            yp = np.concatenate([
                e[2] for e in selected
            ])

            participant_rows.append({
                "seed": seed,
                "condition": condition,
                "alpha": alpha,
                "model": model,
                "pid": pid,
                "epochs": len(yt),
                **metrics(yt, yp)
            })

    p = pd.DataFrame(participant_rows)
    q = pd.DataFrame(pooled_rows)

    assert len(p) == 4*5*2*15
    assert len(q) == 4*5*2

    folder = OUT / f"seed_{seed}"

    save_csv(folder / "participant_metrics.csv", p)
    save_csv(folder / "pooled_metrics.csv", q)

    save_json(
        folder / "CALIBRATION_COMPLETED.json",
        {
            "seed": seed,
            "cnn_sha256": cs["checkpoint_sha256"],
            "bigru_sha256": gs["checkpoint_sha256"],
            "matrices_sha256": sha256(
                OUT / "calibration_matrices.json"
            ),
            "participant_rows": len(p),
            "pooled_rows": len(q),
            "raw_validation_verified": True,
            "boas_test_used": False,
            "external_data_used": False
        }
    )

    print(
        f"COMPLETE seed {seed}",
        flush=True
    )


def summarize():

    tables = []
    pooled = []

    for seed in SEEDS:

        folder = OUT / f"seed_{seed}"

        done = read_json(
            folder / "CALIBRATION_COMPLETED.json"
        )

        assert done["raw_validation_verified"]

        assert done["matrices_sha256"] == sha256(
            OUT / "calibration_matrices.json"
        )

        p = pd.read_csv(
            folder / "participant_metrics.csv",
            dtype={"pid": str}
        )

        q = pd.read_csv(
            folder / "pooled_metrics.csv"
        )

        assert len(p) == 600
        assert len(q) == 40
        assert set(p.seed) == {seed}

        tables.append(p)
        pooled.append(q)

    df = pd.concat(tables, ignore_index=True)

    assert len(df) == 3000

    assert not df.duplicated([
        "seed", "condition", "alpha",
        "model", "pid"
    ]).any()

    primary = df[df.model == "bigru"]

    table = primary.groupby(
        ["alpha", "condition"]
    ).macro_f1.mean().unstack()

    table = table[list(SHIFTS)]

    table["mean_macro_f1"] = table.mean(axis=1)

    table["gain_over_raw"] = (
        table["mean_macro_f1"]
        - table.loc[0, "mean_macro_f1"]
    )

    table["clean_change"] = (
        table["clean"] - table.loc[0, "clean"]
    )

    eligible = table[
        (table.index > 0)
        & (table.gain_over_raw >= 0.002)
        & (table.clean_change >= -0.005)
    ]

    if eligible.empty:
        selected = 0.0
    else:
        best = eligible.mean_macro_f1.max()

        selected = float(
            eligible[
                eligible.mean_macro_f1
                >= best - 0.002
            ].index.min()
        )

    print(
        "\n=== SOURCE-ONLY ALIGNMENT CALIBRATION ==="
    )

    print(
        table.to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print(
        "\n=== CNN AND BIGRU COMPARISON ==="
    )

    print(
        df.groupby(["model", "alpha"])[
            ["accuracy", "macro_f1",
             "cohen_kappa", "n1_f1"]
        ].mean().to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nSelected alpha:", selected)

    save_csv(
        OUT / "all_participant_metrics.csv",
        df
    )

    save_csv(
        OUT / "all_pooled_metrics.csv",
        pd.concat(pooled, ignore_index=True)
    )

    save_csv(
        OUT / "alignment_ranking.csv",
        table.reset_index()
    )

    save_json(
        OUT / "SELECTED_ALIGNMENT.json",
        {
            "alpha": selected,
            "selection_domain":
                "BOAS_validation_synthetic_shifts",
            "reference_covariance_partition": "train",
            "seeds": list(SEEDS),
            "selection_metric":
                "equal_participant_mean_macro_f1",
            "matrices_sha256": sha256(
                OUT / "calibration_matrices.json"
            ),
            "boas_test_used": False,
            "external_data_used": False
        }
    )

    print("\n=== FINAL STATUS ===")
    print("Five model pairs evaluated.")
    print("Four simulated conditions evaluated.")
    print("Five alignment strengths evaluated.")
    print("Raw validation predictions checked.")
    print("Alignment selection saved.")
    print("No neural network retraining performed.")
    print("No held-out test or external data accessed.")


def main():

    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--prepare", action="store_true"
    )

    mode.add_argument(
        "--seed", type=int, choices=SEEDS
    )

    mode.add_argument(
        "--summary", action="store_true"
    )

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
