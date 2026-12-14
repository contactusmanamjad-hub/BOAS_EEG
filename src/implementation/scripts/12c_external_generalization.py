
"""Five-seed external generalization: EXPLORATORY ONLY."""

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
BASE = ROOT / "outputs/second_paper"

OUT = BASE / (
    "external_evaluation/"
    "six_cohort_five_seed_L1_partial_coral_v1"
)

CAL = BASE / "boas_source_coral_calibration_v1"

SEEDS = (7, 42, 99, 123, 2025)

CONDITIONS = {
    "raw": 0.0,
    "partial": 0.5,
    "full": 1.0
}

MODELS = ["cnn", "bigru"]

I = np.eye(6, dtype=np.float64)

SCRIPTS = {
    "external": ROOT / "scripts/12_external_evaluation.py",
    "calibration": ROOT / "scripts/12b_source_coral_calibration.py",
    "cnn": ROOT / "scripts/04c_cnn_loss_ablation.py",
    "bigru": ROOT / "scripts/05c_train_temporal_controls.py"
}

LIMITATIONS = [
    "EXPLORATORY_ONLY",
    "Previously examined external cohorts",
    "Zero source scientific certifications",
    "ANPHY artifact masks not applied",
    "RichSleep stage codebook and clock provisional",
    "Reference derivation uncertainties remain",
    "Target covariance uses other participants' unlabeled EEG",
    "Target donor QC includes eligible unscored signals",
    "Post-alignment diagnostics use scored signals only"
]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def jread(path):
    return json.loads(Path(path).read_text())


def save_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        assert path.read_text() == content, path
        return

    tmp = path.with_name(path.name + ".partial")

    with tmp.open("x") as f:
        f.write(content)

    os.replace(tmp, path)


def save_json(path, obj):
    save_text(path, json.dumps(obj, indent=2))


def save_csv(path, df):
    save_text(path, df.to_csv(index=False))


def import_module(path, name):
    spec = importlib.util.spec_from_file_location(
        name, path
    )

    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)

    return mod


def modules():
    old = import_module(
        SCRIPTS["external"], "external_legacy"
    )

    cal = import_module(
        SCRIPTS["calibration"], "external_calibration"
    )

    return old, cal


def provenance():

    return {
        "evaluator_sha256": sha256(Path(__file__)),
        "source_scripts": {
            k: sha256(v)
            for k, v in SCRIPTS.items()
        }
    }


def model_hashes():

    result = {}

    for seed in SEEDS:

        cfolder = BASE / (
            f"boas_cnn_full_data_loss_L1_v1/seed_{seed}"
        )

        gfolder = BASE / (
            f"boas_temporal_controls_L1_v1/bigru/seed_{seed}"
        )

        cs = jread(cfolder / "validation_summary.json")
        gs = jread(gfolder / "validation_summary.json")

        ch = sha256(cfolder / "best_validation_model.pt")
        gh = sha256(gfolder / "best_validation_model.pt")

        assert ch == cs["checkpoint_sha256"]
        assert gh == gs["checkpoint_sha256"]

        assert gs["cnn_sha256"] == ch
        assert cs["split_sha256"] == gs["split_sha256"]

        assert cs["seed"] == gs["seed"] == seed
        assert cs["loss_mode"] == "L1"
        assert gs["model"] == "bigru"

        assert cs["boas_test_used"] is False
        assert gs["boas_test_used"] is False

        assert gs["script_sha256"] == sha256(SCRIPTS["bigru"])

        result[str(seed)] = {
            "cnn_sha256": ch,
            "bigru_sha256": gh,
            "split_sha256": cs["split_sha256"]
        }

    assert len({
        v["split_sha256"] for v in result.values()
    }) == 1

    return result


def prepare():

    old, cal = modules()

    selected = jread(
        CAL / "SELECTED_ALIGNMENT.json"
    )

    matrix_file = CAL / "calibration_matrices.json"

    assert sha256(matrix_file) == selected["matrices_sha256"]

    assert selected["alpha"] == 0.5
    assert selected["boas_test_used"] is False
    assert selected["external_data_used"] is False
    assert selected["reference_covariance_partition"] == "train"

    calibration = jread(matrix_file)

    assert calibration["source_epochs"] == 85527

    cs = np.asarray(
        calibration["source_covariance"],
        dtype=np.float64
    )

    assert cs.shape == (6, 6)
    assert np.isfinite(cs).all()

    assert calibration["eigen_floor"] == old.EIG_FLOOR
    assert old.EIG_FLOOR == cal.EIG_FLOOR

    hashes = model_hashes()

    assert all(
        v["split_sha256"] == calibration["split_sha256"]
        for v in hashes.values()
    )

    cohorts = list(old.COHORTS)

    records = old.scan_population(ROOT, cohorts)

    assert len(records) == 108

    assert sum(
        r["scored_epochs"] for r in records
    ) == 110084

    participants = {
        (r["dataset"], r["subject"])
        for r in records
    }

    assert len(participants) == 101

    print("=== FROZEN EXTERNAL POPULATION ===")

    for ds in cohorts:

        rr = [r for r in records if r["dataset"] == ds]

        print(
            ds,
            "| recordings:", len(rr),
            "| participants:", len({
                r["subject"] for r in rr
            }),
            "| scored epochs:", sum(
                r["scored_epochs"] for r in rr
            )
        )

    # Label-free fitting: access only signal-QC scatter
    # and sample-count arrays.
    scatters = {}

    for r in records:

        with np.load(
            r["file"], allow_pickle=False
        ) as z:

            s = np.asarray(
                z["signal_qc_scatter"],
                dtype=np.float64
            )

            n = int(
                z["signal_qc_sample_count"].item()
            )

            ep = int(
                z["signal_qc_epoch_count"].item()
            )

        assert s.shape == (6, 6)
        assert np.isfinite(s).all()
        assert np.allclose(s, s.T)
        assert n == ep * 3840

        scatters[r["file"]] = (s, n, ep)

    matrices = {}

    for ds in cohorts:

        rr = [r for r in records if r["dataset"] == ds]

        people = sorted({
            r["subject"] for r in rr
        })

        matrices[ds] = {}

        for pid in people:

            eligible = [
                r for r in rr
                if r["subject"] != pid
            ]

            donor_ids = sorted({
                r["subject"] for r in eligible
            })

            assert pid not in donor_ids
            assert len(donor_ids) == len(people) - 1

            s = sum(
                scatters[r["file"]][0]
                for r in eligible
            )

            n = sum(
                scatters[r["file"]][1]
                for r in eligible
            )

            ct = cal.symmetric(s / n)

            A = cal.coral(cs, ct)

            assert np.isfinite(A).all()

            matrices[ds][pid] = {
                "donor_participants": donor_ids,
                "donor_recordings": len(eligible),
                "donor_samples": n,
                "target_covariance": ct.tolist(),
                "full_transform": A.tolist(),
                "partial_transform": (
                    0.5 * I + 0.5 * A
                ).tolist()
            }

        print(
            f"{ds}: {len(people)} "
            "participant-excluded transforms verified",
            flush=True
        )

    save_json(
        OUT / "FROZEN_EXTERNAL_PROTOCOL.json",
        {
            **provenance(),
            "status": "EXPLORATORY_ONLY",
            "scientific_certifications": 0,
            "source_covariance_partition": "train",
            "source_epochs": 85527,
            "source_covariance": cs.tolist(),
            "selected_alpha": 0.5,
            "conditions": CONDITIONS,
            "eigen_floor": old.EIG_FLOOR,
            "calibration_sha256": sha256(matrix_file),
            "alignment_selection_sha256": sha256(
                CAL / "SELECTED_ALIGNMENT.json"
            ),
            "model_hashes": hashes,
            "cohorts": cohorts,
            "records": records,
            "matrices": matrices,
            "external_stage_arrays_opened_during_fit": False,
            "anphy_mask_applied": False,
            "continuity_tolerance_seconds": 0.25,
            "continuity_policy": "index_and_onset",
            "limitations": LIMITATIONS
        }
    )

    print(
        "\n101 label-free LOSO matrices frozen.",
        flush=True
    )


@torch.inference_mode()
def evaluate(seed):

    old, cal = modules()

    protocol_path = OUT / "FROZEN_EXTERNAL_PROTOCOL.json"
    protocol = jread(protocol_path)

    for k, v in provenance().items():
        assert protocol[k] == v

    assert protocol["selected_alpha"] == 0.5

    assert protocol["model_hashes"] == model_hashes()

    assert protocol["calibration_sha256"] == sha256(
        CAL / "calibration_matrices.json"
    )

    assert protocol["alignment_selection_sha256"] == sha256(
        CAL / "SELECTED_ALIGNMENT.json"
    )

    records = old.scan_population(
        ROOT, protocol["cohorts"]
    )

    assert records == protocol["records"]

    folder = OUT / f"seed_{seed}"

    done = folder / "EVALUATION_COMPLETED.json"

    if done.exists():

        prior = jread(done)

        assert prior["protocol_sha256"] == sha256(
            protocol_path
        )

        for name, digest in prior["files"].items():
            assert sha256(folder / name) == digest

        print(f"Seed {seed}: already completed and verified.")
        return

    device = cal.gpu()

    cnn, gru, cs, gs, _ = cal.load_models(
        seed, device
    )

    cs_matrix = np.asarray(
        protocol["source_covariance"]
    )

    predictions = []
    diagnostics = []

    for k, r in enumerate(records, 1):

        assert old.stamp(r["file"]) == r["stamp"]

        x, y, ix, onset = old.read_scored(
            r["file"]
        )

        assert len(x) == r["scored_epochs"]
        assert np.all(np.diff(ix) > 0)

        # Match the gap-aware BiGRU training policy.
        cuts = (
            (np.diff(ix) != 1)
            | (np.abs(np.diff(onset) - 30) > 0.25)
        )

        edges = np.r_[
            0, np.flatnonzero(cuts) + 1, len(x)
        ]

        ranges = list(zip(edges[:-1], edges[1:]))

        assert sum(
            b-a for a, b in ranges
        ) == len(x)

        xx = torch.from_numpy(x).to(device)

        obj = protocol["matrices"][
            r["dataset"]
        ][r["subject"]]

        result = pd.DataFrame({
            "dataset": r["dataset"],
            "subject": r["subject"],
            "recording": r["name"],
            "original_index": ix,
            "onset_seconds": onset,
            "true_stage": y
        })

        for condition, alpha in CONDITIONS.items():

            if condition == "raw":
                transformed = xx
            else:

                matrix = np.asarray(
                    obj["partial_transform"]
                    if condition == "partial"
                    else obj["full_transform"]
                )

                transformed = cal.transform(
                    xx, matrix
                )

            cpred, gpred = cal.infer(
                cnn, gru, transformed, ranges
            )

            assert len(cpred) == len(gpred) == len(x)
            assert np.isin(cpred, np.arange(5)).all()
            assert np.isin(gpred, np.arange(5)).all()

            result[f"cnn_{condition}"] = cpred
            result[f"bigru_{condition}"] = gpred

            scatter, n = cal.scatter(transformed)

            covariance = scatter / n

            distance = np.linalg.norm(
                covariance - cs_matrix,
                ord="fro"
            )

            diagnostics.append({
                "seed": seed,
                "dataset": r["dataset"],
                "subject": r["subject"],
                "recording": r["name"],
                "condition": condition,
                "alpha": alpha,
                "epochs": len(x),
                "segments": len(ranges),
                "index_gaps": int(
                    (np.diff(ix) != 1).sum()
                ),
                "onset_gaps": int(
                    (np.abs(np.diff(onset)-30) > 0.25).sum()
                ),
                "covariance_distance_to_source": float(distance)
            })

            del transformed

        predictions.append(result)

        del xx, x

        if k % 5 == 0 or k == len(records):

            print(
                f"Seed {seed} | {k}/{len(records)} "
                f"| {r['dataset']} | {r['subject']}",
                flush=True
            )

    df = pd.concat(
        predictions, ignore_index=True
    )

    assert len(df) == 110084

    assert not df.duplicated([
        "dataset", "recording", "original_index"
    ]).any()

    pooled_rows = []
    subject_rows = []
    recording_rows = []

    def measure_group(g, metadata, target):

        y = g["true_stage"].to_numpy()

        for model in MODELS:

            for condition in CONDITIONS:

                pred = g[
                    f"{model}_{condition}"
                ].to_numpy()

                target.append({
                    "seed": seed,
                    **metadata,
                    "model": model,
                    "condition": condition,
                    "epochs": len(g),
                    **old.measure(y, pred)
                })

    for ds, g in df.groupby("dataset"):

        measure_group(
            g, {"dataset": ds}, pooled_rows
        )

    measure_group(
        df, {"dataset": "ALL"}, pooled_rows
    )

    for (ds, pid), g in df.groupby([
        "dataset", "subject"
    ]):

        measure_group(
            g,
            {"dataset": ds, "subject": pid},
            subject_rows
        )

    for (ds, pid, rec), g in df.groupby([
        "dataset", "subject", "recording"
    ]):

        measure_group(
            g,
            {
                "dataset": ds,
                "subject": pid,
                "recording": rec
            },
            recording_rows
        )

    assert len(pooled_rows) == 42
    assert len(subject_rows) == 606
    assert len(recording_rows) == 648

    outputs = {
        "paired_epoch_predictions.csv": df,
        "pooled_metrics.csv": pd.DataFrame(pooled_rows),
        "per_subject_metrics.csv": pd.DataFrame(subject_rows),
        "per_recording_metrics.csv": pd.DataFrame(recording_rows),
        "covariance_diagnostics.csv": pd.DataFrame(diagnostics)
    }

    for name, table in outputs.items():
        save_csv(folder / name, table)

    save_json(
        done,
        {
            "seed": seed,
            "status": "EXPLORATORY_COMPLETE",
            "scientific_certifications": 0,
            "protocol_sha256": sha256(protocol_path),
            "recordings": 108,
            "participants": 101,
            "scored_epochs": 110084,
            "files": {
                name: sha256(folder / name)
                for name in outputs
            }
        }
    )

    print(
        f"COMPLETE external evaluation: seed {seed}",
        flush=True
    )


def summarize():

    protocol_path = OUT / "FROZEN_EXTERNAL_PROTOCOL.json"

    subject_tables = []
    pooled_tables = []
    recording_tables = []

    for seed in SEEDS:

        folder = OUT / f"seed_{seed}"

        done = jread(
            folder / "EVALUATION_COMPLETED.json"
        )

        assert done["protocol_sha256"] == sha256(
            protocol_path
        )

        for name, digest in done["files"].items():
            assert sha256(folder / name) == digest

        subject_tables.append(pd.read_csv(
            folder / "per_subject_metrics.csv"
        ))

        pooled_tables.append(pd.read_csv(
            folder / "pooled_metrics.csv"
        ))

        recording_tables.append(pd.read_csv(
            folder / "per_recording_metrics.csv"
        ))

    subjects = pd.concat(
        subject_tables, ignore_index=True
    )

    pooled = pd.concat(
        pooled_tables, ignore_index=True
    )

    recordings = pd.concat(
        recording_tables, ignore_index=True
    )

    assert len(subjects) == 3030
    assert len(pooled) == 210
    assert len(recordings) == 3240

    metrics = [
        "accuracy", "macro_f1",
        "weighted_f1", "cohen_kappa", "f1_n1"
    ]

    # First average participants inside each cohort.
    cohort = subjects.groupby([
        "seed", "dataset", "model", "condition"
    ])[metrics].mean().reset_index()

    # Equal cohort weight, followed by seed averaging.
    seed_balanced = cohort.groupby([
        "seed", "model", "condition"
    ])[metrics].mean().reset_index()

    ranking = seed_balanced.groupby([
        "model", "condition"
    ])[metrics].agg(["mean", "std"])

    print("\n=== EQUAL-COHORT PARTICIPANT MEAN AND SD ===")

    print(ranking.to_string(
        float_format=lambda x: f"{x:.6f}"
    ))

    print("\n=== POOLED EPOCH METRICS: FIVE-SEED MEAN ===")

    print(
        pooled.groupby([
            "dataset", "model", "condition"
        ])[metrics].mean().to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n=== PRIMARY MODEL: COHORT-WISE MACRO-F1 ===")

    primary = cohort[
        cohort.model == "bigru"
    ].groupby([
        "dataset", "condition"
    ]).macro_f1.mean().unstack()

    primary["partial_minus_raw_x100"] = (
        100 * (primary["partial"] - primary["raw"])
    )

    primary["partial_minus_full_x100"] = (
        100 * (primary["partial"] - primary["full"])
    )

    print(primary.to_string(
        float_format=lambda x: f"{x:.6f}"
    ))

    print("\n=== PARTICIPANT-LEVEL NEGATIVE TRANSFER ===")

    wide = subjects[
        subjects.model == "bigru"
    ].pivot(
        index=["dataset", "subject", "seed"],
        columns="condition",
        values="macro_f1"
    )

    wide["partial_gain"] = (
        wide["partial"] - wide["raw"]
    )

    wide["full_gain"] = (
        wide["full"] - wide["raw"]
    )

    # Average across seeds before counting participants.
    effects = wide.groupby(
        level=["dataset", "subject"]
    )[["partial_gain", "full_gain"]].mean()

    print("Participants:", len(effects))

    for col in effects.columns:

        print(
            col,
            "| improved:", int((effects[col] > 0).sum()),
            "| unchanged:", int((effects[col] == 0).sum()),
            "| worsened:", int((effects[col] < 0).sum()),
            "| mean gain:", float(effects[col].mean())
        )

    outputs = {
        "all_per_subject_metrics.csv": subjects,
        "all_pooled_metrics.csv": pooled,
        "all_per_recording_metrics.csv": recordings,
        "cohort_participant_mean.csv": cohort,
        "seed_equal_cohort_metrics.csv": seed_balanced,
        "primary_cohort_comparison.csv": primary.reset_index(),
        "participant_adaptation_effects.csv": effects.reset_index()
    }

    for name, table in outputs.items():
        save_csv(OUT / name, table)

    save_json(
        OUT / "EVALUATION_COMPLETED.json",
        {
            "status": "EXPLORATORY_COMPLETE_NOT_SCIENTIFICALLY_CERTIFIED",
            "scientific_certifications": 0,
            "seeds": list(SEEDS),
            "datasets": 6,
            "recordings": 108,
            "participants": 101,
            "scored_epochs": 110084,
            "selected_alpha": 0.5,
            "protocol_sha256": sha256(protocol_path),
            "limitations": LIMITATIONS,
            "files": {
                name: sha256(OUT / name)
                for name in outputs
            }
        }
    )

    print("\n=== FINAL STATUS ===")
    print("All five seed evaluations verified.")
    print("180 cohort-model-seed comparisons completed.")
    print("Paired predictions preserved.")
    print("Raw, partial and full CORAL compared.")
    print("Frozen alpha remains 0.50.")
    print("No neural network retraining performed.")
    print("No BOAS held-out test data accessed.")
    print("Scientific status: EXPLORATORY ONLY.")


def main():

    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--seed", type=int, choices=SEEDS)
    mode.add_argument("--summary", action="store_true")

    parser.add_argument(
        "--allow-provisional",
        action="store_true"
    )

    args = parser.parse_args()

    assert args.allow_provisional, (
        "External cohorts are not scientifically certified."
    )

    torch.set_num_threads(2)

    if args.prepare:
        prepare()
    elif args.summary:
        summarize()
    else:
        evaluate(args.seed)


if __name__ == "__main__":
    main()
