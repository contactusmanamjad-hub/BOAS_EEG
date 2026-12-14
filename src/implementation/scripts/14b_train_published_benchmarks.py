
"""E08: full-data six-channel architecture benchmarks."""

import argparse
import importlib.util
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    cohen_kappa_score
)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/second_paper"

OUT = BASE / "published_benchmarks/full_data_L1_v1"

PILOT_SCRIPT = (
    ROOT / "scripts/14a_published_benchmark_pilot.py"
)

PILOT_ROOT = BASE / "published_benchmarks/pilot_v1"

spec = importlib.util.spec_from_file_location(
    "benchmark_pilot", PILOT_SCRIPT
)

pilot = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pilot
spec.loader.exec_module(pilot)

SEEDS = [7, 42, 99, 123, 2025]

CONFIG = {
    "pretraining_max_epochs": 30,
    "pretraining_patience": 8,
    "joint_max_epochs": 50,
    "joint_patience": 10,
    "minimum_progress": 0.001,
    "pretraining_batch_size": 128,
    "joint_batch_sequences": 16,
    "tiny_sequence_length": 20,
    "deep_sequence_length": 25,
    "learning_rate": 3e-4,
    "deep_finetune_cnn_lr": 3e-5,
    "weight_decay": 1e-4,
    "gradient_clip": 5.0,
    "scheduler_patience": 3,
    "scheduler_factor": 0.5,
    "minimum_lr": 1e-7,
    "class_weight_exponent": 0.5,
    "checkpoint_metric": "macro_f1",
    "include_all_sequence_tails": True,
    "validation_context": "complete_contiguous_segments",
    "augmentation": "none",
    "optimizer": "AdamW"
}


def sha(path):
    return pilot.sha(path)


def read_json(path):
    return json.loads(path.read_text())


def atomic_text(path, content):

    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_name(path.name + ".tmp")

    tmp.write_text(content)

    os.replace(tmp, path)


def atomic_json(path, obj):
    atomic_text(path, json.dumps(obj, indent=2))


def atomic_checkpoint(path, state):

    tmp = path.with_name(path.name + ".tmp")

    torch.save(state, tmp)

    os.replace(tmp, path)


def load_checkpoint(path):
    return torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )


def verify_pilots():

    pilot.verify_repositories()

    for model in ["tiny", "deep"]:

        for seed in [7, 2025]:

            path = (
                PILOT_ROOT / model
                / f"seed_{seed}/pilot_result.json"
            )

            s = read_json(path)

            assert s["script_sha256"] == sha(PILOT_SCRIPT)

            assert s["geometry_sha256"] == sha(
                pilot.GEOMETRY
            )

            assert s["upstream_commits"] == pilot.COMMITS
            assert s["boas_test_used"] is False
            assert s["external_data_used"] is False

    print("All four implementation pilots verified.")


def fingerprint(model, seed):

    return {
        "model": model,
        "seed": seed,
        "script_sha256": sha(Path(__file__)),
        "pilot_script_sha256": sha(PILOT_SCRIPT),
        "geometry_sha256": sha(pilot.GEOMETRY),
        "calibration_sha256": sha(pilot.CALIBRATION),
        "upstream_commits": pilot.COMMITS,
        "configuration": CONFIG,
        "boas_test_used": False,
        "external_data_used": False
    }


def make_batches(records, length, batch_size, rng):

    # Group equal-length sequences to avoid padding.
    # Every sequence tail is retained.

    by_length = defaultdict(list)

    seen = 0

    for k, r in enumerate(records):

        for start, stop in r["ranges"]:

            for a in range(start, stop, length):

                b = min(a + length, stop)

                by_length[b-a].append((k, a, b))

                seen += b-a

    expected = sum(len(r["y"]) for r in records)

    assert seen == expected == 85527

    batches = []

    for size, blocks in by_length.items():

        order = rng.permutation(len(blocks))

        for start in range(0, len(order), batch_size):

            indices = order[start:start+batch_size]

            batches.append([
                blocks[int(i)] for i in indices
            ])

    order = rng.permutation(len(batches))

    return [batches[int(i)] for i in order]


def optimizer_for(model, mode, phase):

    if phase == "pretrain":

        parameters = [
            p for name, p in model.named_parameters()
            if name.startswith((
                "small.", "large.", "pretrain_head."
            ))
        ]

        groups = [{
            "params": parameters,
            "lr": CONFIG["learning_rate"]
        }]

    elif mode == "deep":

        cnn_params = []
        temporal_params = []

        for name, p in model.named_parameters():

            if name.startswith("pretrain_head."):
                continue

            if name.startswith(("small.", "large.")):
                cnn_params.append(p)
            else:
                temporal_params.append(p)

        groups = [
            {
                "params": cnn_params,
                "lr": CONFIG["deep_finetune_cnn_lr"]
            },
            {
                "params": temporal_params,
                "lr": CONFIG["learning_rate"]
            }
        ]

    else:

        groups = [{
            "params": list(model.parameters()),
            "lr": CONFIG["learning_rate"]
        }]

    return torch.optim.AdamW(
        groups,
        weight_decay=CONFIG["weight_decay"]
    )


def train_epoch(
    model, mode, phase, records,
    optimizer, weights, rng, device
):

    model.train()

    if phase == "pretrain":

        length = 1

        batch_size = CONFIG[
            "pretraining_batch_size"
        ]

    else:

        length = (
            CONFIG["tiny_sequence_length"]
            if mode == "tiny"
            else CONFIG["deep_sequence_length"]
        )

        batch_size = CONFIG[
            "joint_batch_sequences"
        ]

    batches = make_batches(
        records, length, batch_size, rng
    )

    criterion = nn.CrossEntropyLoss(
        weight=weights
    )

    loss_sum = 0.0
    correct = 0
    seen = 0
    singleton_batches = 0

    for step, blocks in enumerate(batches, 1):

        xx, yy = [], []

        for k, a, b in blocks:

            xx.append(records[k]["x"][a:b])
            yy.append(records[k]["y"][a:b])

        x = torch.from_numpy(
            np.stack(xx)
        ).to(device)

        y = torch.from_numpy(
            np.stack(yy)
        ).to(device)

        optimizer.zero_grad(set_to_none=True)

        # DeepSleepNet shortcut BatchNorm requires
        # more than one sample in training mode.
        singleton = (
            phase == "joint"
            and mode == "deep"
            and y.numel() == 1
        )

        if singleton:

            model.shortcut[1].eval()

            singleton_batches += 1

        if phase == "pretrain":

            output = model.pretrain(
                x.reshape(-1, 6, 3840)
            )

        else:

            output = model(x)

        if singleton:
            model.shortcut[1].train()

        output = output.reshape(-1, 5)
        target = y.reshape(-1)

        assert output.shape == (target.numel(), 5)

        loss = criterion(output, target)

        assert torch.isfinite(loss).item()

        loss.backward()

        grad = nn.utils.clip_grad_norm_(
            model.parameters(),
            CONFIG["gradient_clip"]
        )

        assert torch.isfinite(grad).item()

        optimizer.step()

        n = target.numel()

        loss_sum += loss.item() * n

        correct += (
            output.argmax(-1) == target
        ).sum().item()

        seen += n

        if step % 100 == 0:

            print(
                f"  {phase} | batch {step}/{len(batches)}"
                f" | seen={seen}"
                f" | loss={loss_sum/seen:.5f}",
                flush=True
            )

    assert seen == 85527

    return {
        "training_loss": loss_sum / seen,
        "training_accuracy": correct / seen,
        "training_epochs_seen": seen,
        "optimizer_steps": len(batches),
        "singleton_batches": singleton_batches
    }


@torch.inference_mode()
def evaluate_pretraining(model, records, device):

    model.eval()

    truths = []
    predictions = []

    for r in records:

        x = r["x"]

        for start in range(0, len(x), 128):

            xb = torch.from_numpy(
                x[start:start+128]
            ).to(device)

            output = model.pretrain(xb)

            predictions.append(
                output.argmax(-1).cpu().numpy()
            )

        truths.append(r["y"])

    y = np.concatenate(truths)
    p = np.concatenate(predictions)

    assert len(y) == len(p) == 17187

    f1 = f1_score(
        y, p, labels=range(5),
        average=None, zero_division=0
    )

    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(f1_score(
            y, p, labels=range(5),
            average="weighted", zero_division=0
        )),
        "cohen_kappa": float(cohen_kappa_score(y, p)),
        "stage_f1": dict(zip(
            ["Wake", "N1", "N2", "N3", "REM"],
            f1.tolist()
        ))
    }


def train_phase(
    model, mode, seed, phase,
    population, weights, device,
    folder, identity
):

    folder.mkdir(parents=True, exist_ok=True)

    best_path = folder / "best_validation_model.pt"
    last_path = folder / "last_training_state.pt"
    done_path = folder / "PHASE_COMPLETED.json"
    history_path = folder / "training_history.csv"

    if done_path.exists():

        done = read_json(done_path)

        assert done["fingerprint"] == identity
        assert done["phase"] == phase

        for filename, digest in done["files"].items():

            assert sha(folder / filename) == digest

        model.load_state_dict(
            load_checkpoint(best_path)["model_state_dict"],
            strict=True
        )

        print(f"{phase}: completed and verified.")

        return done

    phase_seed = seed + (
        10000 if phase == "joint" else 0
    )

    pilot.set_seed(phase_seed)

    rng = np.random.default_rng(phase_seed)

    optimizer = optimizer_for(model, mode, phase)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=CONFIG["scheduler_factor"],
        patience=CONFIG["scheduler_patience"],
        threshold=CONFIG["minimum_progress"],
        threshold_mode="abs",
        min_lr=CONFIG["minimum_lr"]
    )

    max_epochs = CONFIG[
        "pretraining_max_epochs"
        if phase == "pretrain"
        else "joint_max_epochs"
    ]

    patience = CONFIG[
        "pretraining_patience"
        if phase == "pretrain"
        else "joint_patience"
    ]

    best_score = -1.0
    best_epoch = 0

    progress_score = -1.0
    stale = 0
    first_epoch = 1

    history = []

    if last_path.exists():

        state = load_checkpoint(last_path)

        assert state["fingerprint"] == identity
        assert state["phase"] == phase

        model.load_state_dict(
            state["model_state_dict"], strict=True
        )

        optimizer.load_state_dict(
            state["optimizer_state_dict"]
        )

        scheduler.load_state_dict(
            state["scheduler_state_dict"]
        )

        rng.bit_generator.state = state["numpy_rng"]

        torch.set_rng_state(state["torch_rng"])

        torch.cuda.set_rng_state(state["cuda_rng"])

        first_epoch = state["epoch"] + 1

        best_score = state["best_score"]
        best_epoch = state["best_epoch"]

        progress_score = state["progress_score"]
        stale = state["stale"]
        history = state["history"]

        print(
            f"Resuming {phase} at epoch {first_epoch}",
            flush=True
        )

    elif best_path.exists():

        raise RuntimeError(
            "Best checkpoint exists without resume state: "
            + str(folder)
        )

    for epoch in range(first_epoch, max_epochs+1):

        if stale >= patience:
            break

        started = time.perf_counter()

        training = train_epoch(
            model, mode, phase,
            population["train"],
            optimizer, weights,
            rng, device
        )

        if phase == "pretrain":

            validation = evaluate_pretraining(
                model,
                population["validation"],
                device
            )

        else:

            validation = pilot.evaluate(
                model,
                population["validation"],
                device
            )

        score = validation["macro_f1"]

        assert np.isfinite(score)

        scheduler.step(score)

        if score > best_score:

            best_score = score
            best_epoch = epoch

            atomic_checkpoint(
                best_path,
                {
                    "fingerprint": identity,
                    "phase": phase,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "validation": validation
                }
            )

        if score > (
            progress_score + CONFIG["minimum_progress"]
        ):

            progress_score = score
            stale = 0

        else:
            stale += 1

        torch.cuda.synchronize()

        row = {
            "epoch": epoch,
            **training,
            "validation_accuracy": validation["accuracy"],
            "validation_macro_f1": score,
            "validation_weighted_f1":
                validation["weighted_f1"],
            "validation_kappa":
                validation["cohen_kappa"],
            "validation_n1_f1":
                validation["stage_f1"]["N1"],
            "learning_rates": [
                g["lr"] for g in optimizer.param_groups
            ],
            "best_epoch": best_epoch,
            "best_macro_f1": best_score,
            "stale_epochs": stale,
            "epoch_seconds": (
                time.perf_counter()-started
            )
        }

        history.append(row)

        atomic_checkpoint(
            last_path,
            {
                "fingerprint": identity,
                "phase": phase,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict":
                    optimizer.state_dict(),
                "scheduler_state_dict":
                    scheduler.state_dict(),
                "numpy_rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(),
                "best_score": best_score,
                "best_epoch": best_epoch,
                "progress_score": progress_score,
                "stale": stale,
                "history": history
            }
        )

        atomic_text(
            history_path,
            pd.DataFrame(history).to_csv(index=False)
        )

        print(
            f"\n{mode} seed={seed} {phase}"
            f" | epoch {epoch}/{max_epochs}"
            f" | train_loss={training['training_loss']:.5f}"
            f" | val_acc={validation['accuracy']:.5f}"
            f" | val_f1={score:.5f}"
            f" | N1={validation['stage_f1']['N1']:.5f}"
            f" | best={best_score:.5f}"
            f" | patience={stale}/{patience}"
            f" | seconds={row['epoch_seconds']:.1f}",
            flush=True
        )

    best = load_checkpoint(best_path)

    assert best["epoch"] == best_epoch

    model.load_state_dict(
        best["model_state_dict"], strict=True
    )

    atomic_text(
        history_path,
        pd.DataFrame(history).to_csv(index=False)
    )

    done = {
        "fingerprint": identity,
        "phase": phase,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "training_seconds": float(sum(
            h["epoch_seconds"] for h in history
        )),
        "validation": best["validation"],
        "files": {
            p.name: sha(p)
            for p in [
                best_path, last_path, history_path
            ]
        }
    }

    atomic_json(done_path, done)

    print(
        f"COMPLETE {phase} | "
        f"best epoch={best_epoch} | "
        f"macro-F1={best_score:.6f}",
        flush=True
    )

    return done


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["tiny", "deep"],
        required=True
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        required=True
    )

    args = parser.parse_args()

    torch.set_num_threads(2)

    verify_pilots()

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1

    device = torch.device("cuda:0")

    free, _ = torch.cuda.mem_get_info(0)

    assert free >= (
        5*1024**3 if args.model == "deep"
        else 3*1024**3
    )

    identity = fingerprint(
        args.model, args.seed
    )

    folder = (
        OUT / args.model / f"seed_{args.seed}"
    )

    folder.mkdir(parents=True, exist_ok=True)

    summary_path = folder / "TRAINING_COMPLETED.json"

    if summary_path.exists():

        summary = read_json(summary_path)

        assert summary["fingerprint"] == identity

        assert sha(
            folder / "joint/best_validation_model.pt"
        ) == summary["checkpoint_sha256"]

        print("Completed benchmark checkpoint verified.")
        print(json.dumps(summary, indent=2))

        return

    pilot.set_seed(args.seed)

    model = (
        pilot.TinySleepNetAdapted()
        if args.model == "tiny"
        else pilot.DeepSleepNetAdapted()
    ).to(device)

    population = pilot.load_population()

    counts = np.bincount(
        np.concatenate([
            r["y"] for r in population["train"]
        ]),
        minlength=5
    )

    assert counts.tolist() == [
        13836, 3289, 51322, 3521, 13559
    ]

    weights = (
        counts.sum() / (5*counts)
    ) ** CONFIG["class_weight_exponent"]

    weights /= weights.mean()

    weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=device
    )

    pretrain = None

    if args.model == "deep":

        pretrain = train_phase(
            model, args.model, args.seed,
            "pretrain", population,
            weights, device,
            folder / "pretrain",
            identity
        )

    joint = train_phase(
        model, args.model, args.seed,
        "joint", population,
        weights, device,
        folder / "joint",
        identity
    )

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    inference_parameters = sum(
        p.numel()
        for name, p in model.named_parameters()
        if not name.startswith("pretrain_head.")
    )

    summary = {
        "status": "FULL_TRAINING_COMPLETED",
        "fingerprint": identity,
        "model": args.model,
        "seed": args.seed,
        "total_parameters": parameters,
        "inference_parameters": inference_parameters,
        "best_epoch": joint["best_epoch"],
        "joint_epochs": joint["epochs_run"],
        "pretraining_epochs": (
            pretrain["epochs_run"]
            if pretrain else 0
        ),
        "training_seconds": (
            joint["training_seconds"]
            + (
                pretrain["training_seconds"]
                if pretrain else 0
            )
        ),
        "validation": joint["validation"],
        "checkpoint_sha256": sha(
            folder / "joint/best_validation_model.pt"
        ),
        "training_epochs_per_pass": 85527,
        "validation_epochs": 17187,
        "peak_gpu_mib":
            torch.cuda.max_memory_allocated()/1024**2,
        "boas_test_used": False,
        "external_data_used": False
    }

    atomic_json(summary_path, summary)

    print("\n=== FULL BENCHMARK TRAINING RESULT ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
