
"""BOAS EEG E06: gated and transition-supervised BiGRU."""

import argparse
import hashlib
import json
import random
import os
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from torch import nn

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    cohen_kappa_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]

BASE = ROOT / "outputs/second_paper"

FEATURE_ROOT = BASE / "boas_temporal_features_L1_v1"

CNN_ROOT = BASE / "boas_cnn_full_data_loss_L1_v1"

OUT = BASE / "boas_gated_bigru_L1_v1"

SEEDS = (42, 123, 2025, 7, 99)

CLASSES = [0, 1, 2, 3, 4]

STAGES = ["Wake", "N1", "N2", "N3", "REM"]

EXPECTED = {
    "train": (92, 85527),
    "validation": (19, 17187)
}

CONFIG = {
    "max_epochs": 35,
    "patience": 8,
    "min_delta": 0.001,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "gradient_clip": 5.0,
    "dropout": 0.15,
    "weight_exponent": 0.5,
    "n1_multiplier": 1.0,
    "sequence_policy": "index_and_onset_contiguous",
    "selection_metric": "macro_f1",
    "cnn_frozen": True,
    "gate_initial_value": 0.5,
    "transition_aux_weights": {
        "gated": 0.0,
        "transition": 0.1
    },
    "transition_target": "stage_change_from_previous_epoch",
    "control_script_sha256": "bb07bb532977f1b250b87151a29895b0cc5914d8475a1f79133c301367c77c1e"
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
    tmp = path.with_suffix(".json.partial")

    with tmp.open("w") as f:
        json.dump(obj, f, indent=2)

    os.replace(tmp, path)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    torch.use_deterministic_algorithms(
        True, warn_only=True
    )


class ResidualMLP(nn.Module):
    """Non-recurrent parameter-matched control."""

    def __init__(self):
        super().__init__()

        self.head = nn.Sequential(
            nn.Linear(128, 620),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(620, 5)
        )

    def forward(self, features, cnn_logits):
        return cnn_logits + self.head(features)


class ResidualBiGRU(nn.Module):
    """Bidirectional temporal residual correction."""

    def __init__(self):
        super().__init__()

        self.gru = nn.GRU(
            input_size=128,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 5)
        )

    def forward(self, features, cnn_logits):

        hidden, _ = self.gru(
            features.unsqueeze(0)
        )

        correction = self.head(
            hidden.squeeze(0)
        )

        return cnn_logits + correction


class GatedBiGRU(ResidualBiGRU):

    def __init__(self):
        super().__init__()

        self.transition_head = nn.Linear(128, 1)
        self.gate_head = nn.Linear(129, 1)

        # Begin with a neutral correction gate of 0.5.
        nn.init.zeros_(self.gate_head.weight)
        nn.init.zeros_(self.gate_head.bias)

    def forward_with_transition(self, features, cnn_logits):

        hidden, _ = self.gru(features.unsqueeze(0))
        hidden = hidden.squeeze(0)

        difference = torch.cat([
            torch.zeros_like(hidden[:1]),
            hidden[1:] - hidden[:-1]
        ], dim=0)

        transition_logits = (
            self.transition_head(difference).squeeze(-1)
        )

        # The first epoch has no preceding transition.
        transition_context = torch.cat([
            torch.zeros_like(transition_logits[:1]),
            transition_logits[1:]
        ])

        gate_input = torch.cat([
            hidden,
            transition_context.unsqueeze(-1)
        ], dim=-1)

        gate = torch.sigmoid(self.gate_head(gate_input))

        residual = self.head(hidden)

        output = cnn_logits + gate * residual

        return output, transition_logits, gate

    def forward(self, features, cnn_logits):
        output, _, _ = self.forward_with_transition(
            features, cnn_logits
        )
        return output




def metrics(y, pred):

    return {
        "accuracy": float(
            accuracy_score(y, pred)
        ),
        "macro_f1": float(
            f1_score(
                y, pred, labels=CLASSES,
                average="macro", zero_division=0
            )
        ),
        "weighted_f1": float(
            f1_score(
                y, pred, labels=CLASSES,
                average="weighted", zero_division=0
            )
        ),
        "cohen_kappa": float(
            cohen_kappa_score(y, pred, labels=CLASSES)
        ),
        "n1_f1": float(
            f1_score(
                y, pred, labels=[1],
                average="macro", zero_division=0
            )
        )
    }


def load_features(seed, device):

    croot = FEATURE_ROOT / "feature_cache" / f"seed_{seed}"

    complete = read_json(
        croot / "FEATURES_COMPLETED.json"
    )

    provenance = read_json(
        croot / "provenance.json"
    )

    geometry_path = (
        FEATURE_ROOT / "temporal_geometry.json"
    )

    geometry = read_json(geometry_path)

    cnn_folder = CNN_ROOT / f"seed_{seed}"

    cnn_summary = read_json(
        cnn_folder / "validation_summary.json"
    )

    cnn_hash = sha256(
        cnn_folder / "best_validation_model.pt"
    )

    assert complete["validation_metrics_verified"]
    assert complete["boas_test_used"] is False

    assert cnn_hash == complete["cnn_sha256"]
    assert cnn_hash == provenance["cnn_sha256"]
    assert cnn_hash == cnn_summary["checkpoint_sha256"]

    assert provenance["geometry_sha256"] == sha256(
        geometry_path
    )

    assert (
        provenance["split_sha256"]
        == geometry["split_sha256"]
        == cnn_summary["split_sha256"]
    )

    assert cnn_summary["loss_mode"] == "L1"

    datasets = {}
    manifest = []

    train_counts = np.zeros(5, dtype=np.int64)

    for part, (expected_recs, expected_epochs) in EXPECTED.items():

        records = [
            r for r in geometry["records"]
            if r["partition"] == part
        ]

        sequences = []
        total = 0

        for r in records:

            rec = r["recording"]

            path = croot / part / f"{rec}.npz"

            with np.load(path, allow_pickle=False) as z:

                f = z["features"]
                logits = z["logits"]
                y = z["y"].astype(np.int64)
                ix = z["original_indices"]
                onset = z["onset_seconds"]
                sid = z["segment_id"]

                assert str(
                    z["cnn_sha256"].item()
                ) == cnn_hash

            n = len(y)

            assert n > 0

            assert f.shape == (n, 128)
            assert logits.shape == (n, 5)

            assert f.dtype == np.float32
            assert logits.dtype == np.float32

            assert np.isfinite(f).all()
            assert np.isfinite(logits).all()

            assert np.isin(y, CLASSES).all()

            assert np.array_equal(y, r["labels"])
            assert np.array_equal(ix, r["original_indices"])
            assert np.array_equal(onset, r["onsets"])

            cuts = (
                (np.diff(ix) != 1)
                | (np.abs(np.diff(onset) - 30) > 0.25)
            )

            expected_sid = np.r_[
                0, np.cumsum(cuts)
            ]

            assert np.array_equal(
                sid, expected_sid
            )

            boundaries = np.r_[
                0,
                np.flatnonzero(cuts) + 1,
                n
            ]

            # Store the small feature arrays on GPU.
            ft = torch.from_numpy(f).to(device)

            lt = torch.from_numpy(logits).to(device)

            yt = torch.from_numpy(y).to(device)

            for start, stop in zip(
                boundaries[:-1],
                boundaries[1:]
            ):

                assert stop > start

                sequences.append((
                    ft[start:stop],
                    lt[start:stop],
                    yt[start:stop]
                ))

            total += n

            if part == "train":

                train_counts += np.bincount(
                    y, minlength=5
                )

            manifest.append({
                "recording": rec,
                "partition": part,
                "epochs": n,
                "sha256": sha256(path)
            })

        assert len(records) == expected_recs
        assert total == expected_epochs

        feature_manifest = read_json(
            croot / part / "feature_manifest.json"
        )

        assert len(sequences) == feature_manifest["sequences"]

        datasets[part] = sequences

        print(
            f"Seed {seed} | {part} | "
            f"{total} epochs | "
            f"{len(sequences)} continuous segments",
            flush=True
        )

    assert train_counts.tolist() == [
        13836, 3289, 51322, 3521, 13559
    ]

    return (
        datasets,
        train_counts,
        cnn_summary,
        manifest
    )


@torch.inference_mode()
def evaluate(model, sequences):

    if model is not None:
        model.eval()

    truths, predictions = [], []

    for features, logits, y in sequences:

        pred = (
            logits
            if model is None
            else model(features, logits)
        )

        truths.append(y)

        predictions.append(
            pred.argmax(dim=-1)
        )

    truth = torch.cat(truths).cpu().numpy()

    prediction = (
        torch.cat(predictions).cpu().numpy()
    )

    return metrics(truth, prediction), truth, prediction


def train(seed, mode, datasets, counts,
          cnn_summary, manifest, device):

    folder = OUT / mode / f"seed_{seed}"

    summary_path = folder / "validation_summary.json"

    checkpoint = folder / "best_validation_model.pt"

    if summary_path.exists():

        previous = read_json(summary_path)

        assert previous["seed"] == seed
        assert previous["model"] == mode

        assert previous["checkpoint_sha256"] == sha256(
            checkpoint
        )

        assert previous["cnn_sha256"] == (
            cnn_summary["checkpoint_sha256"]
        )

        assert previous["configuration"] == CONFIG

        assert previous["script_sha256"] == sha256(
            Path(__file__)
        )

        assert read_json(
            folder / "feature_manifest.json"
        ) == manifest

        print(
            f"{mode} seed {seed} already completed.",
            flush=True
        )

        return

    folder.mkdir(parents=True, exist_ok=False)

    save_json(
        folder / "feature_manifest.json",
        manifest
    )

    set_seed(seed)

    model = GatedBiGRU().to(device)

    aux_weight = CONFIG["transition_aux_weights"][mode]

    params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert params == 83336, params

    weights = np.sqrt(
        counts.sum() / (5 * counts)
    )

    weights /= weights.mean()

    weight_tensor = torch.tensor(
        weights,
        dtype=torch.float32,
        device=device
    )

    criterion = nn.CrossEntropyLoss(
        weight=weight_tensor
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"]
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=2,
            min_lr=1e-6
        )
    )

    generator = np.random.default_rng(seed)

    tr = datasets["train"]
    va = datasets["validation"]

    baseline, _, _ = evaluate(None, va)

    for key, value in baseline.items():

        assert abs(
            value - cnn_summary["validation"][key]
        ) <= 1e-4

    state = {
        "seed": seed,
        "model": mode,
        "trainable_parameters": params,
        "transition_aux_weight": aux_weight,
        "cnn_sha256": cnn_summary["checkpoint_sha256"],
        "split_sha256": cnn_summary["split_sha256"],
        "script_sha256": sha256(Path(__file__)),
        "configuration": CONFIG,
        "class_weights": weights.tolist(),
        "training_epochs": 85527,
        "validation_epochs": 17187,
        "cnn_validation": baseline,
        "boas_test_used": False
    }

    print(
        f"\nTRAIN {mode} | seed={seed} | "
        f"parameters={params} | device={device}",
        flush=True
    )

    best_score = -float("inf")
    best_epoch = 0
    wait = 0

    history = []

    for epoch in range(1, CONFIG["max_epochs"] + 1):

        model.train()

        numerator = 0.0
        denominator = 0.0
        seen = 0

        for index in generator.permutation(len(tr)):

            features, logits, y = tr[int(index)]

            optimizer.zero_grad(set_to_none=True)

            output, transition_logits, gate = (
                model.forward_with_transition(
                    features, logits
                )
            )

            assert output.shape == (len(y), 5)

            classification_loss = criterion(output, y)

            transition_loss = output.new_zeros(())

            if aux_weight > 0 and len(y) > 1:

                transition_target = (
                    y[1:] != y[:-1]
                ).float()

                transition_loss = (
                    torch.nn.functional
                    .binary_cross_entropy_with_logits(
                        transition_logits[1:],
                        transition_target
                    )
                )

            loss = (
                classification_loss
                + aux_weight * transition_loss
            )

            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite loss")

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                CONFIG["gradient_clip"]
            )

            optimizer.step()

            batch_weight = float(
                weight_tensor[y].sum().item()
            )

            numerator += loss.item() * batch_weight
            denominator += batch_weight

            seen += len(y)

        assert seen == 85527

        val, _, _ = evaluate(model, va)

        scheduler.step(val["macro_f1"])

        train_loss = numerator / denominator

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
            **val
        })

        pd.DataFrame(history).to_csv(
            folder / "training_history.csv",
            index=False
        )

        print(
            f"{mode} seed={seed} "
            f"epoch={epoch:02d} "
            f"loss={train_loss:.4f} "
            f"acc={val['accuracy']:.4f} "
            f"macro-F1={val['macro_f1']:.4f} "
            f"N1-F1={val['n1_f1']:.4f}",
            flush=True
        )

        if val["macro_f1"] > (
            best_score + CONFIG["min_delta"]
        ):

            best_score = val["macro_f1"]
            best_epoch = epoch
            wait = 0

            tmp = checkpoint.with_suffix(".pt.partial")

            torch.save({
                **state,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "validation": val
            }, tmp)

            os.replace(tmp, checkpoint)

        else:
            wait += 1

        if wait >= CONFIG["patience"]:

            print(
                f"Early stopping: {mode} "
                f"seed={seed} | best epoch={best_epoch}",
                flush=True
            )

            break

    payload = torch.load(
        checkpoint,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        payload["model_state_dict"],
        strict=True
    )

    val, truth, prediction = evaluate(model, va)

    for key in val:
        assert abs(
            val[key] - payload["validation"][key]
        ) <= 1e-4

    stage_f1 = f1_score(
        truth, prediction,
        labels=CLASSES,
        average=None,
        zero_division=0
    )

    cm = confusion_matrix(
        truth, prediction, labels=CLASSES
    )

    pd.DataFrame(
        cm,
        index=STAGES,
        columns=STAGES
    ).to_csv(folder / "confusion_matrix.csv")

    save_json(
        summary_path,
        {
            **state,
            "best_epoch": best_epoch,
            "epochs_run": len(history),
            "validation": val,
            "stage_f1": dict(
                zip(STAGES, stage_f1.tolist())
            ),
            "checkpoint_sha256": sha256(checkpoint),
            "finished_utc": datetime.now(
                timezone.utc
            ).isoformat()
        }
    )

    print(
        f"COMPLETE {mode} seed={seed} | "
        f"Macro-F1={val['macro_f1']:.6f}",
        flush=True
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed", type=int,
        choices=SEEDS, required=True
    )

    parser.add_argument(
        "--models", nargs="+",
        choices=["gated", "transition"],
        default=["gated", "transition"]
    )

    args = parser.parse_args()

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1

    device = torch.device("cuda:0")

    free, _ = torch.cuda.mem_get_info(0)

    if free < 2 * 1024**3:
        raise RuntimeError("Insufficient GPU memory")

    torch.set_num_threads(2)

    print(
        "GPU:", torch.cuda.get_device_name(0),
        "| Seed:", args.seed,
        flush=True
    )

    datasets, counts, cnn_summary, manifest = (
        load_features(args.seed, device)
    )

    # Verify both model interfaces before training.
    for cls, expected in [
        (GatedBiGRU, 83336)
    ]:

        model = cls().to(device)

        assert sum(
            p.numel() for p in model.parameters()
        ) == expected

        sample = torch.randn(
            5, 128, device=device
        )

        logits = torch.randn(
            5, 5, device=device
        )

        output = model(sample, logits)

        assert output.shape == (5, 5)
        assert torch.isfinite(output).all()

        output.sum().backward()

        assert all(
            p.grad is not None
            and torch.isfinite(p.grad).all()
            for p in model.parameters()
        )

        del model, sample, logits, output

    print("Architecture smoke tests passed.", flush=True)

    for mode in args.models:

        train(
            args.seed,
            mode,
            datasets,
            counts,
            cnn_summary,
            manifest,
            device
        )

        torch.cuda.empty_cache()

    print(
        f"Seed {args.seed}: all requested models complete.",
        flush=True
    )


if __name__ == "__main__":
    main()
