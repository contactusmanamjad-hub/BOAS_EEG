
"""E08: six-channel published architecture adaptations.

TinySleepNet and DeepSleepNet implementation pilots.
Not final benchmark results or exact reproductions.
"""

import argparse
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    cohen_kappa_score
)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/second_paper"

OUT = BASE / "published_benchmarks/pilot_v1"

GEOMETRY = (
    BASE / "boas_temporal_features_L1_v1"
    / "temporal_geometry.json"
)

CALIBRATION = (
    BASE / "boas_source_coral_calibration_v1"
    / "calibration_matrices.json"
)

FS = 128
CHANNELS = 6
SAMPLES = 3840

COMMITS = {
    "TinySleepNet":
        "70f45cff92ac0bf0a718e522bc27cca2c63ceff7",
    "DeepSleepNet":
        "eb72f9b27af54e6caa1f1bd89a285c58ebfe7779",
    "SleepDG":
        "01d209d4fda874933a277a88bccdca6e3835e884"
}

PILOT_STEPS = 64
BATCH_SEQUENCES = 4


def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            h.update(chunk)

    return h.hexdigest()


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


def verify_repositories():

    for name, expected in COMMITS.items():

        folder = ROOT / "external_models" / name

        commit = subprocess.check_output(
            ["git", "-C", str(folder),
             "rev-parse", "HEAD"],
            text=True
        ).strip()

        assert commit == expected, (name, commit)

        changes = subprocess.check_output(
            ["git", "-C", str(folder), "status",
             "--porcelain", "--untracked-files=no"],
            text=True
        ).strip()

        assert not changes, (
            name, "Tracked upstream files modified"
        )

        print(name, "| commit verified:", commit)


# TensorFlow-style SAME temporal padding.
def same_pad(x, kernel, stride, value=0.0):

    length = x.shape[-1]

    target = (length + stride - 1) // stride

    pad = max(
        (target - 1)*stride + kernel - length,
        0
    )

    return F.pad(
        x,
        (pad//2, pad-pad//2),
        value=value
    )


class SameConv(nn.Module):

    def __init__(
        self, cin, cout, kernel, stride=1,
        eps=1e-3, momentum=0.01
    ):

        super().__init__()

        self.kernel = kernel
        self.stride = stride

        self.conv = nn.Conv1d(
            cin, cout, kernel,
            stride=stride, bias=False
        )

        self.bn = nn.BatchNorm1d(
            cout, eps=eps, momentum=momentum
        )

        nn.init.kaiming_normal_(self.conv.weight)

    def forward(self, x):

        x = same_pad(
            x, self.kernel, self.stride
        )

        return F.relu(
            self.bn(self.conv(x))
        )


class SamePool(nn.Module):

    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):

        x = same_pad(
            x, self.size, self.size,
            value=float("-inf")
        )

        return F.max_pool1d(
            x, self.size, self.size
        )


class CNNBranch(nn.Module):

    def __init__(
        self, first_channels,
        first_kernel, first_stride,
        first_pool, later_kernel,
        last_pool, eps, momentum
    ):

        super().__init__()

        self.net = nn.Sequential(
            SameConv(
                CHANNELS, first_channels,
                first_kernel, first_stride,
                eps, momentum
            ),

            SamePool(first_pool),

            nn.Dropout(0.5),

            SameConv(
                first_channels, 128,
                later_kernel, 1, eps, momentum
            ),

            SameConv(
                128, 128, later_kernel,
                1, eps, momentum
            ),

            SameConv(
                128, 128, later_kernel,
                1, eps, momentum
            ),

            SamePool(last_pool)
        )

    def forward(self, x):

        # Flatten in temporal-major order.
        return self.net(x).transpose(
            1, 2
        ).contiguous().flatten(1)


class PeepholeLSTM(nn.Module):

    """LSTM with learned diagonal cell-state connections."""

    def __init__(self, input_size, hidden_size):

        super().__init__()

        self.hidden_size = hidden_size

        self.input_projection = nn.Linear(
            input_size, 4*hidden_size
        )

        self.recurrent_projection = nn.Linear(
            hidden_size, 4*hidden_size,
            bias=False
        )

        self.peep_input = nn.Parameter(
            torch.zeros(hidden_size)
        )

        self.peep_forget = nn.Parameter(
            torch.zeros(hidden_size)
        )

        self.peep_output = nn.Parameter(
            torch.zeros(hidden_size)
        )

        nn.init.zeros_(
            self.input_projection.bias
        )

    def forward(self, x):

        batch, length, _ = x.shape

        h = x.new_zeros(
            batch, self.hidden_size
        )

        c = torch.zeros_like(h)

        projected = self.input_projection(x)

        outputs = []

        for t in range(length):

            gates = (
                projected[:, t]
                + self.recurrent_projection(h)
            )

            i, j, f, o = gates.chunk(4, dim=-1)

            i = torch.sigmoid(
                i + c*self.peep_input
            )

            f = torch.sigmoid(
                f + c*self.peep_forget + 1.0
            )

            c = f*c + i*torch.tanh(j)

            o = torch.sigmoid(
                o + c*self.peep_output
            )

            h = o*torch.tanh(c)

            outputs.append(h)

        return torch.stack(outputs, dim=1)


class TinySleepNetAdapted(nn.Module):

    def __init__(self):

        super().__init__()

        self.encoder = CNNBranch(
            first_channels=128,
            first_kernel=FS//2,
            first_stride=FS//16,
            first_pool=8,
            later_kernel=8,
            last_pool=4,
            eps=1e-3,
            momentum=0.01
        )

        self.feature_dropout = nn.Dropout(0.5)

        with torch.no_grad():

            self.encoder.eval()

            dim = self.encoder(
                torch.zeros(2, CHANNELS, SAMPLES)
            ).shape[-1]

            self.encoder.train()

        self.feature_dim = dim

        self.lstm = PeepholeLSTM(
            dim, 128
        )

        self.output_dropout = nn.Dropout(0.5)

        self.classifier = nn.Linear(128, 5)

    def encode(self, x):

        return self.feature_dropout(
            self.encoder(x)
        )

    def classify(self, f):

        h = self.lstm(f)

        return self.classifier(
            self.output_dropout(h)
        )

    def forward(self, x):

        b, t, c, n = x.shape

        f = self.encode(
            x.reshape(b*t, c, n)
        ).reshape(b, t, -1)

        return self.classify(f)


class DeepSleepNetAdapted(nn.Module):

    def __init__(self):

        super().__init__()

        self.small = CNNBranch(
            first_channels=64,
            first_kernel=FS//2,
            first_stride=FS//16,
            first_pool=8,
            later_kernel=8,
            last_pool=4,
            eps=1e-5,
            momentum=0.001
        )

        self.large = CNNBranch(
            first_channels=64,
            first_kernel=FS*4,
            first_stride=FS//2,
            first_pool=4,
            later_kernel=6,
            last_pool=2,
            eps=1e-5,
            momentum=0.001
        )

        self.feature_dropout = nn.Dropout(0.5)

        with torch.no_grad():

            self.small.eval()
            self.large.eval()

            x = torch.zeros(2, CHANNELS, SAMPLES)

            dim = (
                self.small(x).shape[-1]
                + self.large(x).shape[-1]
            )

            self.small.train()
            self.large.train()

        self.feature_dim = dim

        self.pretrain_head = nn.Linear(dim, 5)

        self.forward_layers = nn.ModuleList([
            PeepholeLSTM(dim, 512),
            PeepholeLSTM(512, 512)
        ])

        self.backward_layers = nn.ModuleList([
            PeepholeLSTM(dim, 512),
            PeepholeLSTM(512, 512)
        ])

        self.shortcut = nn.Sequential(
            nn.Linear(dim, 1024, bias=False),
            nn.BatchNorm1d(
                1024,
                eps=1e-5,
                momentum=0.001
            ),
            nn.ReLU()
        )

        self.recurrent_dropout = nn.Dropout(0.5)

        self.classifier = nn.Linear(1024, 5)

    def encode(self, x):

        f = torch.cat([
            self.small(x),
            self.large(x)
        ], dim=-1)

        return self.feature_dropout(f)

    def pretrain(self, x):

        return self.pretrain_head(
            self.encode(x)
        )

    def classify(self, f):

        b, t, dim = f.shape

        forward = f

        for layer in self.forward_layers:

            forward = self.recurrent_dropout(
                layer(forward)
            )

        backward = torch.flip(f, dims=[1])

        for layer in self.backward_layers:

            backward = self.recurrent_dropout(
                layer(backward)
            )

        backward = torch.flip(
            backward, dims=[1]
        )

        h = torch.cat(
            [forward, backward], dim=-1
        )

        residual = self.shortcut(
            f.reshape(b*t, dim)
        ).reshape(b, t, 1024)

        h = self.recurrent_dropout(
            h + residual
        )

        return self.classifier(h)

    def forward(self, x):

        b, t, c, n = x.shape

        f = self.encode(
            x.reshape(b*t, c, n)
        ).reshape(b, t, -1)

        return self.classify(f)


def load_population():

    geometry = json.loads(
        GEOMETRY.read_text()
    )

    calibration = json.loads(
        CALIBRATION.read_text()
    )

    assert sha(GEOMETRY) == (
        calibration["geometry_sha256"]
    )

    assert geometry["split_sha256"] == (
        calibration["split_sha256"]
    )

    assert geometry["boas_test_used"] is False

    result = {
        "train": [],
        "validation": []
    }

    for r in geometry["records"]:

        part = r["partition"]

        assert part in result

        path = (
            ROOT / "data/processed/boas_epochs"
            / (r["recording"] + ".npz")
        )

        stat = path.stat()

        assert stat.st_size == r["source_bytes"]

        assert stat.st_mtime_ns == (
            r["source_mtime_ns"]
        )

        assert sha(
            ROOT / r["events_path"]
        ) == r["events_sha256"]

        with np.load(path, allow_pickle=False) as z:

            x = z["X"]
            y = z["y"].astype(np.int64)
            ix = z["original_indices"]

        assert x.shape == (
            len(y), CHANNELS, SAMPLES
        )

        assert x.dtype == np.float32
        assert np.isfinite(x).all()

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

        result[part].append({
            "recording": r["recording"],
            "pid": r["pid"],
            "x": x,
            "y": y,
            "ranges": list(zip(
                edges[:-1], edges[1:]
            ))
        })

    expected = {
        "train": (92, 85527),
        "validation": (19, 17187)
    }

    for part, recordings in result.items():

        count = sum(
            len(r["y"]) for r in recordings
        )

        assert (
            len(recordings), count
        ) == expected[part]

        print(
            part,
            "| recordings:", len(recordings),
            "| epochs:", count,
            flush=True
        )

    assert not {
        r["pid"] for r in result["train"]
    }.intersection({
        r["pid"] for r in result["validation"]
    })

    return result


def make_blocks(records, length):

    blocks = []

    for k, r in enumerate(records):

        for start, stop in r["ranges"]:

            for a in range(start, stop, length):

                b = min(a+length, stop)

                # Fixed-length blocks for the short pilot.
                if b-a == length:
                    blocks.append((k, a, b))

    return blocks


def pilot_train(
    model, records, device,
    length, rng, weights,
    pretraining=False
):

    blocks = make_blocks(records, length)

    assert len(blocks) >= (
        PILOT_STEPS*BATCH_SEQUENCES
    )

    order = rng.permutation(len(blocks))

    model.train()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-4
    )

    criterion = nn.CrossEntropyLoss(
        weight=weights
    )

    losses = []
    seen = 0

    started = time.perf_counter()

    for step in range(PILOT_STEPS):

        selected = order[
            step*BATCH_SEQUENCES:
            (step+1)*BATCH_SEQUENCES
        ]

        xx, yy = [], []

        for block in selected:

            k, a, b = blocks[block]

            xx.append(records[k]["x"][a:b])
            yy.append(records[k]["y"][a:b])

        x = torch.from_numpy(
            np.stack(xx)
        ).to(device)

        y = torch.from_numpy(
            np.stack(yy)
        ).to(device)

        optimizer.zero_grad(set_to_none=True)

        if pretraining:

            output = model.pretrain(
                x.reshape(-1, CHANNELS, SAMPLES)
            )

        else:

            output = model(x)

        output = output.reshape(-1, 5)

        assert output.shape == (
            y.numel(), 5
        )

        loss = criterion(
            output, y.reshape(-1)
        )

        assert torch.isfinite(loss).item()

        loss.backward()

        grad = nn.utils.clip_grad_norm_(
            model.parameters(), 5.0
        )

        assert torch.isfinite(grad).item()

        optimizer.step()

        losses.append(float(loss.item()))

        seen += y.numel()

        if (step+1) % 16 == 0:

            print(
                "PRETRAIN" if pretraining else "JOINT",
                f"| step={step+1}/{PILOT_STEPS}",
                f"| loss={losses[-1]:.5f}",
                flush=True
            )

    torch.cuda.synchronize()

    return {
        "steps": PILOT_STEPS,
        "epochs_seen": seen,
        "first_16_mean_loss":
            float(np.mean(losses[:16])),
        "last_16_mean_loss":
            float(np.mean(losses[-16:])),
        "seconds":
            time.perf_counter()-started
    }


@torch.inference_mode()
def evaluate(model, records, device):

    model.eval()

    truths, predictions = [], []

    for r in records:

        x, y = r["x"], r["y"]

        features = []

        for start in range(0, len(x), 32):

            xb = torch.from_numpy(
                x[start:start+32]
            ).to(device)

            features.append(
                model.encode(xb)
            )

        f = torch.cat(features)

        pred = np.full(
            len(y), -1, dtype=np.int64
        )

        for a, b in r["ranges"]:

            output = model.classify(
                f[a:b].unsqueeze(0)
            )

            assert output.shape == (
                1, b-a, 5
            )

            assert torch.isfinite(output).all()

            pred[a:b] = (
                output.argmax(-1)
                .squeeze(0).cpu().numpy()
            )

        assert np.isin(pred, range(5)).all()

        truths.append(y)
        predictions.append(pred)

    y = np.concatenate(truths)
    p = np.concatenate(predictions)

    assert len(y) == 17187

    stage_f1 = f1_score(
        y, p,
        labels=range(5),
        average=None,
        zero_division=0
    )

    return {
        "accuracy": float(
            accuracy_score(y, p)
        ),
        "macro_f1": float(stage_f1.mean()),
        "weighted_f1": float(f1_score(
            y, p, labels=range(5),
            average="weighted", zero_division=0
        )),
        "cohen_kappa": float(
            cohen_kappa_score(y, p)
        ),
        "stage_f1": dict(zip(
            ["Wake", "N1", "N2", "N3", "REM"],
            stage_f1.tolist()
        ))
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model", required=True,
        choices=["tiny", "deep"]
    )

    parser.add_argument(
        "--seed", required=True,
        type=int, choices=[7, 2025]
    )

    args = parser.parse_args()

    torch.set_num_threads(2)

    verify_repositories()

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1

    device = torch.device("cuda:0")

    free, _ = torch.cuda.mem_get_info(0)

    assert free >= 3*1024**3

    set_seed(args.seed)

    rng = np.random.default_rng(args.seed)

    folder = OUT / args.model / f"seed_{args.seed}"

    folder.mkdir(parents=True, exist_ok=True)

    result_path = folder / "pilot_result.json"

    if result_path.exists():

        result = json.loads(result_path.read_text())

        assert result["script_sha256"] == sha(__file__)
        assert result["geometry_sha256"] == sha(GEOMETRY)
        assert result["upstream_commits"] == COMMITS

        print("Pilot already completed.")
        print(json.dumps(result, indent=2))
        return

    model = (
        TinySleepNetAdapted()
        if args.model == "tiny"
        else DeepSleepNetAdapted()
    ).to(device)

    length = 20 if args.model == "tiny" else 25

    params = sum(
        p.numel() for p in model.parameters()
    )

    print("Model:", args.model)
    print("Seed:", args.seed)
    print("GPU:", torch.cuda.get_device_name(0))
    print("Feature dimension:", model.feature_dim)
    print("Parameters:", params)
    print("Sequence length:", length)

    # Synthetic forward/backward smoke test.
    model.train()

    test = torch.randn(
        2, 3, CHANNELS, SAMPLES,
        device=device
    )

    output = model(test)

    assert output.shape == (2, 3, 5)
    assert torch.isfinite(output).all()

    output.square().mean().backward()

    model.zero_grad(set_to_none=True)

    del test, output

    print("Forward/backward smoke test passed.")

    population = load_population()

    train = population["train"]

    counts = np.bincount(
        np.concatenate([
            r["y"] for r in train
        ]),
        minlength=5
    )

    assert counts.tolist() == [
        13836, 3289, 51322, 3521, 13559
    ]

    weights = np.sqrt(
        counts.sum()/(5*counts)
    )

    weights /= weights.mean()

    weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=device
    )

    history = {}

    if args.model == "deep":

        history["pretraining"] = pilot_train(
            model, train, device,
            length, rng, weights,
            pretraining=True
        )

    history["joint_training"] = pilot_train(
        model, train, device,
        length, rng, weights
    )

    validation = evaluate(
        model,
        population["validation"],
        device
    )

    result = {
        "status": "PILOT_ONLY_NOT_FINAL_BENCHMARK",
        "model": args.model,
        "seed": args.seed,
        "parameters_including_pretrain_head": params,
        "feature_dimension": model.feature_dim,
        "sequence_length": length,
        "training": history,
        "validation": validation,
        "peak_allocated_gpu_mib":
            torch.cuda.max_memory_allocated()/1024**2,
        "script_sha256": sha(__file__),
        "geometry_sha256": sha(GEOMETRY),
        "upstream_commits": COMMITS,
        "boas_test_used": False,
        "external_data_used": False,
        "adaptations": [
            "PyTorch implementation",
            "Six EEG input channels",
            "128 Hz input",
            "Sampling-rate-scaled first convolution",
            "Moderate inverse-frequency class weighting",
            "Pilot uses fixed-length blocks",
            "Pilot resets recurrent state between blocks",
            "Validation uses complete contiguous segments",
            "Original augmentation not implemented in pilot"
        ]
    }

    with result_path.open("x") as f:

        json.dump(result, f, indent=2)

    print("\n=== PILOT RESULT ===")

    print(json.dumps(result, indent=2))

    print("PILOT COMPLETED.", flush=True)


if __name__ == "__main__":
    main()
