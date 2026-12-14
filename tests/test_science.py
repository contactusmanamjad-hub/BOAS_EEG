"""Scientific unit tests using synthetic inputs and original model definitions."""

import ast
import json
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
IMPL = ROOT / "src/implementation/scripts"

torch.set_num_threads(2)


def load_definitions(filename, names, scope):
    """Load selected original definitions without executing training code."""
    path = IMPL / filename
    tree = ast.parse(path.read_text())

    nodes = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        and node.name in names
    ]

    found = {node.name for node in nodes}
    if found != set(names):
        raise RuntimeError(f"Missing definitions: {set(names) - found}")

    module = ast.Module(body=nodes, type_ignores=[])
    exec(compile(module, str(path), "exec"), scope)
    return scope


def load_constant(filename, name):
    tree = ast.parse((IMPL / filename).read_text())

    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(
                isinstance(t, ast.Name) and t.id == name
                for t in node.targets
            ):
                return ast.literal_eval(node.value)

        if isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == name:
                return ast.literal_eval(node.value)

    raise RuntimeError(f"Missing constant: {name}")


cnn_scope = load_definitions(
    "04c_cnn_loss_ablation.py",
    ["SupervisedEEGCNN"],
    {
        "torch": torch,
        "nn": nn,
        "POOL_KERNEL": load_constant(
            "04c_cnn_loss_ablation.py", "POOL_KERNEL"
        ),
    },
)

temporal_scope = load_definitions(
    "05c_train_temporal_controls.py",
    ["ResidualBiGRU", "ResidualMLP"],
    {"torch": torch, "nn": nn},
)

coral_scope = load_definitions(
    "12b_source_coral_calibration.py",
    ["symmetric", "matrix_root", "coral", "transform"],
    {
        "np": np,
        "torch": torch,
        "EIG_FLOOR": load_constant(
            "12b_source_coral_calibration.py", "EIG_FLOOR"
        ),
    },
)

CNN = cnn_scope["SupervisedEEGCNN"]
BiGRU = temporal_scope["ResidualBiGRU"]
MLP = temporal_scope["ResidualMLP"]

coral = coral_scope["coral"]
matrix_root = coral_scope["matrix_root"]
transform = coral_scope["transform"]


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


class ScientificTests(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)
        self.rng = np.random.default_rng(42)

    def test_cnn_geometry(self):
        model = CNN().eval()
        x = torch.randn(3, 6, 3840)

        with torch.no_grad():
            features = model.features(x)
            logits = model(x)

        self.assertEqual(tuple(features.shape), (3, 128, 1))
        self.assertEqual(tuple(logits.shape), (3, 5))
        self.assertTrue(torch.isfinite(logits).all())

    def test_cnn_pooling_protocol(self):
        model = CNN()
        pools = [
            m for m in model.modules()
            if isinstance(m, nn.MaxPool1d)
        ]

        self.assertEqual(len(pools), 2)

        for pool in pools:
            self.assertEqual(pool.kernel_size, 2)
            self.assertEqual(pool.stride, 2)

    def test_parameter_counts(self):
        cnn = parameter_count(CNN())
        bigru = parameter_count(BiGRU())
        mlp = parameter_count(MLP())

        self.assertEqual(cnn, 87909)
        self.assertEqual(bigru, 83077)
        self.assertEqual(cnn + bigru, 170986)
        self.assertEqual(mlp, 83085)

    def test_temporal_output_geometry(self):
        features = torch.randn(20, 128)
        logits = torch.randn(20, 5)

        for cls in (BiGRU, MLP):
            model = cls().eval()

            with torch.no_grad():
                output = model(features, logits)

            self.assertEqual(tuple(output.shape), (20, 5))
            self.assertTrue(torch.isfinite(output).all())

    def test_residual_identity(self):
        features = torch.randn(20, 128)
        logits = torch.randn(20, 5)

        for cls in (BiGRU, MLP):
            model = cls().eval()

            with torch.no_grad():
                for param in model.head.parameters():
                    param.zero_()

                output = model(features, logits)

            torch.testing.assert_close(output, logits)

    def test_coral_identity(self):
        identity = np.eye(6)

        np.testing.assert_allclose(
            coral(identity, identity),
            identity,
            atol=1e-10,
        )

    def test_full_covariance_alignment(self):
        s = self.rng.normal(size=(6, 6))
        t = self.rng.normal(size=(6, 6))

        cs = s @ s.T + np.eye(6)
        ct = t @ t.T + np.eye(6)

        a = coral(cs, ct)

        np.testing.assert_allclose(
            a @ ct @ a.T,
            cs,
            atol=1e-9,
            rtol=1e-9,
        )

    def test_partial_interpolation_formula(self):
        cs = np.diag([1., 2., 3., 4., 5., 6.])
        ct = np.eye(6)
        a = coral(cs, ct)
        identity = np.eye(6)

        for alpha in (0., 0.25, 0.5, 0.75, 1.):
            partial = (1 - alpha) * identity + alpha * a

            self.assertAlmostEqual(
                np.linalg.norm(partial - identity, ord="fro"),
                alpha * np.linalg.norm(a - identity, ord="fro"),
                places=10,
            )

    def test_eigenvalue_floor(self):
        floor = coral_scope["EIG_FLOOR"]
        self.assertEqual(floor, 1e-4)

        c = np.diag([0., 0., 1., 2., 3., 4.])

        inverse_root = matrix_root(c, inverse=True)

        self.assertTrue(np.isfinite(inverse_root).all())

        self.assertLessEqual(
            np.linalg.norm(inverse_root, ord=2),
            floor ** -0.5 + 1e-8,
        )

    def test_post_alignment_normalization(self):
        x = torch.randn(4, 6, 3840)
        matrix = np.diag([1., 2., 3., 4., 5., 6.])

        z = transform(x, matrix)

        self.assertEqual(tuple(z.shape), (4, 6, 3840))
        self.assertEqual(z.dtype, torch.float32)

        torch.testing.assert_close(
            z.mean(dim=-1),
            torch.zeros(4, 6),
            atol=1e-6,
            rtol=0,
        )

        torch.testing.assert_close(
            z.std(dim=-1, unbiased=False),
            torch.ones(4, 6),
            atol=1e-6,
            rtol=0,
        )

    def test_flat_signal_rejection(self):
        x = torch.zeros(2, 6, 3840)

        with self.assertRaises(AssertionError):
            transform(x, np.eye(6))


if __name__ == "__main__":
    unittest.main()
