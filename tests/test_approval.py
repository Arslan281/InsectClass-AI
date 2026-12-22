"""Exercise the release policy and actual recovery in an isolated copy."""
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.approval import KEYS, MODELS, load_approved, qualifies, read
from src.descriptors import extended, compact, representations


class ReleaseTests(unittest.TestCase):
    def test_selection_policy(self):
        old = dict(accuracy=.6, f1=.5, tail=[.5]*5, minority=.5)
        better = dict(accuracy=.61, f1=.53, tail=[.52]*5, minority=.52)
        self.assertTrue(qualifies(better, old))
        for change in (dict(accuracy=.6), dict(f1=.499), dict(minority=.499),
                       dict(tail=[.44, .54, .54, .54, .54])):
            self.assertFalse(qualifies({**better, **change}, old))

    def test_descriptor_equivalence(self):
        x = np.random.default_rng(8).integers(0, 256, (4, 64, 64, 3), dtype=np.uint8)
        expected = compact(extended(x))
        self.assertEqual(expected.shape, (4, 1186))
        single = representations(x[:1].astype(np.float32)/255, {"compact", "original"})
        np.testing.assert_allclose(expected[:1], single["compact"], atol=1e-6)
        np.testing.assert_allclose(single["original"], expected[:1, :610], atol=1e-6)

    def test_independent_rollback(self):
        old = read(MODELS / "protected_v1/release.json")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("protected_v1", "classifiers_v2"):
                shutil.copytree(MODELS / folder, root / folder)
            approved = read(root / "classifiers_v2/approved.json")
            for failed in approved["metrics"]:
                filename = f"classifiers_v2/{failed}_final.keras"
                (root / filename).write_bytes(b"interrupted model")
                with self.assertLogs(level="ERROR"):
                    models, restored = load_approved(old["names"], root)
                self.assertEqual(set(models), set(KEYS))
                for key, model in models.items():
                    source = old if key == failed or key not in approved["metrics"] else approved
                    self.assertEqual(restored["metrics"][key]["sha256"], source["metrics"][key]["sha256"])
                    scores = model(np.zeros((1, *model.input_shape[1:]), np.float32), training=False)
                    self.assertAlmostEqual(float(np.sum(scores)), 1., places=5)
                shutil.copyfile(MODELS / filename, root / filename)
            (root / "classifiers_v2/approved.json").write_bytes(b"{")
            with self.assertLogs(level="ERROR"):
                _, restored = load_approved(old["names"], root)
            self.assertEqual(restored, old)
