"""Check the public launcher and dataset-specific training assumptions."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from afs import AnchorFusionSelection
from dtsc import DisplacementTriggeredSnapshotCollection
from run import CONFIGS, ROOT, histogram, inspect_split
from tests.test_policy import Toy


class ConfigTests(unittest.TestCase):
    def test_all_splits(self):
        expected = {
            "voc_92": 39300,
            "voc_183": 38940,
            "voc_366": 38280,
            "voc_732": 36900,
            "voc_1464": 34140,
            "cityscapes_186": 62640,
            "cityscapes_372": 58500,
            "cityscapes_744": 50040,
            "cityscapes_1488": 33300,
        }
        self.assertEqual(set(CONFIGS), set(expected))
        readme = (ROOT / "README.md").read_text(encoding="utf8")
        pools = {}
        for key, updates in expected.items():
            with self.subTest(key=key), contextlib.redirect_stdout(io.StringIO()):
                cfg, _, labeled, unlabeled, _ = inspect_split(key)
                ds = cfg["dataset"]
                pool = {line.split()[0] for line in labeled + unlabeled}
                self.assertEqual(pool, pools.setdefault(ds, pool))
                self.assertIn("python run.py " + key, readme)
                batch = cfg["batch_size"]
                self.assertEqual(len(unlabeled) // batch * cfg["epochs"], updates)
                self.assertEqual(cfg["nclass"], 19 if ds == "cityscapes" else 21)
                classes = [set(range(cfg["nclass"])) for _ in labeled]
                dtsc = DisplacementTriggeredSnapshotCollection(
                    Toy(), classes, 5 * (len(unlabeled) // batch)
                )
                dtsc.plan_subsets(271828, batch)
                self.assertEqual(len(dtsc.split["a_base"]), 2 * batch)
                self.assertEqual(len(dtsc.split["b_base"]), 3 * batch)
                self.assertFalse(set(dtsc.split["a"]) & set(dtsc.split["b"]))

    def test_cityscapes_road_is_required(self):
        classes = [set(range(1, 19)) for _ in range(24)] + [{0}]
        afs = AnchorFusionSelection(
            Toy(), list(range(25)), "", "", classes=classes, dataset="cityscapes"
        )
        for i in range(3):
            afs.observe_initialization(range(8 * i, 8 * i + 8), i + 1)
        self.assertEqual(afs.initialization_set["supplements"], [24])

    def test_mask_ids_and_ignore_index(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mask = root / "mask.png"
            Image.fromarray(np.array([[0, 1], [1, 255]], dtype=np.uint8)).save(mask)
            self.assertEqual(histogram(root, ["image.jpg mask.png"], 2)["pixel_counts"], [[1, 2]])
            with self.assertRaises(ValueError):
                histogram(root, ["image.jpg mask.png"], 1)


class LauncherTests(unittest.TestCase):
    def test_checkpoint_protection(self):
        import run
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "runs/voc_366/seed_0"
            out.mkdir(parents=True)
            (out / "latest.pth").write_bytes(b"checkpoint")
            stats = out / "histograms.json"
            stats.write_bytes(b"preserve")
            config = {"data_root": "data", "nclass": 21}
            with patch.object(run, "ROOT", root), patch.object(
                run, "inspect_split", return_value=(config, root, [], [], [])
            ), patch.object(run, "histogram", return_value={}), contextlib.redirect_stderr(
                io.StringIO()
            ):
                for flags in ([], ["--prepare-only"]):
                    with patch("sys.argv", ["run.py", "voc_366", *flags]), self.assertRaises(
                        SystemExit
                    ) as err:
                        run.main()
                    self.assertEqual(err.exception.code, 2)
                    self.assertEqual(stats.read_bytes(), b"preserve")
