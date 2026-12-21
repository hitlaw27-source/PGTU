import unittest
import json
from pathlib import Path
import torch
from train_pgtu import poly_lr
from dtsc import DisplacementTriggeredSnapshotCollection as DTSC, build_evaluation_subsets
from tests.test_policy import Toy
from afs import ema_update, snapshot


class UpdateRuleTests(unittest.TestCase):
    def test_poly(self):
        self.assertEqual(poly_lr(5e-6, 0, 38280), 5e-6)
        self.assertLess(poly_lr(5e-6, 1, 38280), 5e-6)
        self.assertAlmostEqual(poly_lr(2e-4, 19140, 38280), 2e-4 * 0.5**0.9, 14)

    def test_ema_fixed_target(self):
        teacher = Toy((1, 1, 1))
        target = snapshot(Toy((3, 3, 3)))
        for step in range(3191, 3291):
            ema_update(Toy((99, 99, 99)), teacher, step, 3190, target)
        self.assertAlmostEqual(teacher.head[0].item(), 3 - 2 * 0.996**100, 5)

    def test_displacement_trigger_and_reset(self):
        m = Toy((1, 1, 1))
        d = DTSC(m, [{0, 1}] * 366, 3190)
        d.calibrate(m, 2690)
        self.assertEqual(
            set(d.names["encoder"] + d.names["decoder"]),
            {n for n, p in m.named_parameters() if p.requires_grad},
        )
        d.scales = {"encoder": 1.0, "decoder": 1.0}
        d.begin_interval(m, 3190)
        d.plan_subsets(12, 16)
        m.backbone.weight.data.fill_(1.6)
        self.assertIsNone(d.update(m, 3191))
        m.head.data.fill_(1.8)
        self.assertEqual(d.update(m, 3192), "trigger")
        self.assertAlmostEqual(d.joint_displacement["joint"], (0.5 * (0.6**2 + 0.8**2)) ** 0.5, 6)
        d.begin_interval(m, 3192, advance=True)
        self.assertEqual(d.joint_displacement["joint"], 0.0)

    def test_voc_classes(self):
        h = json.loads(
            (Path(__file__).resolve().parents[1] / "tests/fixtures/voc366.json").read_text()
        )
        classes = [
            {i for i, n in enumerate(row) if n > 0 and i != 255} for row in h["pixel_counts"]
        ]
        d = DTSC(Toy(), classes, 3190)
        for k in range(100):
            d.split = None
            d.plan_subsets(271828 + 2 * k, 16)
            for side in ("a", "b"):
                self.assertEqual(d.split[side + "_classes"], list(range(21)))
            self.assertTrue(set(d.split["a"]).isdisjoint(d.split["b"]))
        fake = [{1}] * 80 + [{0}, {0}]
        split = build_evaluation_subsets(fake, [list(range(i, i + 16)) for i in range(0, 80, 16)])
        self.assertEqual(split["supplements_a"], [80])
        self.assertEqual(split["supplements_b"], [81])
