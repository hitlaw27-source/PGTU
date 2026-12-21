"""CPU mechanism tests of decisions, real pixel CE, EMA and checkpoint continuation."""

from copy import deepcopy
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import torch
from torch import nn
import torch.nn.functional as F
from anchor_fusion import equal_weight_subsets, fuse_anchors
from afs import AnchorFusionSelection, ema_update, snapshot, EMA_ALPHA
from dtsc import DisplacementTriggeredSnapshotCollection, PhaseSampler, build_evaluation_subsets


class Toy(nn.Module):
    def __init__(self, value=(0.0, 0.0, 0.0)):
        super().__init__()
        self.backbone = nn.Linear(1, 1, bias=False)
        self.head = nn.Parameter(torch.tensor(value, dtype=torch.float32))
        self.frozen = nn.Parameter(
            torch.tensor(value, dtype=torch.float32) + 7, requires_grad=False
        )
        with torch.no_grad():
            self.backbone.weight.fill_(1.0)

    def forward(self, x):
        return x


def entry(value, step):
    return {"id": f"step_{step:06d}", "step": step, "state": snapshot(Toy(value))}


def key(state):
    return tuple(round(float(v), 6) for v in state["head"])


class Fixture(AnchorFusionSelection):
    def __init__(self, folder):
        super().__init__(Toy((0.0, 0.0, 0.0, 0.0)), [], "", folder)
        self.anchors = [
            entry((1, 0, 0, 0), 1),
            entry((0, 1, 0, 0), 2),
            entry((0, 0, 1, 0), 3),
            entry((0, 0, 0, 1), 4),
        ]
        self.pending = [entry((0, 0, 0, 2), 5)]
        self.seed_target(Toy((-1, -1, -1, -1)), 4)
        self.calls = []
        self.losses_a = {
            (1.0, 0.0, 0.0, 0.0): 1.0,
            (0.0, 1.0, 0.0, 0.0): 2.0,
            (0.0, 0.0, 1.0, 0.0): 3.0,
            (0.0, 0.0, 0.0, 1.0): 4.0,
            (0.0, 0.0, 0.0, 2.0): 0.5,
            (-1.0, -1.0, -1.0, -1.0): 1.0,
        }
        self.losses_b = {(-1.0, -1.0, -1.0, -1.0): 1.0}
        self.searches = 0

    @property
    def temporary(self):
        return [self.anchors[0], self.anchors[1], self.anchors[2], self.pending[0]]

    def candidate(self, weights, a, b):
        state = fuse_anchors(self.temporary, self.names, weights)
        self.losses_a[key(state)], self.losses_b[key(state)] = a, b
        return state

    def score(self, state, indices):
        self.calls.append((tuple(indices), key(state)))
        return (self.losses_a if indices == [0] else self.losses_b).get(key(state), 10.0)

    def evaluate_fusions(self, anchors, indices):
        self.searches += 1
        return super().evaluate_fusions(anchors, indices)

    def screening(self):
        return self.refresh({"a": [0], "b": [1], "pool": []}, 55, 0, [], {})


class SegToy(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.tensor([1.0, -1.0]))
        self.mode_checks = []

    def forward(self, x):
        self.mode_checks.append((self.training, torch.is_grad_enabled()))
        return self.logits.view(1, 2, 1, 1).expand(x.shape[0], 2, x.shape[2], x.shape[3])


class PolicyTests(unittest.TestCase):
    def test_fusion_subsets(self):
        from itertools import combinations

        points = {tuple(row) for row in equal_weight_subsets()}
        expected = {
            tuple(1.0 / n if i in group else 0.0 for i in range(4))
            for n in (2, 3, 4)
            for group in combinations(range(4), n)
        }
        self.assertEqual(points, expected)
        self.assertEqual(len(points), 11)
        self.assertEqual(
            [sum(sum(x > 0 for x in w) == n for w in points) for n in (1, 2, 3, 4)], [0, 6, 4, 1]
        )
        self.assertTrue(all(set(permutations(w)) <= points for w in points))

    def test_candidate_ranking(self):
        with tempfile.TemporaryDirectory() as folder:
            b = Fixture(folder)
            b.candidate((0.5, 0.0, 0.0, 0.5), 0.1, 1.2)
            b.candidate((0.0, 0.5, 0.0, 0.5), 0.2, 0.8)
            expected = b.candidate((0.0, 0.0, 0.5, 0.5), 0.3, 0.7)
            b.candidate((0.25, 0.25, 0.25, 0.25), 0.4, 0.1)  # fourth place must never see B
            event = b.screening()
            self.assertEqual(b.searches, 1)
            self.assertEqual(len(event["new_search"]["trace"]), 11)
            self.assertIsNone(event["old_search"])
            self.assertEqual(event["old_loss_a"], 1.0)
            self.assertEqual(event["advanced_count"], 3)
            self.assertEqual(event["winner"]["rank_a"], 3)
            self.assertEqual(event["winner"]["loss_b"], 0.7)
            self.assertEqual([e["step"] for e in b.anchors], [1, 2, 3, 5])
            self.assertEqual(sum(subset == (1,) for subset, _ in b.calls), 4)
            for name in b.names:
                self.assertTrue(torch.equal(b.target_state[name], expected[name]))

    def test_rejected_update(self):
        with tempfile.TemporaryDirectory() as folder:
            b = Fixture(folder)
            b.candidate((0.5, 0.0, 0.0, 0.5), 0.1, 1.1)
            b.candidate((0.0, 0.5, 0.0, 0.5), 0.2, 1.0)  # equality is rejected
            before = b.state_dict()
            event = b.screening()
            self.assertFalse(event["accepted"])
            self.assertEqual(b.target, before["target"])
            self.assertEqual([e["id"] for e in b.anchors], [e["id"] for e in before["anchors"]])
            for name in b.names:
                self.assertTrue(torch.equal(b.target_state[name], before["target_state"][name]))
            self.assertEqual(event["advanced_count"], 2)

    def test_screening_threshold(self):
        with tempfile.TemporaryDirectory() as folder:
            b = Fixture(folder)
            b.candidate((0.5, 0.0, 0.0, 0.5), 0.9, 0.9)
            b.candidate((0.0, 0.5, 0.0, 0.5), 1.0, 0.1)
            event = b.screening()
            self.assertEqual(event["advanced_count"], 1)
            self.assertEqual(sum(subset == (1,) for subset, _ in b.calls), 2)
            self.assertTrue(event["accepted"])

    def test_rejected_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            b = Fixture(folder)
            b.losses_a[(0.0, 0.0, 0.0, 2.0)] = 4.0
            event = b.screening()
            self.assertFalse(event["snapshot_passed"])
            self.assertEqual(b.searches, 0)
            self.assertIsNone(event["old_loss_a"])
            self.assertEqual(len(b.calls), 5)
            self.assertNotIn(((0,), (-1.0, -1.0, -1.0, -1.0)), b.calls)
            self.assertFalse(any(subset == (1,) for subset, _ in b.calls))

    def test_reserve_anchor(self):
        with tempfile.TemporaryDirectory() as folder:
            b = Fixture(folder)
            b.candidate((0.5, 0.5, 0.0, 0.0), 0.1, 0.1)
            event = b.screening()
            self.assertTrue(event["accepted"])
            self.assertFalse(event["new_member_active"])
            self.assertEqual([e["step"] for e in b.anchors], [1, 2, 3, 5])
            self.assertEqual(b.target["size"], 2)

    def test_frozen_parameters(self):
        anchors = [
            entry((1, 2, 3), 1),
            entry((4, 5, 6), 2),
            entry((7, 8, 9), 3),
            entry((10, 11, 12), 4),
        ]
        names = list(anchors[0]["state"])
        fused = fuse_anchors(anchors, names, (1 / 3, 1 / 3, 0.0, 1 / 3))
        self.assertTrue(torch.allclose(fused["frozen"], fused["head"] + 7))
        self.assertTrue(all(not v.requires_grad for v in fused.values()))
        self.assertTrue(torch.equal(anchors[0]["state"]["head"], torch.tensor([1.0, 2.0, 3.0])))

    def test_valid_pixel_loss(self):
        with tempfile.TemporaryDirectory() as folder:
            model = SegToy()
            b = AnchorFusionSelection(model, ["image0 mask0", "image1 mask1"], "", folder)
            masks = [torch.tensor([[[0, 255], [255, 255]]]), torch.tensor([[[1, 1], [1, 255]]])]
            for index, mask in enumerate(masks):
                b.cache[index] = (torch.zeros(1, 3, 14, 14), mask, (2, 2))
            observed = b.score(snapshot(model), [0, 1])
            expected = (
                F.cross_entropy(model.logits.view(1, 2), torch.tensor([0]), reduction="sum")
                + 3 * F.cross_entropy(model.logits.view(1, 2), torch.tensor([1]), reduction="sum")
            ) / 4
            self.assertAlmostEqual(observed, expected.item(), places=6)
            self.assertTrue(all(mode == (False, False) for mode in b.scorer.mode_checks))
            self.assertIsNone(model.logits.grad)

    def test_ema_schedule(self):
        student, teacher = Toy((2, 2, 2)), Toy((0, 0, 0))
        self.assertEqual(ema_update(student, teacher, 1, 3190, None), 0.0)
        self.assertEqual(ema_update(student, teacher, 249, 3190, None), 1 - 1 / 249)
        self.assertEqual(ema_update(student, teacher, 250, 3190, None), 0.996)
        teacher.head.data.zero_()
        source = snapshot(Toy((10, 10, 10)))
        self.assertEqual(ema_update(student, teacher, 3191, 3190, source), EMA_ALPHA)
        self.assertTrue(torch.allclose(teacher.head, torch.tensor([0.04, 0.04, 0.04])))
        student.register_buffer("running", torch.tensor(10.0))
        teacher.register_buffer("running", torch.tensor(0.0))
        ema_update(student, teacher, 3192, 3190, source)
        self.assertAlmostEqual(teacher.running.item(), 0.04, places=6)

    def test_subset_coverage(self):
        classes = [{1} for _ in range(366)]
        classes[80] = classes[81] = set(range(2, 21))
        labeled_batches = [list(range(16 * k, 16 * (k + 1))) for k in range(5)]
        subset = build_evaluation_subsets(classes, labeled_batches)
        self.assertEqual(subset["a_base"], list(range(32)))
        self.assertEqual(subset["b_base"], list(range(32, 80)))
        self.assertEqual(subset["supplements_a"], [80])
        self.assertEqual(subset["supplements_b"], [81])
        self.assertFalse(set(subset["a"]) & set(subset["b"]))
        self.assertEqual(subset["a_classes"], list(range(1, 21)))
        self.assertEqual(subset["b_classes"], list(range(1, 21)))
        self.assertEqual(subset["pool"], list(range(366)))

    def test_trigger_without_preplanned_subsets(self):
        model = Toy((1, 1, 1))
        classes = [set(range(1, 21)) for _ in range(366)]
        e = DisplacementTriggeredSnapshotCollection(
            model, classes, 3190, 50, calibration_windows=10
        )
        optimizer = SimpleNamespace(state={p: {} for p in model.parameters() if p.requires_grad})
        for step in range(2690, 3191, 50):
            with torch.no_grad():
                model.backbone.weight.fill_(1 + step * 0.0001)
                model.head.fill_(1 + step * 0.01)
            e.calibrate(model, step)
        for group in e.names:
            values = sorted(x[group] for x in e.calibration)
            self.assertEqual(e.scales[group], (values[4] + values[5]) / 2)
        e.begin_interval(model, 3190)
        with torch.no_grad():
            for group, names in e.names.items():
                for name in names:
                    # Each block has one parameter tensor; normalize its vector direction.
                    ref = e.reference[name]
                    movement = torch.ones_like(ref)
                    movement /= movement.double().norm().to(movement.dtype)
                    dict(model.named_parameters())[name].copy_(
                        ref + 2 * e.norms[group] * e.scales[group] * movement
                    )
        for k in range(5):
            e.observe(list(range(k * 16, (k + 1) * 16)))
            self.assertEqual(e.update(model, 3191 + k), "trigger" if k == 4 else None)
        self.assertGreater(e.joint_displacement["joint"], 1.0)

    def test_anchor_initialization(self):
        with tempfile.TemporaryDirectory() as folder:
            classes = [{1} for _ in range(366)]
            classes[48] = set(range(2, 21))
            b = AnchorFusionSelection(
                Toy(), [f"image{i} mask{i}" for i in range(366)], "", folder, classes=classes
            )
            b.observe_initialization(list(range(16)), 2553)
            b.observe_initialization(list(range(16, 32)), 2554)
            restored = AnchorFusionSelection(Toy(), b.ids, "", folder, classes=classes)
            restored.load_state_dict(b.state_dict())
            for obj in (b, restored):
                obj.observe_initialization(list(range(32, 48)), 2555)
                obj.warm = [entry((float(i), 0, 0), 3010 + 20 * i) for i in range(10)]
                obj.score = lambda state, indices: (state["head"][0].item() - 10) ** 2
                obj.seed_target(Toy(), 3190)
                result = obj.initialize(3250)
                self.assertEqual(result["snapshot_steps"], list(range(3010, 3191, 20)))
                self.assertEqual(
                    result["top4"], ["step_003190", "step_003170", "step_003150", "step_003130"]
                )
                self.assertEqual(result["subset"]["capture_steps"], [2553, 2554, 2555])
                self.assertEqual(result["subset"]["indices"], list(range(49)))
                self.assertEqual(len(result["search"]["trace"]), 11)
                self.assertEqual(len(obj.anchors), 4)
                self.assertEqual(obj.warm, [])
            self.assertEqual(b.initialization, restored.initialization)

    def test_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            b = Fixture(folder + "/first")
            b.candidate((0.5, 0.0, 0.0, 0.5), 0.1, 0.2)
            saved = b.state_dict()
            restored = Fixture(folder + "/restored")
            restored.losses_a, restored.losses_b = deepcopy(b.losses_a), deepcopy(b.losses_b)
            restored.load_state_dict(saved)
            self.assertEqual(b.screening(), restored.screening())
            for name in b.names:
                self.assertTrue(torch.equal(b.target_state[name], restored.target_state[name]))
        order = list(PhaseSampler(366, 366 * 2, 17))
        self.assertEqual(len(set(order[:80])), 80)
        self.assertEqual(order[80:], list(PhaseSampler(366, 366 * 2, 17))[80:])

    def test_four_anchor_fusion(self):
        with tempfile.TemporaryDirectory() as folder:
            b = Fixture(folder)
            expected = b.candidate((0.25, 0.25, 0.25, 0.25), 0.1, 0.2)
            event = b.screening()
            self.assertTrue(event["accepted"])
            self.assertEqual(event["winner"]["size"], 4)
            self.assertEqual(event["target"]["weights"], [0.25] * 4)
            self.assertEqual([e["step"] for e in b.anchors], [1, 2, 3, 5])
            for name in b.names:
                self.assertTrue(torch.equal(b.target_state[name], expected[name]))

    def test_equal_weights(self):
        members = [entry((float(i),) * 3, i + 1) for i in (0, 3, 6, 9)]
        names = list(members[0]["state"])
        for weights, expected in [
            ((0.5, 0.0, 0.0, 0.5), 4.5),
            ((1 / 3, 1 / 3, 0.0, 1 / 3), 4.0),
            ((0.25,) * 4, 4.5),
        ]:
            result = fuse_anchors(members, names, weights)
            self.assertTrue(torch.equal(result["head"], torch.full((3,), expected)))
            self.assertTrue(torch.equal(result["frozen"], torch.full((3,), expected + 7)))

    def test_invalid_anchor_count(self):
        with tempfile.TemporaryDirectory() as folder:
            b = Fixture(folder)
            state = b.state_dict()
            state["anchors"] = state["anchors"][:3]
            with self.assertRaisesRegex(RuntimeError, "capacity"):
                b.load_state_dict(state)

    def test_trigger_with_preplanned_subsets(self):
        import json

        root = Path(__file__).resolve().parents[1]
        data = json.loads((root / "tests/fixtures/voc366.json").read_text())
        self.assertEqual(
            data["ids"], (root / "splits/pascal/366/labeled.txt").read_text().splitlines()
        )
        classes = [{i for i in range(1, 21) if row[i]} for row in data["pixel_counts"]]
        model = Toy((1, 1, 1))
        dtsc = DisplacementTriggeredSnapshotCollection(model, classes, 3190)
        self.assertEqual(dtsc.delta, 0.7)
        self.assertEqual(EMA_ALPHA, 0.996)
        dtsc.names = {"encoder": ["backbone.weight"], "decoder": ["head"]}
        dtsc.scales = {"encoder": 1.0, "decoder": 1.0}
        for k in range(100):
            dtsc.begin_interval(model, 3190 + k)
            seed = 271828 + 2 * k
            dtsc.plan_subsets(seed, 16)
            split = dtsc.split
            order = list(PhaseSampler(366, 80, seed))
            self.assertEqual(split["a_base"], order[:32])
            self.assertEqual(split["b_base"], order[32:])
            self.assertFalse(set(split["a"]) & set(split["b"]))
            for side in ("a", "b"):
                self.assertEqual(split[side + "_classes"], list(range(1, 21)))
        model.head.data.fill_(3.0)
        self.assertEqual(dtsc.update(model, 3290), "trigger")

    def test_missing_classes(self):
        split = build_evaluation_subsets(
            [{1}] * 80 + [{2}], [list(range(i, i + 16)) for i in range(0, 80, 16)]
        )
        self.assertEqual(split["supplements_a"], [80])
        self.assertEqual(split["supplements_b"], [])


if __name__ == "__main__":
    unittest.main()
