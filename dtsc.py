"""DTSC (Sec. 3.2) and labeled sampling for AFS (Secs. 3.3.1 and 4.1)."""

A_BATCHES, B_BATCHES = 2, 3
ROUND_BATCHES = A_BATCHES + B_BATCHES
from copy import deepcopy
import random
import statistics

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Sampler


class PhaseSampler(Sampler):
    """Lazy finite budget; private RNG replay reconstructs prefetched order."""

    def __init__(self, n, draws, seed, rank=0, world=1):
        if draws % world or n <= 0:
            raise ValueError("Invalid global draw budget")
        self.n, self.draws, self.seed, self.rank, self.world = n, draws, seed, rank, world

    def __iter__(self):
        rng = random.Random(self.seed)
        generated = 0
        while generated < self.draws:
            order = list(range(self.n))
            rng.shuffle(order)
            for i in order:
                if generated == self.draws:
                    return
                if generated % self.world == self.rank:
                    yield i
                generated += 1

    def __len__(self):
        return self.draws // self.world


def supplement_minimum(classes, base, excluded, *, include_background=False):
    """Minimum cover of available missing classes. Class zero is background only on VOC."""
    represented = set().union(*(classes[i] for i in base))
    available = set().union(*classes) - {255}
    if not include_background:
        available.discard(0)
    missing = sorted(available - represented)
    if not missing:
        return []
    bit = {c: 1 << j for j, c in enumerate(missing)}
    forbidden = set(base) | set(excluded)
    signatures = {}
    for i, present in enumerate(classes):
        if i in forbidden:
            continue
        signature = sum(bit[c] for c in present if c in bit)
        if signature:
            signatures.setdefault(signature, i)
    target = (1 << len(missing)) - 1
    union = 0
    for mask in signatures:
        union |= mask
    target = union  # Cover all available classes without borrowing from the other subset.
    # A strict subset cannot be more useful than a covering superset at equal cost.
    masks = [
        m for m in signatures if not any(m != other and m | other == other for other in signatures)
    ]
    dp = {0: ()}
    for mask in sorted(masks, key=lambda m: signatures[m]):
        i = signatures[mask]
        for covered, indices in list(dp.items()):
            new = covered | mask
            candidate = indices + (i,)
            old = dp.get(new)
            if old is None or (len(candidate), candidate) < (len(old), old):
                dp[new] = candidate
    return sorted(dp[target])


def build_evaluation_subsets(classes, labeled_batches):
    """Use two batches for A and three for B, then supplement disjointly."""
    if len(labeled_batches) != ROUND_BATCHES:
        raise RuntimeError("Five actual global labeled batches are required")
    a_base = [i for batch in labeled_batches[:A_BATCHES] for i in batch]
    b_base = [i for batch in labeled_batches[A_BATCHES:] for i in batch]
    if len(set(a_base + b_base)) != len(a_base + b_base):
        raise RuntimeError("The five labeled batches must have distinct image IDs")
    a_extra = supplement_minimum(classes, a_base, b_base, include_background=True)
    a = sorted(a_base + a_extra)
    b_extra = supplement_minimum(classes, b_base, a, include_background=True)
    b = sorted(b_base + b_extra)
    a_classes = sorted(set().union(*(classes[i] for i in a)))
    b_classes = sorted(set().union(*(classes[i] for i in b)))
    if set(a) & set(b):
        raise RuntimeError("A and B must be disjoint")
    return {
        "a": a,
        "b": b,
        "pool": list(range(len(classes))),
        "a_base": a_base,
        "b_base": b_base,
        "supplements_a": a_extra,
        "supplements_b": b_extra,
        "labeled_batches": deepcopy(labeled_batches),
        "a_classes": a_classes,
        "b_classes": b_classes,
        "evaluation_images_remain_supervised": True,
    }


class DisplacementTriggeredSnapshotCollection:
    def __init__(
        self,
        model,
        classes,
        warmup,
        calibration_interval=50,
        delta=0.7,
        rank=0,
        world=1,
        scale_factor=1.0,
        calibration_windows=10,
    ):
        if (
            not isinstance(calibration_windows, int)
            or calibration_windows <= 0
            or calibration_interval <= 0
        ):
            raise ValueError("Positive window count and interval required")
        self.calibration_windows = calibration_windows
        if warmup <= calibration_windows * calibration_interval:
            raise ValueError("Calibration must begin after at least one optimizer update")
        self.device = next(model.parameters()).device
        self.classes, self.warmup, self.interval, self.delta = (
            classes,
            warmup,
            calibration_interval,
            delta,
        )
        self.rank, self.world = rank, world
        if not 0 < scale_factor <= 1:
            raise ValueError("Distance scale factor must be in (0, 1]")
        self.scale_factor = scale_factor
        self.raw_scales = None
        self.names = {"encoder": [], "decoder": []}
        self.scales = None
        self.calibration = []
        self.cal_reference, self.reference = {}, {}
        self.cal_norms, self.norms = {}, {}
        self.cal_start = None
        self.cycle, self.start_step, self.progress = 0, warmup, 0
        self.phase, self.phase_start, self.phase_progress = 0, warmup, 0
        self.labeled_batches, self.split, self.subset_step = [], None, None
        self.counts, self.subset_counts = [0] * len(classes), [0] * len(classes)
        self.joint_displacement = {"joint": 0.0, "encoder": 0.0, "decoder": 0.0}

    def parameter_copy(self, model):
        params = dict(model.named_parameters())
        return {n: params[n].detach().clone() for group in self.names.values() for n in group}

    def block_norms(self, state):
        return {
            g: torch.stack([state[n].double().square().sum() for n in names]).sum().sqrt().item()
            for g, names in self.names.items()
        }

    def relative(self, model, reference, norms):
        params = dict(model.named_parameters())
        return {
            g: (
                torch.stack(
                    [
                        (params[n].detach().double() - reference[n].double()).square().sum()
                        for n in names
                    ]
                )
                .sum()
                .sqrt()
                / (norms[g] + 1e-12)
            ).item()
            for g, names in self.names.items()
        }

    def calibrate(self, model, step):
        """Eq. (3) includes all trainable tensors, even before AdamW creates moments."""
        first = self.warmup - self.calibration_windows * self.interval
        if step < first or (step - first) % self.interval:
            return False
        if step == first:
            available = [n for n, p in model.named_parameters() if p.requires_grad]
            if self.world > 1:
                box = [available if self.rank == 0 else None]
                dist.broadcast_object_list(box, 0, device=self.device)
                available = box[0]
            self.names = {
                g: [n for n in available if n.startswith("backbone.") == (g == "encoder")]
                for g in ("encoder", "decoder")
            }
            if not all(self.names.values()):
                raise RuntimeError("Both trainable parameter blocks must be active")
        else:
            values = self.relative(model, self.cal_reference, self.cal_norms)
            self.calibration.append(dict(start=self.cal_start, end=step, **values))
        self.cal_reference = self.parameter_copy(model)
        self.cal_norms = self.block_norms(self.cal_reference)
        self.cal_start = step
        if step == self.warmup:
            if len(self.calibration) != self.calibration_windows:
                raise RuntimeError("Calibration window count differs from policy")
            self.raw_scales = {
                g: statistics.median(c[g] for c in self.calibration) for g in self.names
            }
            self.scales = {g: v * self.scale_factor for g, v in self.raw_scales.items()}
            if any(not np.isfinite(v) or v <= 0 for v in self.scales.values()):
                raise RuntimeError("Calibration distance must be finite and positive")
            self.cal_reference, self.cal_norms = {}, {}
        return True

    def begin_interval(self, model, step, advance=False):
        if self.scales is None:
            raise RuntimeError("Distance calibration missing")
        self.cycle += int(advance)
        self.reference = self.parameter_copy(model)
        self.norms = self.block_norms(self.reference)
        self.start_step, self.phase_start = step, step
        self.progress, self.phase_progress, self.phase = 0, 0, 0
        self.labeled_batches, self.split, self.subset_step = [], None, None
        self.counts, self.subset_counts = [0] * len(self.classes), [0] * len(self.classes)
        self.joint_displacement = {"joint": 0.0, "encoder": 0.0, "decoder": 0.0}

    @property
    def pool(self):
        # Evaluation subsets never remove an image from supervised training.
        return list(range(len(self.classes)))

    @property
    def subset_updates(self):
        return (
            0 if self.subset_step is None else self.progress - (self.subset_step - self.start_step)
        )

    def plan_subsets(self, seed, global_batch):
        """Replay the loader permutation without consuming training samples.

        This lets Eq. (5) trigger even before the fifth optimizer step.
        """
        if self.split is not None:
            return
        size = ROUND_BATCHES * global_batch
        order = list(PhaseSampler(len(self.classes), size, seed))
        self.labeled_batches = [order[i : i + global_batch] for i in range(0, size, global_batch)]
        self.split = build_evaluation_subsets(self.classes, self.labeled_batches)
        self.subset_step = self.start_step

    def observe(self, indices):
        if len(self.labeled_batches) < ROUND_BATCHES:
            if len(set(indices)) != len(indices) or set(indices) & set(
                i for b in self.labeled_batches for i in b
            ):
                raise RuntimeError("The first five global batches must have distinct image IDs")
            self.labeled_batches.append(list(indices))
        for i in indices:
            if not 0 <= i < len(self.classes):
                raise RuntimeError("Unknown labeled image ID")
            self.counts[i] += 1
            if self.subset_step is not None:
                self.subset_counts[i] += 1

    def update(self, model, step):
        self.progress += 1
        self.phase_progress += 1
        values = self.relative(model, self.reference, self.norms)
        # Eq. (4) joint RMS of calibrated encoder and decoder displacement.
        joint = (sum((values[g] / self.scales[g]) ** 2 for g in values) / 2) ** 0.5
        wire = torch.tensor(
            [joint, values["encoder"], values["decoder"]], dtype=torch.float64, device=self.device
        )
        if self.world > 1:
            dist.broadcast(wire, 0)
        joint, encoder_displacement, decoder_displacement = wire.tolist()
        self.joint_displacement = {
            "joint": joint,
            "encoder": encoder_displacement,
            "decoder": decoder_displacement,
        }
        subsets_ready = False
        if self.split is None and len(self.labeled_batches) == ROUND_BATCHES:
            self.split = build_evaluation_subsets(self.classes, self.labeled_batches)
            self.subset_step = step
            subsets_ready = True
        # Eq. (5) uses the first threshold crossing, independent of AFS acceptance.
        if joint >= self.delta and self.split is not None:
            return "trigger"
        return "subsets" if subsets_ready else None

    def state_dict(self):
        keys = (
            "names",
            "scales",
            "raw_scales",
            "scale_factor",
            "calibration_windows",
            "calibration",
            "cal_start",
            "cal_norms",
            "norms",
            "cycle",
            "start_step",
            "progress",
            "phase",
            "phase_start",
            "phase_progress",
            "labeled_batches",
            "split",
            "subset_step",
            "counts",
            "subset_counts",
            "joint_displacement",
        )
        state = {k: deepcopy(getattr(self, k)) for k in keys}
        for key in ("cal_reference", "reference"):
            state[key] = {n: v.detach().cpu().clone() for n, v in getattr(self, key).items()}
        return state

    def load_state_dict(self, state):
        for key, value in state.items():
            if key in ("cal_reference", "reference"):
                value = {n: v.to(self.device) for n, v in value.items()}
            setattr(self, key, value)
