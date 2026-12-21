"""Anchor Fusion Selection (AFS), Eqs. (6)-(11), and teacher EMA, Eq. (2)."""

from copy import deepcopy
import json
import os
import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import torch.nn.functional as F
from anchor_fusion import ANCHOR_COUNT, fuse_anchors, enumerate_fusions
from dtsc import supplement_minimum
from dataset.transform import normalize

POLICY = "PGTU_DTSC_AFS_A2_B3_M4_R3_alpha0996"
EMA_ALPHA = 0.996
TOP_R = 3


def atomic_json(value, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
    os.replace(path + ".tmp", path)


def snapshot(model, rank=0, world=1):
    state = {}
    device = next(model.parameters()).device
    for name, tensor in model.state_dict().items():
        wire = tensor.detach().clone()
        if world > 1:
            dist.broadcast(wire, 0)
        state[name] = wire.cpu()
    return state


def ema_update(student, teacher, step, warmup, source):
    """Use student parameters in warm-up and the selected target thereafter."""
    alpha = min(1 - 1 / step, EMA_ALPHA) if step <= warmup else EMA_ALPHA
    if step > warmup and source is None:
        raise RuntimeError("Dynamic EMA requires a fixed target")
    with torch.no_grad():
        target = dict(teacher.named_parameters())
        for name, param in student.named_parameters():
            incoming = param.detach() if step <= warmup else source[name]
            target[name].copy_(target[name] * alpha + incoming * (1 - alpha))
        # DPT uses no running buffers.
        for buffer, old in zip(student.buffers(), teacher.buffers()):
            old.copy_(old * alpha + buffer.detach() * (1 - alpha))
    return alpha


def trial_key(trial):
    return (trial["loss_a"], trial["size"], tuple(trial["weights"]))


class AnchorFusionSelection:
    def __init__(
        self,
        model,
        ids,
        root,
        save_path,
        rank=0,
        world=1,
        scorer=None,
        classes=None,
        seed=0,
        dataset="pascal",
    ):
        if list(model.buffers()):
            raise RuntimeError("PGTU requires a DPT model without running buffers")
        self.names = [name for name, _ in model.named_parameters()]
        self.device = next(model.parameters()).device
        self.scorer = deepcopy(model).eval() if scorer is None else scorer
        self.scorer.eval()
        for p in self.scorer.parameters():
            p.requires_grad_(False)
        self.ids, self.root, self.save_path = ids, root, save_path
        self.rank, self.world = rank, world
        self.anchors, self.warm, self.pending = [], [], []
        self.target_state, self.source, self.target = None, None, None
        self.last_step, self.accepted_count = 0, 0
        self.cache = {}
        self.classes = classes
        self.cityscapes = dataset == "cityscapes"
        self.init_classes = set(range(19)) if self.cityscapes else set(range(1, 21))
        self.initialization = None
        self.initialization_batches = []
        self.initialization_set = None
        self.initialization_capture_steps = []

    def observe_initialization(self, indices, step):
        if len(self.initialization_batches) >= 3 or self.classes is None:
            raise RuntimeError("Exactly the first three epoch-five labeled batches are required")
        if any(not 0 <= i < len(self.classes) for i in indices):
            raise RuntimeError("Unknown initialization image ID")
        self.initialization_batches.append(list(indices))
        self.initialization_capture_steps.append(step)
        if len(self.initialization_batches) == 3:
            base = list(dict.fromkeys(i for batch in self.initialization_batches for i in batch))
            extra = supplement_minimum(self.classes, base, [], include_background=self.cityscapes)
            chosen = sorted(base + extra)
            covered = sorted(set().union(*(self.classes[i] for i in chosen)) & self.init_classes)
            if set(covered) != self.init_classes:
                raise RuntimeError("Initialization subset must cover all required classes")
            self.initialization_set = {
                "indices": chosen,
                "base": base,
                "supplements": extra,
                "labeled_batches": deepcopy(self.initialization_batches),
                "capture_steps": list(self.initialization_capture_steps),
                "covered_classes": covered,
                "origin": "first_three_actual_global_labeled_batches_at_epoch5_start",
                "evaluation_images_remain_supervised": True,
            }

    def record(self, model, step, warm=False):
        entry = {
            "id": f"step_{step:06d}",
            "step": step,
            "state": snapshot(model, self.rank, self.world),
        }
        (self.warm if warm else self.pending).append(entry)

    def seed_target(self, teacher, step):
        self.target_state = snapshot(teacher, self.rank, self.world)
        self.source = {n: t.to(self.device) for n, t in self.target_state.items()}
        self.target = {
            "members": [f"warmup_teacher_{step:06d}"],
            "size": 1,
            "weights": [1.0],
            "origin": "temporary_warmup_teacher",
        }

    def state_dict(self):
        return {
            key: deepcopy(getattr(self, key))
            for key in (
                "anchors",
                "warm",
                "pending",
                "target_state",
                "target",
                "last_step",
                "accepted_count",
                "initialization",
                "initialization_batches",
                "initialization_set",
                "initialization_capture_steps",
            )
        }

    def load_state_dict(self, state):
        required = {"initialization_batches", "initialization_set", "initialization_capture_steps"}
        if not required <= state.keys():
            raise RuntimeError("Incompatible initialization capture checkpoint")
        if len(state["anchors"]) not in (0, ANCHOR_COUNT):
            raise RuntimeError("Checkpoint anchor set capacity differs from four-member policy")
        for key, value in state.items():
            setattr(self, key, deepcopy(value))
        self.source = (
            None
            if self.target_state is None
            else {n: t.to(self.device) for n, t in self.target_state.items()}
        )

    def install(self, anchors, state, description):
        if len(anchors) != ANCHOR_COUNT:
            raise RuntimeError("anchor set must contain exactly four raw Student states")
        self.anchors = anchors
        self.target_state = {n: t.detach().clone() for n, t in state.items()}
        if self.world > 1:
            for name in self.names:
                wire = self.target_state[name].to(self.device)
                dist.broadcast(wire, 0)
                self.target_state[name] = wire.cpu()
            box = [description if self.rank == 0 else None]
            dist.broadcast_object_list(box, 0, device=self.device)
            if description != box[0]:
                raise RuntimeError("Target descriptions diverged across ranks")
            description = box[0]
        self.source = {n: t.to(self.device) for n, t in self.target_state.items()}
        self.target = {k: deepcopy(description[k]) for k in ("members", "size", "weights")}

    def evaluate_fusions(self, anchors, indices):
        def score(weights):
            if sum(w > 0 for w in weights) not in (2, 3, 4):
                raise RuntimeError("Singleton EMA input targets are excluded")
            return self.score(fuse_anchors(anchors, self.names, weights), indices), "fresh_forward"

        result = enumerate_fusions(score)
        result.update(
            members=[e["id"] for e in anchors], size=sum(w > 0 for w in result["weights"])
        )
        if self.world > 1:
            box = [result if self.rank == 0 else None]
            dist.broadcast_object_list(box, 0, device=self.device)
            if result != box[0]:
                raise RuntimeError("Fusion enumeration diverged across ranks")
        return result

    def initialize(self, step):
        """Select A_0 and the initial EMA target on V_0 (Sec. 3.4.2)."""
        if self.anchors or len(self.warm) != 10 or self.initialization_set is None:
            raise RuntimeError(
                "Initialization requires ten warmup Students and captured epoch-five images"
            )
        indices = self.initialization_set["indices"]
        single_scores = [
            {"id": e["id"], "step": e["step"], "loss_a": self.score(e["state"], indices)}
            for e in self.warm
        ]
        ordered = sorted(
            zip(self.warm, single_scores), key=lambda p: (p[1]["loss_a"], p[0]["step"])
        )
        top = [entry for entry, _ in ordered[:ANCHOR_COUNT]]
        search = self.evaluate_fusions(top, indices)
        state = fuse_anchors(top, self.names, search["weights"])
        self.install(top, state, search)
        self.initialization = {
            "step": step,
            "effective_from": step + 1,
            "subset": deepcopy(self.initialization_set),
            "sample_indices": list(indices),
            "sample_ids": [self.ids[i] for i in indices],
            "covered_classes": self.initialization_set["covered_classes"],
            "snapshot_steps": [e["step"] for e in self.warm],
            "single_scores": single_scores,
            "top4": [e["id"] for e in top],
            "anchor_capacity": ANCHOR_COUNT,
            "search": search,
            "winner": deepcopy(search),
            "anchors": [e["id"] for e in self.anchors],
            "target": deepcopy(self.target),
            "fusion": "complete frozen/trainable parameters; float64 accumulation; original dtype",
            "timing": "first DTSC trigger, before screening the first snapshot",
        }
        self.warm = []
        if self.rank == 0:
            atomic_json(
                self.initialization, os.path.join(self.save_path, "afs_initialization.json")
            )
        return deepcopy(self.initialization)

    def evaluation_image(self, index):
        if index not in self.cache:
            # Use the same unaugmented images for every model in this round.
            with torch.inference_mode(False):
                image_path, mask_path = self.ids[index].split()
                with Image.open(os.path.join(self.root, image_path)) as im:
                    img = normalize(im.convert("RGB")).unsqueeze(0)
                with Image.open(os.path.join(self.root, mask_path)) as im:
                    mask = torch.from_numpy(np.array(im).astype(np.int64)).unsqueeze(0)
                height, width = img.shape[-2:]
                aligned = (int(height / 14 + 0.5) * 14, int(width / 14 + 0.5) * 14)
                img = F.interpolate(img, size=aligned, mode="bilinear", align_corners=True)
                self.cache[index] = (img, mask, (height, width))
        return self.cache[index]

    def score(self, state, indices):
        # Eq. (6) divides total CE by valid pixels across all images and ranks.
        self.scorer.load_state_dict(state, strict=True)
        self.scorer.eval()
        ce_sum, valid_pixels = 0.0, 0
        with torch.inference_mode():
            for index in indices[self.rank :: self.world]:
                img, mask, original = self.evaluation_image(index)
                logits = self.scorer(img.to(self.device))
                logits = F.interpolate(logits, size=original, mode="bilinear", align_corners=True)
                mask = mask.to(self.device)
                ce_sum += (
                    F.cross_entropy(logits, mask, ignore_index=255, reduction="sum").double().item()
                )
                valid_pixels += int((mask != 255).sum().item())
        result = torch.tensor([ce_sum, valid_pixels], dtype=torch.float64, device=self.device)
        if self.world > 1:
            dist.all_reduce(result)
        if result[1] <= 0:
            raise RuntimeError("No valid evaluation pixels")
        return float((result[0] / result[1]).item())

    def refresh(self, split, step, cycle, audit, cycle_info):
        if len(self.pending) != 1:
            raise RuntimeError("Each distance cycle creates exactly one new Student")
        if set(split["a"]) & set(split["b"]):
            raise RuntimeError("Evaluation A and B overlap")
        if self.ids and split["pool"] != list(range(len(self.ids))):
            raise RuntimeError("Every labeled image must remain supervised")
        self.cache.clear()
        event = {
            "policy": POLICY,
            "step": step,
            "cycle": cycle,
            "effective_from": step + 1,
            "split": deepcopy(split),
            "supervised_counts": audit,
            "dtsc": cycle_info,
            "evaluation_images_remain_supervised": True,
            "previous_target": deepcopy(self.target),
            "accepted": False,
            "winner": None,
            "old_search": None,
            "old_target_reoptimized": False,
            "max_finalists": TOP_R,
            "anchor_capacity": ANCHOR_COUNT,
        }
        if not self.anchors:
            event["initialization"] = self.initialize(step)
            self.cache.clear()
        event["target_before_screening"] = deepcopy(self.target)
        current_target = self.target_state  # score() copies values into the evaluation model.
        # Eq. (7) screens the snapshot before evaluating any fusion target.
        snapshot_k = self.pending[0]
        scores = {e["id"]: self.score(e["state"], split["a"]) for e in self.anchors + [snapshot_k]}
        worst_anchor = max(self.anchors, key=lambda e: (scores[e["id"]], e["step"]))
        snapshot_passed = scores[snapshot_k["id"]] < scores[worst_anchor["id"]]
        target_loss_a = self.score(current_target, split["a"]) if snapshot_passed else None
        event.update(
            single_scores=[
                {"id": e["id"], "step": e["step"], "loss_a": scores[e["id"]]}
                for e in self.anchors + [snapshot_k]
            ],
            worst_anchor=worst_anchor["id"],
            snapshot_passed=snapshot_passed,
            single_gate="new CE strictly below worst raw anchor set member CE on A",
            old_loss_a=target_loss_a,
            old_benchmark={**deepcopy(self.target), "loss_a": target_loss_a},
            benchmark="fixed actual previous EMA input target",
            temporary_anchors=None,
        )
        search, shortlist, temporary_anchors = None, [], None
        target_loss_b = None
        if snapshot_passed:
            temporary_anchors = [
                snapshot_k if e["id"] == worst_anchor["id"] else e for e in self.anchors
            ]
            event["temporary_anchors"] = [e["id"] for e in temporary_anchors]
            search = self.evaluate_fusions(temporary_anchors, split["a"])
            eligible = []
            for trial in search["trace"]:
                if trial["loss_a"] < target_loss_a:
                    eligible.append(
                        {
                            **deepcopy(trial),
                            "members": [e["id"] for e in temporary_anchors],
                            "size": sum(w > 0 for w in trial["weights"]),
                            "new_id": snapshot_k["id"],
                        }
                    )
            shortlist = sorted(eligible, key=trial_key)[:TOP_R]
        # Evaluate fixed candidates on subset B.
        frozen = [
            (trial, fuse_anchors(temporary_anchors, self.names, trial["weights"]))
            for trial in shortlist
        ]
        winner_state = None
        winner = None
        if frozen:
            target_loss_b = self.score(current_target, split["b"])
            for rank_a, (trial, state) in enumerate(frozen, 1):
                trial["rank_a"] = rank_a
                trial["loss_b"] = self.score(state, split["b"])
                trial["passed_b"] = trial["loss_b"] < target_loss_b
            passing = [(trial, state) for trial, state in frozen if trial["passed_b"]]
            if passing:
                winner, winner_state = min(
                    passing, key=lambda pair: (pair[0]["loss_b"], *trial_key(pair[0]))
                )
                if sum(e["id"] == snapshot_k["id"] for e in temporary_anchors) != 1:
                    raise RuntimeError("Exactly one raw Student must be admitted")
                # Eq. (11): update both anchors and target on strict improvement.
                self.install(temporary_anchors, winner_state, winner)
                self.accepted_count += 1
                event["accepted"], event["winner"] = True, deepcopy(winner)
        event.update(
            new_search=search,
            a_winner=deepcopy(shortlist[0]) if shortlist else None,
            passed_a=bool(shortlist),
            advanced_count=len(shortlist),
            shortlist=deepcopy(shortlist),
            passed_b_count=sum(t.get("passed_b", False) for t in shortlist),
            old_loss_b=target_loss_b,
            new_loss_b=winner["loss_b"] if winner else None,
            b_search=False,
            new_member_active=(
                bool(winner) and winner["weights"][winner["members"].index(snapshot_k["id"])] > 0
            ),
            afs=[
                {"id": e["id"], "step": e["step"], "loss_a": scores[e["id"]]} for e in self.anchors
            ],
            target=deepcopy(self.target),
            accepted_count=self.accepted_count,
        )
        self.last_step, self.pending = step, []
        self.cache.clear()
        if self.rank == 0:
            atomic_json(event, os.path.join(self.save_path, "afs_events", f"step_{step:06d}.json"))
        return event
