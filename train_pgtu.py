"""PGTU on PASCAL VOC and Cityscapes. Student loss follows UniMatch V2-S (Eq. 12)."""

import argparse
from pathlib import Path
from copy import deepcopy
import logging
import os
import pprint
import random
import torch.distributed as dist

import numpy as np
import torch
from torch import nn
import torch.backends.cudnn as cudnn
from torch.optim import AdamW
from torch.utils.data import DataLoader
import yaml

from dataset.semi import SemiDataset
from model.semseg.dpt import DPT
from evaluation import evaluate
from util.classes import CLASSES
from util.ohem import ProbOhemCrossEntropy2d
from util.utils import count_params, init_log, AverageMeter
from util.dist_helper import setup_distributed
from afs import AnchorFusionSelection, ema_update, atomic_json, POLICY, EMA_ALPHA
from dtsc import DisplacementTriggeredSnapshotCollection, PhaseSampler, A_BATCHES, B_BATCHES
import math
import json
import time
import hashlib

parser = argparse.ArgumentParser(
    description="Performance-Guided Teacher Updating (PGTU) on PASCAL VOC and Cityscapes"
)
parser.add_argument("--config", type=str, required=True)
parser.add_argument("--labeled-id-path", type=str, required=True)
parser.add_argument("--unlabeled-id-path", type=str, required=True)
parser.add_argument("--save-path", type=str, required=True)
parser.add_argument("--local_rank", "--local-rank", default=0, type=int)
parser.add_argument("--port", default=None, type=int)
parser.add_argument("--seed", default=0, type=int)
parser.add_argument("--histograms", type=str, required=True)
parser.add_argument("--delta", type=float, default=0.7)
parser.add_argument("--distance-scale-factor", type=float, default=1.0)
parser.add_argument("--save-every", type=int, default=100)
parser.add_argument("--resume-only", action="store_true")


def atomic_torch_save(obj, path):
    tmp_path = path + ".tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def capture_rng():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


class IndexedLabeled(SemiDataset):
    def configure(self, original_ids, pool, nsample=None):
        self.ids = [original_ids[i] for i in pool]
        self.indices = list(pool)
        if nsample is not None:
            repeat = (nsample + len(pool) - 1) // len(pool)
            self.ids = (self.ids * repeat)[:nsample]
            self.indices = (self.indices * repeat)[:nsample]
        return self

    def __getitem__(self, index):
        image, mask = super().__getitem__(index)
        return image, mask, self.indices[index]


def loader_iterator(dataset, sampler, batch, workers, generator_state=None, independent_seed=None):
    # A saved pre-iteration generator state exactly reconstructs worker base seeds.
    generator = torch.Generator()
    original_global = torch.get_rng_state()
    if generator_state is not None:
        generator.set_state(generator_state)
    elif independent_seed is not None:
        generator.manual_seed(independent_seed)
    else:
        generator.set_state(original_global)
    start_state = generator.get_state().clone()
    loader = DataLoader(
        dataset,
        batch_size=batch,
        sampler=sampler,
        drop_last=True,
        num_workers=workers,
        pin_memory=True,
        generator=generator,
    )
    iterator = iter(loader)
    if generator_state is None and independent_seed is None:
        torch.set_rng_state(generator.get_state())
    else:
        torch.set_rng_state(original_global)
    return iterator, start_state


def close_iterator(iterator):
    if iterator is not None and hasattr(iterator, "_shutdown_workers"):
        iterator._shutdown_workers()


def poly_lr(initial, index, total):
    """Index is the number of completed updates before the current step."""
    return initial * (1 - index / total) ** 0.9


def main():
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf8"))
    if args.save_every <= 0 or not math.isfinite(args.delta) or args.delta <= 0:
        parser.error("Use positive --save-every and --delta values.")

    logger = init_log("global", logging.INFO)
    logger.propagate = 0

    rank, world_size = setup_distributed(port=args.port)

    seed = args.seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if rank == 0:
        all_args = {**cfg, **vars(args), "ngpus": world_size}
        logger.info("{}\n".format(pprint.pformat(all_args)))

        from scalar_log import open_writer

        writer = open_writer(args.save_path)

        os.makedirs(args.save_path, exist_ok=True)

    cudnn.enabled = True
    cudnn.benchmark = True

    model_configs = {
        "small": {"encoder_size": "small", "features": 64, "out_channels": [48, 96, 192, 384]},
        "base": {"encoder_size": "base", "features": 128, "out_channels": [96, 192, 384, 768]},
        "large": {"encoder_size": "large", "features": 256, "out_channels": [256, 512, 1024, 1024]},
        "giant": {
            "encoder_size": "giant",
            "features": 384,
            "out_channels": [1536, 1536, 1536, 1536],
        },
    }
    student = DPT(**{**model_configs[cfg["backbone"].split("_")[-1]], "nclass": cfg["nclass"]})
    state_dict = torch.load(f'./pretrained/{cfg["backbone"]}.pth')
    student.backbone.load_state_dict(state_dict)

    if cfg["lock_backbone"]:
        student.lock_backbone()

    optimizer = AdamW(
        [
            {
                "params": [p for p in student.backbone.parameters() if p.requires_grad],
                "lr": cfg["lr"],
            },
            {
                "params": [
                    param for name, param in student.named_parameters() if "backbone" not in name
                ],
                "lr": cfg["lr"] * cfg["lr_multi"],
            },
        ],
        lr=cfg["lr"],
        betas=(0.9, 0.999),
        weight_decay=0.01,
    )

    if rank == 0:
        logger.info("Total params: {:.1f}M".format(count_params(student)))
        logger.info("Encoder params: {:.1f}M".format(count_params(student.backbone)))
        logger.info("Decoder params: {:.1f}M\n".format(count_params(student.head)))

    local_rank = int(os.environ["LOCAL_RANK"])
    student = torch.nn.SyncBatchNorm.convert_sync_batchnorm(student)
    student.cuda()

    student = torch.nn.parallel.DistributedDataParallel(
        student,
        device_ids=[local_rank],
        broadcast_buffers=False,
        output_device=local_rank,
        find_unused_parameters=True,
    )

    teacher = deepcopy(student)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False

    if cfg["criterion"]["name"] == "CELoss":
        criterion_l = nn.CrossEntropyLoss(**cfg["criterion"]["kwargs"]).cuda(local_rank)
    elif cfg["criterion"]["name"] == "OHEM":
        criterion_l = ProbOhemCrossEntropy2d(**cfg["criterion"]["kwargs"]).cuda(local_rank)
    else:
        raise NotImplementedError("%s criterion is not implemented" % cfg["criterion"]["name"])

    criterion_u = nn.CrossEntropyLoss(reduction="none").cuda(local_rank)

    with open(args.labeled_id_path) as f:
        labeled_ids = f.read().splitlines()
    with open(args.histograms) as f:
        histogram = json.load(f)
    if (
        histogram["ids"] != labeled_ids
        or len(set(labeled_ids)) != len(labeled_ids)
        or len(labeled_ids) != cfg["labeled_count"]
    ):
        raise RuntimeError("Histogram IDs and the configured labeled split must match exactly")
    classes = [
        set(i for i, count in enumerate(row) if count > 0 and 0 <= i < cfg["nclass"])
        for row in histogram["pixel_counts"]
    ]
    batch = cfg["batch_size"]
    global_batch = batch * world_size
    if global_batch != (8 if cfg["dataset"] == "cityscapes" else 16):
        raise RuntimeError("Use global batch 16 for VOC or 8 for Cityscapes")
    trainset_u = SemiDataset(
        cfg["dataset"], cfg["data_root"], "train_u", cfg["crop_size"], args.unlabeled_id_path
    )
    sampler_u = torch.utils.data.distributed.DistributedSampler(trainset_u)
    epoch_length = len(sampler_u) // batch
    total_iters = epoch_length * cfg["epochs"]
    warmup = epoch_length * 5
    interval = 50
    window = 200
    warm_steps = [warmup - window + math.ceil(window * k / 10) for k in range(1, 11)]
    capture_start = 4 * epoch_length
    initialization_capture_steps = [capture_start + k for k in (1, 2, 3)]
    valset = SemiDataset(cfg["dataset"], cfg["data_root"], "val")
    valloader = DataLoader(
        valset,
        batch_size=1,
        sampler=torch.utils.data.distributed.DistributedSampler(valset),
        num_workers=1,
        pin_memory=True,
    )
    afs = AnchorFusionSelection(
        student.module,
        labeled_ids,
        cfg["data_root"],
        args.save_path,
        rank,
        world_size,
        classes=classes,
        seed=args.seed,
        dataset=cfg["dataset"],
    )
    dtsc = DisplacementTriggeredSnapshotCollection(
        student.module,
        classes,
        warmup,
        interval,
        args.delta,
        rank,
        world_size,
        scale_factor=args.distance_scale_factor,
        calibration_windows=10,
    )
    previous_best, previous_best_ema = 0.0, 0.0
    best_epoch, best_epoch_ema = 0, 0
    effective_step, start_epoch, resume_batch = 0, 0, 0
    label_iter, label_generator, u_generator = None, None, None
    resume_rng = None
    policy = {
        "name": POLICY,
        "warmup": warmup,
        "warm_steps": warm_steps,
        "calibration_interval": interval,
        "calibration_windows": 10,
        "delta": args.delta,
        "global_batch": global_batch,
        "supervised_pool": "all_labeled_images",
        "evaluation_basis_batches": [A_BATCHES, B_BATCHES],
        "evaluation_coverage": "available_foreground_disjoint",
        "minimum_cycle_updates": 1,
        "total_updates": total_iters,
        "histograms_sha256": hashlib.sha256(Path(args.histograms).read_bytes()).hexdigest(),
        "split_sha256": [
            hashlib.sha256(Path(f).read_bytes()).hexdigest()
            for f in (
                args.labeled_id_path,
                args.unlabeled_id_path,
                Path("splits") / cfg["dataset"] / "val.txt",
            )
        ],
        "candidate_count": 1,
        "postwarmup_ema": EMA_ALPHA,
        "shortlist": 3,
        "single_gate": True,
        "anchor_replacement": "worst_A_single",
        "anchor_count": 4,
        "fusion_search": "all_uniform_subsets_forward_only",
        "coefficient_candidates": 11,
        "coefficient_support_counts": [0, 6, 4, 1],
        "coefficient_equal_weights": True,
        "coefficient_backward": False,
        "distance_scale_factor": args.distance_scale_factor,
        "initialization_capture_steps": initialization_capture_steps,
        "initialization_basis_batches": 3,
        "initialization_top": 4,
        "initialization_snapshot_count": 10,
        "initialization_search": "top4 singles; same eleven uniform two/three/four-model subsets",
        "old_benchmark": "fixed actual EMA input target; re-score on each A and B; no old search",
    }

    def save_full(next_epoch, next_batch):
        local = {
            "current": capture_rng(),
            "label_generator": label_generator,
            "u_generator": u_generator,
        }
        states = [None] * world_size
        dist.all_gather_object(states, local)
        if rank == 0:
            ckpt = {
                "model": student.state_dict(),
                "model_ema": teacher.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": next_epoch,
                "next_batch": next_batch,
                "effective_step": effective_step,
                "policy": policy,
                "afs": afs.state_dict(),
                "dtsc": dtsc.state_dict(),
                "rank_rng_states": states,
                "previous_best": previous_best,
                "previous_best_ema": previous_best_ema,
                "best_epoch": best_epoch,
                "best_epoch_ema": best_epoch_ema,
                "seed": args.seed,
                "config": cfg,
                "world_size": world_size,
            }
            atomic_torch_save(ckpt, os.path.join(args.save_path, "latest.pth"))
            atomic_json(
                {
                    "state": "running",
                    "effective_step": effective_step,
                    "total_updates": total_iters,
                    "epoch_cursor": next_epoch,
                    "next_batch": next_batch,
                    "cycle": dtsc.cycle,
                    "cycle_start": dtsc.start_step,
                    "cycle_progress": dtsc.progress,
                    "phase": dtsc.phase,
                    "updates_since_subsets": dtsc.subset_updates,
                    "supervised_pool_size": len(dtsc.pool),
                    "evaluation_images_remain_supervised": True,
                    "distance": dtsc.joint_displacement,
                    "distance_scales": dtsc.scales,
                    "a_size": len(dtsc.split["a"]) if dtsc.split else 0,
                    "b_size": len(dtsc.split["b"]) if dtsc.split else 0,
                    "afs": [e["id"] for e in afs.anchors],
                    "target": afs.target,
                    "accepted_count": afs.accepted_count,
                    "dynamic_ema": EMA_ALPHA,
                    "max_finalists": 3,
                    "anchor_capacity": 4,
                    "initialization_set_ready": afs.initialization_set is not None,
                    "updated_at": time.time(),
                },
                os.path.join(args.save_path, "status.json"),
            )
        dist.barrier()

    latest = os.path.join(args.save_path, "latest.pth")
    if args.resume_only and not os.path.exists(latest):
        raise RuntimeError("Explicit resume requested but no complete checkpoint exists")
    if os.path.exists(latest):
        ckpt = torch.load(latest, map_location="cpu", weights_only=False)
        if "split_sha256" not in ckpt["policy"]:
            raise RuntimeError(
                "This checkpoint lacks split fingerprints. Use its matching training code."
            )
        if (
            ckpt["policy"] != policy
            or ckpt["config"] != cfg
            or ckpt["world_size"] != world_size
            or ckpt["seed"] != args.seed
        ):
            raise RuntimeError("Checkpoint policy/config/world-size/seed mismatch")
        student.load_state_dict(ckpt["model"])
        teacher.load_state_dict(ckpt["model_ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        afs.load_state_dict(ckpt["afs"])
        dtsc.load_state_dict(ckpt["dtsc"])
        start_epoch, resume_batch, effective_step = (
            ckpt["epoch"],
            ckpt["next_batch"],
            ckpt["effective_step"],
        )
        previous_best, previous_best_ema = ckpt["previous_best"], ckpt["previous_best_ema"]
        best_epoch, best_epoch_ema = ckpt["best_epoch"], ckpt["best_epoch_ema"]
        rs = ckpt["rank_rng_states"][rank]
        resume_rng = rs["current"]
        label_generator, u_generator = rs["label_generator"], rs["u_generator"]
        restore_rng(resume_rng)
        if rank == 0:
            logger.info(
                "Resume epoch=%d batch=%d step=%d cycle=%d phase=%d offset=%d",
                start_epoch,
                resume_batch,
                effective_step,
                dtsc.cycle,
                dtsc.phase,
                dtsc.phase_progress,
            )
        del ckpt

    def dynamic_loader(saved_generator=None):
        dataset = IndexedLabeled(
            cfg["dataset"], cfg["data_root"], "train_l", cfg["crop_size"], args.labeled_id_path
        )
        dataset.configure(labeled_ids, dtsc.pool)
        seed = args.seed + 271828 + 2 * dtsc.cycle + dtsc.phase
        dtsc.plan_subsets(seed, global_batch)
        sampler = PhaseSampler(
            len(dtsc.pool), (total_iters - dtsc.phase_start) * global_batch, seed, rank, world_size
        )
        return loader_iterator(
            dataset,
            sampler,
            batch,
            4,
            saved_generator,
            args.seed + 671239 + (2 * dtsc.cycle + dtsc.phase) * world_size + rank,
        )

    if effective_step >= warmup:
        label_iter, label_generator = dynamic_loader(label_generator)
        for _ in range(dtsc.phase_progress):
            next(label_iter)
        if resume_rng:
            restore_rng(resume_rng)

    for epoch in range(start_epoch, cfg["epochs"]):
        if rank == 0:
            logger.info(
                "===========> Epoch: %d, Previous best %.2f, EMA %.2f",
                epoch,
                previous_best,
                previous_best_ema,
            )
        total_loss, total_loss_x, total_loss_s, total_mask_ratio = [
            AverageMeter() for _ in range(4)
        ]
        skip = resume_batch if epoch == start_epoch else 0
        reconstruct = resume_rng is not None and epoch == start_epoch and skip > 0
        if effective_step < warmup:
            warmset = IndexedLabeled(
                cfg["dataset"], cfg["data_root"], "train_l", cfg["crop_size"], args.labeled_id_path
            )
            warmset.configure(
                labeled_ids,
                list(range(len(labeled_ids))),
                nsample=max(len(trainset_u), len(labeled_ids)),
            )
            warm_sampler = torch.utils.data.distributed.DistributedSampler(warmset)
            warm_sampler.set_epoch(epoch)
            label_iter, label_generator = loader_iterator(
                warmset, warm_sampler, batch, 4, label_generator if reconstruct else None
            )
            for _ in range(skip):
                next(label_iter)
        sampler_u.set_epoch(epoch)
        unlabeled_iter, u_generator = loader_iterator(
            trainset_u, sampler_u, batch, 4, u_generator if reconstruct else None
        )
        for _ in range(skip):
            next(unlabeled_iter)
        if reconstruct:
            restore_rng(resume_rng)
        student.train()
        for i in range(skip, epoch_length):
            img_x, mask_x, original_indices = next(label_iter)
            img_u_w, img_u_s1, img_u_s2, ignore_mask, cutmix_box1, cutmix_box2 = next(
                unlabeled_iter
            )
            if effective_step >= warmup:
                gathered = [None] * world_size
                dist.all_gather_object(gathered, original_indices.tolist())
                dtsc.observe([i for values in gathered for i in values])
            img_x, mask_x = img_x.cuda(), mask_x.cuda()
            img_u_w, img_u_s1, img_u_s2 = img_u_w.cuda(), img_u_s1.cuda(), img_u_s2.cuda()
            ignore_mask, cutmix_box1, cutmix_box2 = (
                ignore_mask.cuda(),
                cutmix_box1.cuda(),
                cutmix_box2.cuda(),
            )

            with torch.no_grad():
                pred_u_w = teacher(img_u_w).detach()
                conf_u_w = pred_u_w.softmax(dim=1).max(dim=1)[0]
                mask_u_w = pred_u_w.argmax(dim=1)

            img_u_s1[cutmix_box1.unsqueeze(1).expand(img_u_s1.shape) == 1] = img_u_s1.flip(0)[
                cutmix_box1.unsqueeze(1).expand(img_u_s1.shape) == 1
            ]
            img_u_s2[cutmix_box2.unsqueeze(1).expand(img_u_s2.shape) == 1] = img_u_s2.flip(0)[
                cutmix_box2.unsqueeze(1).expand(img_u_s2.shape) == 1
            ]

            pred_x = student(img_x)
            pred_u_s1, pred_u_s2 = student(torch.cat((img_u_s1, img_u_s2)), comp_drop=True).chunk(2)

            mask_u_w_cutmixed1, conf_u_w_cutmixed1, ignore_mask_cutmixed1 = (
                mask_u_w.clone(),
                conf_u_w.clone(),
                ignore_mask.clone(),
            )
            mask_u_w_cutmixed2, conf_u_w_cutmixed2, ignore_mask_cutmixed2 = (
                mask_u_w.clone(),
                conf_u_w.clone(),
                ignore_mask.clone(),
            )

            mask_u_w_cutmixed1[cutmix_box1 == 1] = mask_u_w.flip(0)[cutmix_box1 == 1]
            conf_u_w_cutmixed1[cutmix_box1 == 1] = conf_u_w.flip(0)[cutmix_box1 == 1]
            ignore_mask_cutmixed1[cutmix_box1 == 1] = ignore_mask.flip(0)[cutmix_box1 == 1]

            mask_u_w_cutmixed2[cutmix_box2 == 1] = mask_u_w.flip(0)[cutmix_box2 == 1]
            conf_u_w_cutmixed2[cutmix_box2 == 1] = conf_u_w.flip(0)[cutmix_box2 == 1]
            ignore_mask_cutmixed2[cutmix_box2 == 1] = ignore_mask.flip(0)[cutmix_box2 == 1]

            supervised_loss = criterion_l(pred_x, mask_x)

            unsupervised_loss_1 = criterion_u(pred_u_s1, mask_u_w_cutmixed1)
            unsupervised_loss_1 = unsupervised_loss_1 * (
                (conf_u_w_cutmixed1 >= cfg["conf_thresh"]) & (ignore_mask_cutmixed1 != 255)
            )
            unsupervised_loss_1 = (
                unsupervised_loss_1.sum() / (ignore_mask_cutmixed1 != 255).sum().item()
            )

            unsupervised_loss_2 = criterion_u(pred_u_s2, mask_u_w_cutmixed2)
            unsupervised_loss_2 = unsupervised_loss_2 * (
                (conf_u_w_cutmixed2 >= cfg["conf_thresh"]) & (ignore_mask_cutmixed2 != 255)
            )
            unsupervised_loss_2 = (
                unsupervised_loss_2.sum() / (ignore_mask_cutmixed2 != 255).sum().item()
            )

            mean_unsupervised_loss = (unsupervised_loss_1 + unsupervised_loss_2) / 2.0

            # Eq. (12) gives weights 1/2, 1/4 and 1/4 to the three losses.
            loss = (supervised_loss + mean_unsupervised_loss) / 2.0

            optimizer.zero_grad()
            loss.backward()
            iters = epoch * epoch_length + i
            lr = poly_lr(cfg["lr"], iters, total_iters)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.param_groups[1]["lr"] = lr * cfg["lr_multi"]
            optimizer.step()
            effective_step += 1

            total_loss.update(loss.item())
            total_loss_x.update(supervised_loss.item())
            total_loss_s.update(mean_unsupervised_loss.item())
            mask_ratio = ((conf_u_w >= cfg["conf_thresh"]) & (ignore_mask != 255)).sum().item() / (
                ignore_mask != 255
            ).sum()
            total_mask_ratio.update(mask_ratio.item())

            if effective_step != iters + 1:
                raise RuntimeError("Unexpected optimizer step count")
            # Hold the teacher fixed until the first DTSC trigger.
            # A target selected at this step takes effect at the next update.
            if effective_step <= warmup or afs.anchors:
                ema_update(student.module, teacher.module, effective_step, warmup, afs.source)
            special = False
            if effective_step in initialization_capture_steps:
                gathered = [None] * world_size
                dist.all_gather_object(gathered, original_indices.tolist())
                afs.observe_initialization(
                    [j for values in gathered for j in values], effective_step
                )
                special = True
            if effective_step <= warmup:
                special = dtsc.calibrate(student.module, effective_step) or special
                if effective_step in warm_steps:
                    afs.record(student.module, effective_step, warm=True)
                    special = True
                if effective_step == warmup:
                    afs.seed_target(teacher.module, effective_step)
                    dtsc.begin_interval(student.module, effective_step)
                    close_iterator(label_iter)
                    label_iter, label_generator = dynamic_loader()
                    if rank == 0:
                        atomic_json(
                            {
                                "scales": dtsc.scales,
                                "windows": dtsc.calibration,
                                "parameter_names": dtsc.names,
                                "delta": args.delta,
                                "weights": [0.5, 0.5],
                                "raw_scales": dtsc.raw_scales,
                                "scale_factor": dtsc.scale_factor,
                                "window_count": dtsc.calibration_windows,
                                "window_updates": dtsc.interval,
                                "calibration_statistic": "median; arithmetic mean of fifth and sixth sorted values",
                            },
                            os.path.join(args.save_path, "distance_calibration.json"),
                        )
                        logger.info(
                            "Warmup finished: distance scales=%s; fixed warmup Teacher target",
                            dtsc.scales,
                        )
                    special = True
            else:
                action = dtsc.update(student.module, effective_step)
                observed_distance = dtsc.joint_displacement["joint"]
                if dtsc.progress == 1:
                    if rank == 0:
                        detail = {
                            "step": effective_step,
                            "cycle": dtsc.cycle,
                            "cycle_start": dtsc.start_step,
                            "distance": dtsc.joint_displacement,
                            "split": dtsc.split,
                            "supervised_counts": dtsc.counts,
                        }
                        atomic_json(
                            detail,
                            os.path.join(
                                args.save_path, "subset_events", f"cycle_{dtsc.cycle:05d}.json"
                            ),
                        )
                        logger.info(
                            "Evaluation subsets ready: step=%d cycle=%d D=%.6f A=%d B=%d supplements_A=%s supplements_B=%s supervised_pool=%d",
                            effective_step,
                            dtsc.cycle,
                            dtsc.joint_displacement["joint"],
                            len(dtsc.split["a"]),
                            len(dtsc.split["b"]),
                            dtsc.split["supplements_a"],
                            dtsc.split["supplements_b"],
                            len(dtsc.pool),
                        )
                    special = True
                if action == "trigger":
                    rng = capture_rng()
                    afs.record(student.module, effective_step)
                    info = {
                        "start_step": dtsc.start_step,
                        "subset_step": dtsc.subset_step,
                        "cycle_updates": dtsc.progress,
                        "updates_since_subsets": dtsc.subset_updates,
                        "subset_supervised_counts": dtsc.subset_counts,
                        "distance": dtsc.joint_displacement,
                        "scales": dtsc.scales,
                        "supervised_counts": dtsc.counts,
                    }
                    event = afs.refresh(dtsc.split, effective_step, dtsc.cycle, dtsc.counts, info)
                    restore_rng(rng)
                    if rank == 0:
                        logger.info(
                            "AFS round=%d step=%d D=%.6f A=%s Bnew=%s Bold=%s accepted=%s target=%s",
                            dtsc.cycle,
                            effective_step,
                            dtsc.joint_displacement["joint"],
                            event["a_winner"],
                            event["new_loss_b"],
                            event["old_loss_b"],
                            event["accepted"],
                            event["target"],
                        )
                    dtsc.begin_interval(student.module, effective_step, advance=True)
                    close_iterator(label_iter)
                    label_iter, label_generator = dynamic_loader()
                    special = True
            if special or effective_step % args.save_every == 0:
                save_full(epoch, i + 1)
            if rank == 0:
                writer.add_scalar("train/loss_all", loss.item(), iters)
                writer.add_scalar("train/loss_x", supervised_loss.item(), iters)
                writer.add_scalar("train/loss_s", mean_unsupervised_loss.item(), iters)
                writer.add_scalar("train/mask_ratio", mask_ratio, iters)
                if effective_step > warmup:
                    writer.add_scalar("distance/joint", observed_distance, iters)
                if i % cfg.get("log_interval", 10) == 0:
                    logger.info(
                        "Iters: %d, LR: %.7f, Total loss: %.3f, Loss x: %.3f, Loss s: %.3f, Mask ratio: %.3f, D: %.6f",
                        i,
                        lr,
                        total_loss.avg,
                        total_loss_x.avg,
                        total_loss_s.avg,
                        total_mask_ratio.avg,
                        observed_distance if effective_step > warmup else 0.0,
                    )
        close_iterator(unlabeled_iter)
        if effective_step < warmup:
            close_iterator(label_iter)
        eval_mode = "sliding_window" if cfg["dataset"] == "cityscapes" else "original"
        student_miou, iou_class = evaluate(student, valloader, eval_mode, cfg, multiplier=14)
        teacher_miou, iou_class_ema = evaluate(teacher, valloader, eval_mode, cfg, multiplier=14)

        if rank == 0:
            for cls_idx, iou in enumerate(iou_class):
                logger.info(
                    "***** Evaluation ***** >>>> Class [{:} {:}] IoU: {:.2f}, "
                    "EMA: {:.2f}".format(
                        cls_idx, CLASSES[cfg["dataset"]][cls_idx], iou, iou_class_ema[cls_idx]
                    )
                )
            logger.info(
                "***** Evaluation {} ***** >>>> MeanIoU: {:.2f}, EMA: {:.2f}\n".format(
                    eval_mode, student_miou, teacher_miou
                )
            )

            writer.add_scalar("eval/mIoU", student_miou, epoch)
            writer.add_scalar("eval/mIoU_ema", teacher_miou, epoch)
            for i, iou in enumerate(iou_class):
                writer.add_scalar("eval/%s_IoU" % (CLASSES[cfg["dataset"]][i]), iou, epoch)
                writer.add_scalar(
                    "eval/%s_IoU_ema" % (CLASSES[cfg["dataset"]][i]), iou_class_ema[i], epoch
                )

        is_best = student_miou >= previous_best
        is_best_ema = teacher_miou >= previous_best_ema

        previous_best = max(student_miou, previous_best)
        previous_best_ema = max(teacher_miou, previous_best_ema)
        if student_miou == previous_best:
            best_epoch = epoch
        if teacher_miou == previous_best_ema:
            best_epoch_ema = epoch

        if rank == 0:
            if is_best:
                atomic_torch_save(
                    {
                        "model": student.state_dict(),
                        "model_ema": teacher.state_dict(),
                        "epoch": epoch,
                        "mIoU": student_miou,
                        "mIoU_ema": teacher_miou,
                        "config": cfg,
                    },
                    os.path.join(args.save_path, "best.pth"),
                )
            ema_checkpoint = {
                "model_ema": teacher.state_dict(),
                "epoch": epoch,
                "mIoU_ema": teacher_miou,
                "seed": args.seed,
                "config": cfg,
            }
            if is_best_ema:
                atomic_torch_save(ema_checkpoint, os.path.join(args.save_path, "best_ema.pth"))

            epoch_number = epoch + 1
            milestone_epochs = {1, 5, 10, 20, 30, 40, 50, cfg["epochs"]}
            if epoch_number in milestone_epochs:
                milestone_dir = os.path.join(args.save_path, "milestones")
                os.makedirs(milestone_dir, exist_ok=True)
                atomic_torch_save(
                    ema_checkpoint,
                    os.path.join(milestone_dir, "ema_epoch_{:03d}.pth".format(epoch_number)),
                )
            if epoch_number == cfg["epochs"]:
                atomic_torch_save(ema_checkpoint, os.path.join(args.save_path, "final_ema.pth"))

        # Advance the restart cursor only after saving best and milestone weights.
        save_full(epoch + 1, 0)
    close_iterator(label_iter)
    if rank == 0:
        atomic_json(
            {
                "state": "complete",
                "effective_step": effective_step,
                "previous_best": previous_best,
                "previous_best_ema": previous_best_ema,
                "completed_cycles": dtsc.cycle,
                "accepted_count": afs.accepted_count,
                "final_unfinished_cycle_updates": dtsc.progress,
                "final_unfinished_distance": dtsc.joint_displacement,
            },
            os.path.join(args.save_path, "status.json"),
        )
        writer.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
