"""Two CPU/Gloo ranks: snapshots, all-reduced scores, anchor set, target, Teacher and subsets."""

import tempfile
from pathlib import Path
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tests.test_policy import Toy, Fixture, entry
from afs import snapshot, ema_update, AnchorFusionSelection
from dtsc import build_evaluation_subsets


def worker(rank, init, folder):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=Path(init).resolve().as_uri(), rank=rank, world_size=2
    )
    model = Toy((8 + rank,) * 4)
    state = snapshot(model, rank, 2)
    assert state["head"].tolist() == [8.0, 8.0, 8.0, 8.0]
    b = Fixture(folder + f"/rank{rank}")
    b.rank, b.world = rank, 2
    base_score = b.score

    def score(state, indices):
        value = base_score(state, indices)
        wire = torch.tensor([value * (rank + 1), rank + 1], dtype=torch.float64)
        dist.all_reduce(wire)
        return (wire[0] / wire[1]).item()

    b.score = score
    b.candidate((0.5, 0.0, 0.0, 0.5), 0.1, 1.1)
    b.candidate((0.0, 0.5, 0.0, 0.5), 0.2, 0.8)
    b.candidate((0.0, 0.0, 0.5, 0.5), 0.3, 0.7)
    event = b.screening()
    teacher = Toy((0.0,) * 4)
    ema_update(model, teacher, 3191, 3190, b.source)
    classes = [set(range(1, 21)) for _ in range(366)]
    subsets = build_evaluation_subsets(
        classes, [list(range(k * 16, (k + 1) * 16)) for k in range(5)]
    )
    init_afs = AnchorFusionSelection(
        Toy(),
        [f"image{i} mask{i}" for i in range(366)],
        "",
        folder + f"/init{rank}",
        rank=rank,
        world=2,
        classes=classes,
    )
    for k in range(3):
        init_afs.observe_initialization(list(range(k * 16, (k + 1) * 16)), 2553 + k)
    init_afs.warm = [entry((float(i), 0, 0), 3010 + 20 * i) for i in range(10)]

    def init_score(state, indices):
        value = (state["head"][0].item() - 10) ** 2
        wire = torch.tensor([value * (rank + 1), rank + 1], dtype=torch.float64)
        dist.all_reduce(wire)
        return (wire[0] / wire[1]).item()

    init_afs.score = init_score
    initialization = init_afs.initialize(3250)
    boxes = [None, None]
    dist.all_gather_object(
        boxes,
        {
            "event": event,
            "teacher": teacher.head.tolist(),
            "subsets": subsets,
            "initialization": initialization,
            "target": init_afs.target,
        },
    )
    assert boxes[0] == boxes[1]
    assert event["accepted"] and event["winner"]["rank_a"] == 3
    dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        mp.spawn(worker, args=(folder + "/init", folder), nprocs=2, join=True)
    print("CPU two-rank consistency passed", flush=True)
