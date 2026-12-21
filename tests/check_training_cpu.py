"""Run in a separate Python process from the repository root. Synthetic CPU integration check."""

import os, sys, tempfile, json, logging
from pathlib import Path
from unittest.mock import Mock
import torch, yaml
from torch import nn
import train_pgtu as t
import scalar_log

if __name__ == "__main__":
    torch.set_num_threads(1)
    os.environ["LOCAL_RANK"] = "0"
    logging.disable(logging.INFO)

    class Tiny(nn.Module):
        def __init__(self, **kw):
            super().__init__()
            self.backbone = nn.Conv2d(3, 4, 1)
            self.head = nn.Conv2d(4, cfg["nclass"], 1)

        def forward(self, x, comp_drop=False):
            return self.head(self.backbone(x))

    class Wrapper(nn.Module):
        def __init__(self, m, **kw):
            super().__init__()
            self.module = m

        def forward(self, *a, **kw):
            return self.module(*a, **kw)

    x = torch.ones(3, 2, 2)
    mask = torch.zeros(2, 2, dtype=torch.long)

    def image(self, i):
        if self.mode == "train_u":
            return x, x, x, mask, mask, mask
        return x, mask

    t.SemiDataset.__getitem__ = image
    t.DPT = Tiny
    nn.Module.cuda = lambda self, *a: self
    torch.Tensor.cuda = lambda self, *a: self
    nn.parallel.DistributedDataParallel = Wrapper
    t.setup_distributed = lambda **kw: (0, 1)
    t.dist.get_rank = lambda: 0
    t.dist.get_world_size = lambda: 1
    t.dist.all_gather_object = lambda seq, obj: seq.__setitem__(0, obj)
    t.dist.destroy_process_group = t.dist.barrier = lambda: None
    loader = t.DataLoader
    t.DataLoader = lambda *a, **kw: loader(*a, **dict(kw, num_workers=0, pin_memory=False))
    t.evaluate = lambda *a, **kw: (0.0, [0.0] * cfg["nclass"])
    t.AnchorFusionSelection.evaluation_image = lambda self, i: (x[None], mask[None], (2, 2))
    scalar_log.open_writer = lambda path: Mock()
    load = torch.load
    torch.load = lambda f, *a, **kw: (
        Tiny().backbone.state_dict() if str(f).startswith("./pretrained") else load(f, *a, **kw)
    )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        from run import inspect_split

        key = sys.argv[1] if len(sys.argv) > 1 else "voc_366"
        cfg, split, labeled, unlabeled, _ = inspect_split(key)
        steps = len(unlabeled) // cfg["batch_size"]
        warm = steps * 5
        replay = (warm // 100 + 1) * 100
        stats = path / "histograms.json"
        stats.write_text(
            json.dumps({"ids": labeled, "pixel_counts": [[1] * cfg["nclass"] for _ in labeled]})
        )
        cfg["epochs"] = 6
        (path / "cfg.yml").write_text(yaml.safe_dump(cfg))
        sys.argv = [
            "train_pgtu.py",
            "--config",
            str(path / "cfg.yml"),
            "--save-path",
            directory,
            "--histograms",
            str(stats),
            "--labeled-id-path",
            str(split / "labeled.txt"),
            "--unlabeled-id-path",
            str(split / "unlabeled.txt"),
        ]
        save = t.atomic_torch_save

        def capture(obj, filename):
            save(obj, filename)
            if obj.get("effective_step") == replay:
                save(obj, str(path / "replay.pth"))

        t.atomic_torch_save = capture
        t.main()

        def result():
            return load(path / "latest.pth", weights_only=False)

        first = result()
        assert first["effective_step"] == steps * 6 and first["dtsc"]["cycle"] > 0
        assert first["afs"]["initialization_capture_steps"] == [steps * 4 + i for i in (1, 2, 3)]
        assert first["afs"]["initialization"]["snapshot_steps"] == list(
            range(warm - 180, warm + 1, 20)
        )
        assert first["policy"]["evaluation_basis_batches"] == [2, 3]
        assert first["policy"]["postwarmup_ema"] == 0.996
        os.replace(path / "replay.pth", path / "latest.pth")
        t.main()
        second = result()
        for group in ["model", "model_ema"]:
            for n, v in first[group].items():
                assert torch.equal(v, second[group][n]), n
        assert first["dtsc"]["cycle"] == second["dtsc"]["cycle"]
        print(
            "CPU synthetic replay OK",
            first["effective_step"],
            first["dtsc"]["cycle"],
            first["afs"]["initialization"]["step"],
        )
