"""Validate dataset splits, prepare labeled-mask statistics and start one run."""

from pathlib import Path
import argparse
import json
import subprocess
import sys

import numpy as np
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parent
CONFIGS = {p.stem: p for p in sorted((ROOT / "configs").glob("*.yaml"))}
SIZES = {"pascal": (10582, 1449), "cityscapes": (2975, 500)}


def read_pairs(path):
    lines = path.read_text(encoding="utf8").splitlines()
    if any(len(line.split()) != 2 for line in lines):
        raise ValueError(f"Expected two paths per row in {path}")
    images = {row.split()[0] for row in lines}
    if len(images) != len(lines):
        raise ValueError(f"Repeated image in {path}")
    return lines, images


def inspect_split(key):
    cfg = yaml.safe_load(CONFIGS[key].read_text())
    ds, n = cfg["dataset"], cfg["labeled_count"]
    total, validation = SIZES[ds]
    folder = ROOT / "splits" / ds / str(n)
    labeled, a = read_pairs(folder / "labeled.txt")
    unlabeled, b = read_pairs(folder / "unlabeled.txt")
    val, c = read_pairs(folder.parent / "val.txt")
    if (len(a), len(b), len(c)) != (n, total - n, validation) or a & b or (a | b) & c:
        raise ValueError(f"Incorrect split counts or overlapping images in {key}")
    steps = len(b) // cfg["batch_size"]
    if 5 * steps <= 500:
        raise ValueError("Warm-up is too short for displacement calibration")
    print(
        f"{key:18} labeled={n:4} unlabeled={len(b):5} val={len(c):4} steps={steps*cfg['epochs']}",
        flush=True,
    )
    return cfg, folder, labeled, unlabeled, val


def histogram(root, labeled, nclass):
    rows = []
    for pair in labeled:
        path = root / pair.split()[1]
        with Image.open(path) as im:
            mask = np.asarray(im)
        if mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer):
            raise ValueError(f"Expected a single-channel class-index mask at {path}")
        valid = mask[mask != 255]
        if valid.size and (valid.min() < 0 or valid.max() >= nclass):
            raise ValueError(f"Unexpected label ID at {path}. Check train IDs.")
        rows.append(np.bincount(valid.astype(np.int64), minlength=nclass).tolist())
    absent = np.flatnonzero(np.sum(rows, axis=0) == 0)
    if absent.size:
        raise ValueError(f"Classes absent from the labeled split: {absent.tolist()}")
    return {"ids": labeled, "pixel_counts": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=[*CONFIGS, "all"])
    parser.add_argument(
        "--check", action="store_true", help="Check manifests without images or CUDA"
    )
    parser.add_argument(
        "--prepare-only", action="store_true", help="Check data and compute mask statistics"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume and (args.check or args.prepare_only):
        parser.error("--resume applies only to training.")
    if not 0 <= args.seed < 2**32:
        parser.error("Use an integer seed from 0 through 4294967295.")
    if args.split == "all" and not args.check:
        parser.error("Use all only with --check. Select one split for training.")
    for key in (CONFIGS if args.split == "all" else [args.split]):
        cfg, folder, labeled, unlabeled, val = inspect_split(key)
        if args.check:
            continue
        out = ROOT / "runs" / key / f"seed_{args.seed}"
        checkpoint = out / "latest.pth"
        if args.resume and not checkpoint.is_file():
            parser.error(f"No checkpoint found at {checkpoint}")
        if not args.resume and not args.prepare_only and checkpoint.exists():
            parser.error("This run already exists. Use --resume or choose a different seed.")
        data = ROOT / cfg["data_root"]
        for rows, masks in ((labeled, True), (unlabeled, False), (val, True)):
            for pair in rows:
                for part in pair.split()[: 2 if masks else 1]:
                    if not (data / part).is_file():
                        raise FileNotFoundError(data / part)
        if not args.prepare_only:
            weights = ROOT / "pretrained" / (cfg["backbone"] + ".pth")
            if not weights.is_file():
                raise FileNotFoundError(weights)
            import torch

            if not torch.cuda.is_available():
                parser.error(
                    "Training requires CUDA. Use --prepare-only to check the dataset on CPU."
                )
        stats = out / "histograms.json"
        content = json.dumps(histogram(data, labeled, cfg["nclass"])).encode("utf8")
        if checkpoint.exists():
            if not stats.exists() or stats.read_bytes() != content:
                parser.error(
                    "The saved mask counts are missing or differ from this dataset. The run was left untouched."
                )
        else:
            out.mkdir(parents=True, exist_ok=True)
            temporary = stats.with_suffix(".tmp")
            temporary.write_bytes(content)
            temporary.replace(stats)
        if args.prepare_only:
            print(f"Validated data and mask counts for {key}.")
            continue
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=1",
            "train_pgtu.py",
            "--config",
            str(CONFIGS[key]),
            "--save-path",
            str(out),
            "--labeled-id-path",
            str(folder / "labeled.txt"),
            "--unlabeled-id-path",
            str(folder / "unlabeled.txt"),
            "--histograms",
            str(stats),
            "--seed",
            str(args.seed),
        ]
        if args.resume:
            cmd.append("--resume-only")
        subprocess.run(cmd, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
