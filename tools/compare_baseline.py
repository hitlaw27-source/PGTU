"""Compare complete, epoch-aligned validation logs from two experiments."""

import argparse
import csv
from pathlib import Path
import re

PATTERN = re.compile(r"MeanIoU:\s*([0-9.]+), EMA:\s*([0-9.]+)")
FIELDS = [
    "step",
    "epoch",
    "baseline_student_mIoU",
    "baseline_ema_mIoU",
    "pgtu_student_mIoU",
    "pgtu_teacher_mIoU",
    "student_delta",
    "ema_delta",
]


def metrics(path):
    rows = PATTERN.findall(path.read_text(encoding="utf-8"))
    if not rows:
        raise ValueError(f"No MeanIoU/EMA entries in {path}")
    return [(float(student), float(teacher)) for student, teacher in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("pgtu", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps-per-epoch", type=int, required=True)
    args = parser.parse_args()
    reference = metrics(args.baseline)
    results = metrics(args.pgtu)
    if len(reference) != len(results) or args.steps_per_epoch < 1:
        parser.error("Use equal epoch counts and a positive step count.")
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for epoch, ((bs, bt), (ps, pt)) in enumerate(zip(reference, results), 1):
            writer.writerow(
                [
                    epoch * args.steps_per_epoch,
                    epoch,
                    bs,
                    bt,
                    ps,
                    pt,
                    round(ps - bs, 4),
                    round(pt - bt, 4),
                ]
            )


if __name__ == "__main__":
    main()
