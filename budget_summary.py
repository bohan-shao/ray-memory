"""Summarize matched clips and bootstrap paired differences over panoramas."""
import csv
import json
from pathlib import Path

import numpy as np

SIZES = (810, 1620, 2430, 3290, 8100)
INDICES = tuple(range(2, 15))
SEEDS = (1701, 2903)
METRICS = ("psnr", "ssim", "lpips")


def summarize(path):
    with path.open() as source:
        rows = list(csv.DictReader(source))
    keys = [(int(row["index"]), int(row["seed"]), int(row["records"])) for row in rows]
    expected = [(i, seed, n) for i in INDICES for seed in SEEDS for n in SIZES]
    if sorted(keys) != expected:
        raise ValueError("Expected exactly one measurement per scene, seed and budget")
    values = {k: [float(row[m]) for m in METRICS] for k, row in zip(keys, rows)}
    scores = np.array([values[k] for k in expected]).reshape(len(INDICES), len(SEEDS), len(SIZES), 3)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite score")
    by_scene = scores.mean(axis=1)
    means = [[n, *v] for n, v in zip(SIZES, by_scene.mean(axis=0))]
    rng = np.random.default_rng(617)
    draw = rng.integers(len(INDICES), size=(20000, len(INDICES)))
    with path.with_name("budget_contrasts.csv").open("w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["records", "reference", "metric", "difference", "low", "high", "scenes"])
        for j, n in enumerate(SIZES[:-1]):
            diff = by_scene[:, j] - by_scene[:, -1]
            lo, hi = np.percentile(diff[draw].mean(axis=1), (2.5, 97.5), axis=0)
            for metric, avg, low, high in zip(METRICS, diff.mean(axis=0), lo, hi):
                writer.writerow([n, SIZES[-1], metric, avg, low, high, len(INDICES)])
    clips = {f"{i}-{s}": scores[a, b].tolist() for a, i in enumerate(INDICES)
             for b, s in enumerate(SEEDS)}
    with Path("assets/budgets.js").open("w") as out:
        for label, result in [("budgets", means), ("budgetClips", clips)]:
            out.write(f"const {label} = " + json.dumps(result, separators=(",", ":")) + ";\n")
    for n, psnr, ssim, lpips in means:
        print(f"{n:>5}  {psnr:.4f}  {ssim:.5f}  {lpips:.5f}")


if __name__ == "__main__":
    summarize(Path("results_reversed/budgets.csv"))
