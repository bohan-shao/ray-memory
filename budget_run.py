"""Paired follow-up on three nested subsets of the merged latent pool."""
from pathlib import Path

import numpy as np
import torch

from geometry import H, T, W, observed
from inference import D, models, sample_context
from raybank import bank

BUDGETS = (810, 1620, 2430)


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    output = Path("budget")
    output.mkdir(exist_ok=True)
    net, vae = models()
    texts = torch.load("text.pt", weights_only=True, map_location="cuda")[:2]
    for i in range(2, 15):
        seeds = (1701, 2903)
        if all((output / f"s{i:02d}_{seed}.npz").exists() for seed in seeds):
            continue
        hist, angles, path = observed(i)
        center = path[T // 2]
        images = torch.from_numpy(hist).permute(0, 3, 1, 2)[:, :, None]
        lat = vae.encode((images.float()/127.5-1).to(D), device="cuda")
        records = lat[:, :, 0].permute(0, 2, 3, 1).reshape(-1, 16)
        ctx = []
        for size in BUDGETS:
            ids, stats = bank(angles, center, True, budget=size)
            assert stats["retained"] == size and len(ids) == H * W // 64
            selected = records[torch.as_tensor(ids, device="cuda")]
            ctx.append(selected.reshape(H//8, W//8, 16).permute(2, 0, 1))
        contexts = torch.stack(ctx)[:, :, None]
        for seed in seeds:
            file = output / f"s{i:02d}_{seed}.npz"
            if file.exists():
                continue
            frames = sample_context(net, vae, texts, contexts, [-center]*len(ctx), -path, seed, 20, 1.)
            with file.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(f, **{str(k): v for k, v in zip(BUDGETS, frames, strict=True)})
            file.with_suffix(".tmp").replace(file)
            print(file, flush=True)


if __name__ == "__main__":
    run()
