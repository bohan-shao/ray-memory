"""Score the nested-pool experiment and join paired controls from the earlier run."""
import csv
import json
import argparse
import time
from pathlib import Path

import lpips
import numpy as np
import torch

from geometry import scene
from build_demo import export
from budget_summary import summarize
from evaluate import measure

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('root', nargs='?', type=Path, default=Path('budget'))
parser.add_argument('--wait', type=float, default=0, help='Seconds to wait per missing archive during a live run')
args = parser.parse_args()
root = args.root
torch.set_num_threads(4)
net = lpips.LPIPS(net='squeeze', version='0.1', verbose=False).eval()
rows = []
Path("assets").mkdir(exist_ok=True)


def tensor(x):
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().float()/127.5-1.


with torch.inference_mode():
    for i in range(2, 15):
        _, meta, truth, _ = scene(i, True)
        for seed in (1701, 2903):
            file = root / f's{i:02d}_{seed}.npz'
            deadline = time.monotonic() + args.wait
            while not file.exists() and time.monotonic() < deadline:
                time.sleep(1)
            with np.load(file, allow_pickle=False) as data:
                assert set(data.files) == {'810', '1620', '2430'}
                for size in data.files:
                    pred = data[size]
                    assert pred.shape == truth.shape and pred.dtype == np.uint8
                    export(pred, f'reversed-{seed}-{i}-budget{size}')
                    scores, _, _ = measure(pred, truth, meta['query'])
                    distance = net(tensor(pred), tensor(truth)).mean().item()
                    rows.append([i, seed, int(size), scores['psnr'], scores['ssim'], distance])
        print('Scored scene', i, flush=True)

dest = Path('results_reversed')
for r in csv.DictReader((dest / 'all_metrics.csv').open()):
    size = {'latent_full': 8100, 'latent_merge': 3290}.get(r['method'])
    if size:
        rows.append([int(r['index']), int(r['seed']), size, float(r['psnr']), float(r['ssim']), float(r['lpips'])])
assert len(set(tuple(r[:3]) for r in rows)) == len(rows) == 130
assert np.isfinite(rows).all()
with (dest / 'budgets.csv').open('w') as f:
    writer = csv.writer(f, lineterminator='\n')
    writer.writerow(['index', 'seed', 'records', 'psnr', 'ssim', 'lpips'])
    writer.writerows(sorted(rows))
# Derive the interactive chart and paired comparisons from the saved scores.
summarize(dest / "budgets.csv")
