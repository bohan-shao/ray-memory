"""Score the nested-pool experiment and join paired controls from the earlier run."""
import csv
import json
import sys
from pathlib import Path

import lpips
import numpy as np
import torch

from geometry import scene
from evaluate import measure

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('budget')
torch.set_num_threads(4)
net = lpips.LPIPS(net='squeeze', version='0.1', verbose=False).eval()
rows = []


def tensor(x):
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().float()/127.5-1.


with torch.inference_mode():
    for i in range(2, 6):
        _, meta, truth, _ = scene(i, True)
        for seed in (1701, 2903):
            file = root / f's{i:02d}_{seed}.npz'
            with np.load(file, allow_pickle=False) as data:
                assert set(data.files) == {'810', '1620', '2430'}
                for size in data.files:
                    pred = data[size]
                    assert pred.shape == truth.shape and pred.dtype == np.uint8
                    scores, _, _ = measure(pred, truth, meta['query'])
                    distance = net(tensor(pred), tensor(truth)).mean().item()
                    rows.append([i, seed, int(size), scores['psnr'], scores['ssim'], distance])
        print('Scored scene', i, flush=True)

dest = Path('results_reversed')
for r in csv.DictReader((dest / 'all_metrics.csv').open()):
    size = {'latent_full': 8100, 'latent_merge': 3290}.get(r['method'])
    if size and int(r["index"]) < 6:
        rows.append([int(r['index']), int(r['seed']), size, float(r['psnr']), float(r['ssim']), float(r['lpips'])])
assert len(set(tuple(r[:3]) for r in rows)) == len(rows) == 40
assert np.isfinite(rows).all()
with (dest / 'budgets.csv').open('w') as f:
    writer = csv.writer(f, lineterminator='\n')
    writer.writerow(['index', 'seed', 'records', 'psnr', 'ssim', 'lpips'])
    writer.writerows(sorted(rows))
means = [[size, *np.mean([r[3:] for r in rows if r[2] == size], axis=0).tolist()]
         for size in sorted(set(r[2] for r in rows))]
print(means)
Path('assets/budgets.js').write_text('const budgets = ' + json.dumps(means) + ';\n')
