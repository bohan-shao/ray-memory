"""Check the complete headline comparisons and the smaller paired budget experiment."""
import csv
import json
import math
import statistics
from pathlib import Path


def load(file):
    with Path(file).open() as f:
        return list(csv.DictReader(f))


for folder, expected in [('results', 10), ('results_reversed', 146)]:
    data = [r for r in load(folder + '/all_metrics.csv') if r['method'] not in ('direct', 'freeze')]
    assert len(data) == len({(r['index'], r['seed'], r['method']) for r in data}) == 182
    assert sum(float(r['correct_sign']) for r in data) == expected
    for row in data:
        assert Path("assets/{}-{}-{}-{}.webp".format(
            'original' if folder == 'results' else 'reversed', row['seed'], row['index'], row['method'])).exists()

psnr = {k: statistics.mean(float(r['psnr']) for r in data if r['method'] == k)
        for k in ('latent_full', 'latent_merge')}
assert round(psnr['latent_full']-psnr['latent_merge'], 2) == 0.11
rows = load('results_reversed/budgets.csv')
assert len(rows) == 40
charts = json.loads(Path('assets/budgets.js').read_text().split('=', 1)[1].strip().rstrip(';'))
assert [v[0] for v in charts] == [810, 1620, 2430, 3290, 8100]
for size, *values in charts:
    subset = [r for r in rows if int(r['records']) == size]
    assert {(int(r['index']), int(r['seed'])) for r in subset} == {
        (i, s) for i in range(2, 6) for s in (1701, 2903)}
    assert len(values) == 3
    for metric, value in zip(('psnr', 'ssim', 'lpips'), values):
        assert math.isclose(statistics.mean(float(r[metric]) for r in subset), value)
print('Verified both 182-clip conventions, paired controls and all budget chart values.')
