"""Check both yaw conventions, matched controls, per-clip scores and website assets."""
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
methods = {810: 'budget810', 1620: 'budget1620', 2430: 'budget2430',
           3290: 'latent_merge', 8100: 'latent_full'}
metrics = ('psnr', 'ssim', 'lpips')
pairs = {(i, seed) for i in range(2, 15) for seed in (1701, 2903)}
assert len(rows) == len(pairs) * len(methods) == 130
lines = Path('assets/budgets.js').read_text().splitlines()
charts, clips = [json.loads(line.split('=', 1)[1].strip().rstrip(';')) for line in lines]
assert [v[0] for v in charts] == list(methods)
assert set(clips) == {f'{i}-{s}' for i, s in pairs}
controls = {(int(r['index']), int(r['seed']), r['method']): r for r in data}
means = {}
for j, (size, *values) in enumerate(charts):
    subset = [r for r in rows if int(r['records']) == size]
    assert {(int(r['index']), int(r['seed'])) for r in subset} == pairs
    assert len(values) == 3
    for metric, value in zip(metrics, values):
        means[size, metric] = statistics.mean(float(r[metric]) for r in subset)
        assert math.isclose(means[size, metric], value)
    for row in subset:
        i, seed = int(row['index']), int(row['seed'])
        scores = [float(row[m]) for m in metrics]
        assert all(map(math.isfinite, scores))
        assert scores == clips[f'{i}-{seed}'][j]
        method = methods[size]
        if size >= 3290:
            assert scores == [float(controls[i, seed, method][m]) for m in metrics]
        file = Path(f'assets/reversed-{seed}-{i}-{method}.webp')
        assert file.stat().st_size > 12 and file.read_bytes()[8:12] == b'WEBP'

contrasts = load('results_reversed/budget_contrasts.csv')
assert {(int(r['records']), r['metric']) for r in contrasts} == {
    (n, m) for n in methods if n != 8100 for m in metrics}
for r in contrasts:
    m = r['metric']
    assert int(r['scenes']) == 13 and int(r['reference']) == 8100
    assert math.isclose(float(r['difference']), means[int(r['records']), m] - means[8100, m], abs_tol=1e-12)
    assert float(r['low']) <= float(r['high'])
print('Verified 364 original clips, 130 budget scores, paired controls and 12 interval estimates.')
