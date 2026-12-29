# Ray-indexed memory for video world models

[**Interactive demo**](https://bohan-shao.github.io/ray-memory/) · [**Five memory budgets**](https://bohan-shao.github.io/ray-memory/#budgets) · [Methods and reproduction](REPRODUCE.md) · [中文实验报告](REPORT.md) · [Per-clip results](results_reversed/all_metrics.csv)

How much history can a video model discard when the camera turns back? I adapted the common-center case of [RayMem](https://arxiv.org/abs/2612.13043) to the single context slot of the pretrained [Echo-Memory](https://huggingface.co/Echo-Team/Echo-Memory) model. Five historical views provide 8,100 Wan VAE latent cells. The reader drops repeated observations along matching rays and retrieves visible cells for a virtual camera. No depth estimate or training step is required.

[![Example from the 13-scene benchmark, with seven model outputs, reference and direct projection](results_reversed/scene_05.jpg)](https://bohan-shao.github.io/ray-memory/)

## Where does a smaller pool save time?

On an NVIDIA A40, reducing the pool from 8,100 to 2,430 records cut median retrieval latency **61.7%**. Retrieval took only 0.21% of full-pool inference. A 17-frame clip still took about 6.4 s. The original reader keeps all history features allocated.

| Candidates | Retrieval (ms) | Inference (ms) | Peak allocated (GiB) |
|---:|---:|---:|---:|
| 810 | 3.52 | 6,415.0 | 4.47 |
| 1,620 | 4.21 | 6,409.2 | 4.47 |
| 2,430 | 5.26 | 6,412.7 | 4.47 |
| 3,290 | 6.04 | 6,414.9 | 4.47 |
| 8,100 | 13.71 | 6,417.1 | 4.47 |

[Explore A40 timings](https://bohan-shao.github.io/ray-memory/#performance) · [25 trials](profiling/server/gpu.jsonl) · [Paired statistics](profiling/server/summary.csv) · [Protocol](profiling/README.md)

## Candidate counts and quality

| Stage | Candidate records | Reduction vs. full pool |
|---|---:|---:|
| Full pool | 8,100 | — |
| Ray merging | 3,290 | 59.4% |
| Merging and subsampling | 2,430 | 70.0% |

At 2,430 records, PSNR was 0.071 dB lower and LPIPS 0.0191 higher than the full pool. All runs still read 1,620 cells. Record count alone does not measure GPU memory or latency. [Inspect the trade-off](https://bohan-shao.github.io/ray-memory/#budgets).

## Try the viewer

1. In the [viewer](https://bohan-shao.github.io/ray-memory/), press **Compare yaw signs**. Scrub the same scene and seed to see how motion changes when both conditioning rotations are negated.
2. Under **Inside the memory frame**, select a historical image. Each highlighted cell identifies an actual retrieval from that view. Switching pools recomputes which source is highlighted using the saved lookup maps.
3. In [Memory budget and quality](https://bohan-shao.github.io/ray-memory/#budgets), play all five budgets alongside the reference. Pick a scene, seed and metric to compare one clip with the overall mean.

## What changed

- **59.4% fewer candidates.** The same camera path produced 3,290 retained records per scene. Compared with keeping all records, mean PSNR fell by 0.11 dB under the reversed yaw convention. Both variants read 1,620 cells per clip. Record count measures storage in the logical pool. See the separate A40 measurements above.
- **The camera convention changed the conclusion.** I noticed that many videos moved in the opposite direction to the reference. Reversing both target and history yaw signs raised estimated direction agreement from 10/182 to 146/182. A 1.88 dB RGB fusion advantage over the recent-frame baseline became a −0.09 dB difference (paired 95% interval −1.03 to +0.83 dB). Both experiments are reported because the second was a post-hoc diagnostic.
- **Motion needs a separate check.** Repeating a single reprojected image achieves 20.97 dB while never moving. This is a short, static, pure-rotation test. It does not establish long-horizon consistency or generalization to translation or dynamic scenes.

| Reversed yaw, mean across scenes | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| Most recent view | 16.99 | 0.5623 | 0.2936 |
| RGB ray fusion | 16.89 | 0.5570 | 0.3241 |
| Full latent pool | 16.88 | 0.5542 | 0.3234 |
| Merged latent pool | 16.78 | 0.5425 | 0.3294 |

## How far can the pool shrink?

The [five-budget comparison](https://bohan-shao.github.io/ray-memory/#budgets) covers all 13 held-out panoramas with two noise seeds under reversed yaw. Each condition reads 1,620 cells, allowing repeats. The three smallest pools are nested subsets of the 3,290 merged records.

| Records | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | Δ PSNR vs. 8,100 [95% CI] (dB) |
|---:|---:|---:|---:|---:|
| 810 | 16.49 | 0.5301 | 0.3892 | -0.397 [-0.732, -0.093] |
| 1,620 | 16.65 | 0.5434 | 0.3618 | -0.231 [-0.527, -0.018] |
| 2,430 | 16.81 | 0.5473 | 0.3425 | -0.071 [-0.185, +0.032] |
| 3,290 | 16.78 | 0.5425 | 0.3294 | -0.106 [-0.229, +0.004] |
| 8,100 | 16.88 | 0.5542 | 0.3234 | — |

**At 2,430 records, the model retained 30% of the full pool.** Mean PSNR fell by 0.071 dB, with a paired interval spanning zero. LPIPS increased by 0.0191 (95% interval +0.0123 to +0.0263), indicating worse perceptual similarity. At 810 records, the gap widened to 0.397 dB and 0.0659 LPIPS. A small PSNR change alone can hide a loss in perceptual quality.

Of the 130 clips, 78 come from the three smaller pools and 52 are matched controls from the original study. Batch sizes differ between the two runs. The intervals resample 13 paired scenes after averaging the two seeds per scene. They describe one fixed sampling pattern on static panoramas with pure camera rotation.

[Per-clip measurements](results_reversed/budgets.csv) · [Paired differences for all metrics](results_reversed/budget_contrasts.csv) · [Generation](budget_run.py) · [Scoring](budget_metrics.py) · [Bootstrap](budget_summary.py)

## Inspect the experiment

The [viewer](https://bohan-shao.github.io/ray-memory/) compares precomputed frames across 13 held-out panoramas, seven memory strategies, two noise seeds and two yaw conventions. This yields 364 model clips, each 17 frames at 432 × 240. The viewer loads compressed frames on demand. All metrics were computed from lossless outputs.

- [Geometry and RGB baselines](geometry.py) · [Latent record pool](raybank.py) · [Sampling loop](inference.py)
- [Original convention](results/comparison.csv) · [Reversed convention](results_reversed/comparison.csv) · [Paired contrasts](results_reversed/contrasts.csv) · [Effect of yaw](results_reversed/rt_effect.csv)
- Run `python verify_results.py` with Python 3.10+ to audit the published tables. Run `python check_geometry.py` with NumPy and Pillow for CPU-only checks. To open the viewer locally run `python -m http.server 8000` and visit http://localhost:8000/. See [REPRODUCE.md](REPRODUCE.md) for GPU inference and evaluation.

## Credits

Independent inference study by [Bohan Shao](https://bohan-shao.github.io/). Selected Echo-Memory modules are included under [CC BY 4.0](echo/LICENSE) with [attribution and modifications](REPRODUCE.md#credits-and-scope). The RayMem-inspired implementation is limited to co-located cameras with a custom nearest-ray readout. Panorama inputs are from [Poly Haven](panos/sources.json) under [CC0](https://polyhaven.com/license). Model weights are separate downloads.
