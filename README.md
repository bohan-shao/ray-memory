# Ray-indexed memory for video world models

[**Interactive demo**](https://bohan-shao.github.io/ray-memory/) · [Methods and reproduction](REPRODUCE.md) · [中文实验报告](REPORT.md) · [Per-clip results](results_reversed/all_metrics.csv)

How much history can a video model discard when the camera turns back? I adapted the common-center case of [RayMem](https://arxiv.org/abs/2612.13043) to the single context slot of the pretrained [Echo-Memory](https://huggingface.co/Echo-Team/Echo-Memory) model. Five historical views provide 8,100 Wan VAE latent cells. The reader drops repeated observations along matching rays and retrieves visible cells for a virtual camera. No depth estimate or training step is required.

[![Example from the 13-scene benchmark, with seven model outputs, reference and direct projection](results_reversed/scene_05.jpg)](https://bohan-shao.github.io/ray-memory/)

## What changed

- **59.4% fewer stored records.** The same camera path produced 3,290 retained records per scene. Compared with keeping all records, mean PSNR fell by 0.11 dB under the reversed yaw convention. Both variants read 1,620 cells per clip. Record count measures storage in the logical pool. GPU memory savings and faster inference were not measured.
- **The camera convention changed the conclusion.** I noticed that many videos moved in the opposite direction to the reference. Reversing both target and history yaw signs raised estimated direction agreement from 10/182 to 146/182. A 1.88 dB RGB fusion advantage over the recent-frame baseline became a −0.09 dB difference (paired 95% interval −1.03 to +0.83 dB). Both experiments are reported because the second was a post-hoc diagnostic.
- **Motion needs a separate check.** Repeating a single reprojected image achieves 20.97 dB while never moving. This is a short, static, pure-rotation test. It does not establish long-horizon consistency or generalization to translation or dynamic scenes.

| Reversed yaw, mean across scenes | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| Most recent view | 16.99 | 0.5623 | 0.2936 |
| RGB ray fusion | 16.89 | 0.5570 | 0.3241 |
| Full latent pool | 16.88 | 0.5542 | 0.3234 |
| Merged latent pool | 16.78 | 0.5425 | 0.3294 |

## Inspect the experiment

The [viewer](https://bohan-shao.github.io/ray-memory/) compares precomputed frames across 13 held-out panoramas, seven memory strategies, two noise seeds and two yaw conventions. This yields 364 model clips, each 17 frames at 432 × 240. The viewer loads compressed frames on demand. All metrics were computed from lossless outputs.

- [Geometry and RGB baselines](geometry.py) · [Latent record pool](raybank.py) · [Sampling loop](inference.py)
- [Original convention](results/comparison.csv) · [Reversed convention](results_reversed/comparison.csv) · [Paired contrasts](results_reversed/contrasts.csv) · [Effect of yaw](results_reversed/rt_effect.csv)
- Run `python check_geometry.py` with NumPy and Pillow for CPU-only checks. To open the viewer locally run `python -m http.server 8000` and visit http://localhost:8000/. See [REPRODUCE.md](REPRODUCE.md) for GPU inference and evaluation.

## Credits

Independent inference study by [Bohan Shao](https://bohan-shao.github.io/). Selected Echo-Memory modules are included under [CC BY 4.0](echo/LICENSE) with [attribution and modifications](REPRODUCE.md#credits-and-scope). The RayMem-inspired implementation is limited to co-located cameras with a custom nearest-ray readout. Panorama inputs are from [Poly Haven](panos/sources.json) under [CC0](https://polyhaven.com/license). Model weights are separate downloads.
