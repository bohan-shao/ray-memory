# Geometry-guided memory for video world models

[A40 timing protocol](profiling/README.md) · The original study follows below.

This is a small, controlled inference study using the public [Echo-Memory](https://arxiv.org/abs/2606.09803) context_k1 checkpoint and an adaptation of [RayMem](https://arxiv.org/abs/2612.13043). Read [REPORT.md](REPORT.md) for the Chinese results. The experiment deliberately isolates camera rotation at a fixed center. It makes no claim of measuring long rollouts, training a world model, or reproducing either paper's numbers.

## Reproducibility

Run all commands from the directory containing geometry.py. The experiment package contains the exact 15 tone-mapped PNGs and source URLs. Regenerating PNGs with panoramas.py is optional. If regenerating, verify the names and order of all 15 scenes against panos/sources.json before measuring. Slots 0 and 1 were reserved for pilots. All subsequent slots 2 through 14 are scored.

The original seven-strategy comparison used PyTorch 2.10.0 with CUDA 12.8 on a single NVIDIA A40. Use an appropriate CUDA build and install requirements-gpu.txt. The compact runner reads the upstream DiT and UMT5 weights into host memory, verifies SHA-256, and loads strict state dictionaries. It uses the same prompt for all scenes. Paths, pinned revisions and checksums are in weights.tsv. No model weights are bundled. The shell helper requires GNU coreutils and curl. An internet connection is needed for missing models. A local copy at weights/<name> is used if present. The T5 encoder and DiT need about 11.36 and 3.41 GB of downloads respectively.

```bash
bash fetch.sh
python encode.py
python inference.py --save --start 2 --end 15 --out main --steps 20 --cfg 1 --seeds 1701 2903
python bank_run.py
python reversed_rt.py --seed 1701
python reversed_rt.py --seed 2903
```

For a Slurm cluster, adjust the partition and resource settings in gpu.sh and set PYTHON to the absolute interpreter path. Replace each Python invocation with sbatch gpu.sh followed by the script name and arguments, waiting for encode.py to finish before sampling. The runners skip existing results. Use a clean directory for any changed settings. The final version factors the common sampling loop into sample_context and separates history rendering into observed. Job 60241 used the equivalent inline loop.

For the initial failed 256×144 pilot use ECHO_SIZE=256,144,17 python inference.py --save --cfg 5 --steps 16 with no other overrides. The follow-up calibrate.py uses the first scene at 432×240. In the reported runs ECHO_SIZE must be unset.

## Local evaluation

Install requirements-metrics.txt with a matching torchvision build. The original run computed RGB metrics in OpenCV 5.0.0 with NumPy 2.5.4 and Pillow 12.3.0. LPIPS used torch 2.14.1 and torchvision 0.29.1 on Apple MPS. LPIPS downloads SqueezeNet 1.1 on first use. The generated videos are for inspection. Statistics use native, losslessly stored RGB arrays.

```bash
python check_geometry.py
python evaluate.py
python perceptual.py
python evaluate.py --reversed
python perceptual.py --reversed
python aggregate.py
python compare.py
python compare.py --reversed
```

The main and bank folders contain 26 NPZ files each. The reversed_rt folder contains 26. np.load with allow_pickle=False reads per-method uint8 arrays of shape (17,240,432,3) and a JSON metadata string. The original run can be checked with sha256sum -c results/sha256.txt and sha256sum -c results_reversed/sha256.txt. Results can also be inspected directly in comparison.csv, all_metrics.csv, frames.csv, inputs.csv, and contrasts.csv in the corresponding result folder. The column difference is the first method minus the named baseline. report-level CIs resample 13 paired scenes, averaging seeds inside each scene before resampling. These are exploratory comparisons with no multiplicity correction.

## Credits and scope

- Wayne King et al., [Echo-Memory](https://github.com/Echo-Team-Joy-Future-Academy-JD/Echo-Memory/tree/194be716aedaa84d9bd377740d6e6d9c32a309cb), commit 194be716aedaa84d9bd377740d6e6d9c32a309cb. The echo directory includes selected model modules and the flow scheduler from DiffSynth in that repository. action.py extracts the action-MLP and transformer block from env/loop_utils.py with local imports. See echo/LICENSE (CC BY 4.0) and echo/CITATION.cff. This project's custom sampling, memory adapters and evaluation are independent of the authors. [Public checkpoint](https://huggingface.co/Echo-Team/Echo-Memory) and [Wan2.1 assets](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) retain their respective terms.
- Leyan Chen et al., [RayMem](https://arxiv.org/html/2612.13043v1). raybank.py implements common-center ray deduplication and a custom nearest-ray readout for a single Echo slot. No RayMem code, training weights, KV cache or teacher-forcing training are used.
- [Poly Haven HDRIs](https://polyhaven.com/hdris) under [CC0](https://polyhaven.com/license). See panos/sources.json for source files and hashes. Reference views are virtual, rendered from real still panoramas.
- Richard Zhang et al., [LPIPS](https://github.com/richzhang/PerceptualSimilarity), version 0.1 calibrated SqueezeNet.

## Demo assets

The demo uses a vertical WebP filmstrip for each clip and CSV measurements from the full-resolution samples. Rebuild with `python build_demo.py` after evaluating both conventions. No GPU is needed to browse the checked-in results. The original experiment writes 78 lossless NPZ archives. The budget follow-up writes 26 more. Checksums describe the original experiment, and can differ across GPU builds.

## Paired budget follow-up

The budget sweep covers the same 13 held-out panoramas (indices 2–14) and both noise seeds (1701 and 2903) under reversed yaw. For each scene, take a fixed permutation of the 3,290 merged indices with NumPy seed 37. Its first 810, 1,620 and 2,430 entries form nested subsets. Restore index order within each subset before nearest-ray retrieval. The query still reads 1,620 cells and may select one source cell more than once.

The three additional budgets share a batch with identical noise. The 3,290 and 8,100 controls come from the original reversed-yaw run, matched by scene and inference seed. The budget sweep therefore has 78 new predictions and 52 reused predictions. Batch shape differs between the extra predictions and the controls. The experiment tests a single thinning pattern.

1. After encoding text, run `python budget_run.py` in the GPU environment. Completed scene/seed archives in `budget/` are skipped. Use a fresh directory if you change the model or settings.
2. Run `python budget_metrics.py budget` in the metrics environment with NumPy, Pillow, OpenCV, PyTorch, LPIPS and torchvision. This reads the lossless outputs, writes `results_reversed/budgets.csv`, exports 78 compressed WebP strips and rebuilds the chart. For output still being transferred atomically, add `--wait 600` to wait up to ten minutes per missing archive.
3. To rebuild just the chart data and paired uncertainty estimates from the published CSV, run `python budget_summary.py`. For each metric, average the two seeds per panorama and subtract the full-pool score on that panorama. Resample the 13 panorama indices with replacement 20,000 times (seed 617). The 2.5th and 97.5th percentiles of the resampled means form the reported intervals. Treat them as exploratory, with no adjustment for multiple comparisons.
4. Run `python build_rays.py` to export the five history frames and cell provenance maps used by the full and merged pool views. Run `python verify_results.py` with the Python standard library to check coverage, controls and chart values.
