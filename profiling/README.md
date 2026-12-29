# Profiling the ray reader

Run from the repository root with NumPy to check the released data.

```sh
(cd profiling && python report.py)
```

For new trials, follow [the GPU setup](../REPRODUCE.md) through text encoding in a fresh checkout. Use an empty server directory. Run from the repository root.

```sh
mkdir -p server
PYTHONPATH=. OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OUTPUT=server python profiling/bench.py
python profiling/report.py
```

A40, PyTorch 2.10.0+cu128, Echo-Memory context_k1, reversed yaw, seed 1701, 20 steps, CFG 1, batch one, 17 frames at 432 × 240. CPU search includes filtering and index construction. Five repeats per panorama after warm-up, then the median of 13 scene medians. All scenes use the same camera geometry.

After warming up on scene 0, we shuffled budgets within scenes 2, 5, 8, 11 and 14, one trial per pair. Retrieval includes CPU lookup, index transfer and GPU gather. Total time adds VAE encoding of five views, sampling, decoding and output transfer. CUDA synchronization brackets each stage. Setup, text encoding and panorama rendering are excluded. Peak PyTorch allocation includes resident models. For 2,430 minus 8,100 candidates, paired total-time differences ranged from −8.58 to +14.72 ms. Five pairs give little evidence of an overall speedup.

After timing the original pipeline, we separately allocated packed BF16 features. At 2,430 records, this buffer used 77,824 bytes versus 259,584 for 8,100. Index storage is excluded. Readouts matched exactly in all trials. Packing was tested separately and did not reduce the measured pipeline peak.
