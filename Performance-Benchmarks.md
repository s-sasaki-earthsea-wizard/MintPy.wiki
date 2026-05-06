# Performance Benchmarks

This page indexes performance benchmarks of `smallbaselineApp.py` on tutorial datasets.
Each entry links to a report committed at a specific revision so the figures stay in
sync with the code that produced them.

> **2026-05-02 history rewrite**: benchmark assets were extracted to a sibling repo
> [`s-sasaki-earthsea-wizard/mintpy-benchmark`](https://github.com/s-sasaki-earthsea-wizard/mintpy-benchmark) (public)
> and the MintPy fork's history was rewritten to remove host-specific paths from older
> log artifacts (see [Issue #3](https://github.com/s-sasaki-earthsea-wizard/MintPy/issues/3)).
> Pre-rewrite SHAs (`85ae4f2`, `8ab560f`, `d1b2459`, `11620f2`, `2c10470`, `a7a6e27`,
> `8b60128`) no longer exist on origin.

## FernandinaSenDT128

Reports live in [`mintpy-benchmark`](https://github.com/s-sasaki-earthsea-wizard/mintpy-benchmark);
"Code under test" SHAs refer to commits in this MintPy fork.

| Date (JST) | Report | Code under test | Highlights |
|---|---|---|---|
| 2026-04-26 | [`report_baseline.md`](https://github.com/s-sasaki-earthsea-wizard/mintpy-benchmark/blob/45dd50e/report_baseline.md) | [`1354ec1a`](https://github.com/s-sasaki-earthsea-wizard/MintPy/commit/1354ec1a) (`main`, identical to upstream) | CPU baseline before GPU work. `invert_network` 43.5% of internal compute. |
| 2026-04-26 | [`report_torch.md`](https://github.com/s-sasaki-earthsea-wizard/mintpy-benchmark/blob/45dd50e/report_torch.md) | [`beca1403`](https://github.com/s-sasaki-earthsea-wizard/MintPy/commit/beca1403) (`perf/invert-network-torch`) | Opt-in torch GPU backend; 1.43× wall-time speedup on SSD vs CPU. |
| 2026-04-26 | [`report_chunk_sweep.md`](https://github.com/s-sasaki-earthsea-wizard/mintpy-benchmark/blob/45dd50e/report_chunk_sweep.md) | [`beca1403`](https://github.com/s-sasaki-earthsea-wizard/MintPy/commit/beca1403) | `gpuChunkSize` sweep (1k–40k); auto formula confirmed sweet spot, ≤3% spread across range. |
| 2026-05-02 | [`report_profile.md`](https://github.com/s-sasaki-earthsea-wizard/mintpy-benchmark/blob/45dd50e/report_profile.md) | [`beca1403`](https://github.com/s-sasaki-earthsea-wizard/MintPy/commit/beca1403) | py-spy profile of warm-SSD torch run; GPU `lstsq` is 82% of wall, read/weight <1%. |
| 2026-05-03 | [`report_profile.md` (GPU kernel breakdown)](https://github.com/s-sasaki-earthsea-wizard/mintpy-benchmark/blob/cea7573/report_profile.md#gpu-kernel-breakdown-torchprofiler-2026-05-03) | [`beca1403`](https://github.com/s-sasaki-earthsea-wizard/MintPy/commit/beca1403) | torch.profiler kernel-level breakdown of one chunk; `gels` is host-launch-overhead bound, ~1.88M micro-kernel launches/chunk vs. ~5 for batched Cholesky, motivates Phase 2 ([#4](https://github.com/s-sasaki-earthsea-wizard/MintPy/issues/4), [algebra notes](./gels-QR-vs-Normal-Equation-Cholesky)). |
| 2026-05-03 | [`report_solver_comparison.md`](https://github.com/s-sasaki-earthsea-wizard/mintpy-benchmark/blob/0682c4c/report_solver_comparison.md) | [`eedfaf17`](https://github.com/s-sasaki-earthsea-wizard/MintPy/commit/eedfaf17) (`main`, post-PR #9) | Direct A/B of `_SOLVER='cholesky'` vs `_SOLVER='lstsq'` on the same fork: 16.5× internal-time speedup with normalised RMS max 1.19e-5 (float32 round-off level, NaN/Inf 0/0); per-chunk launch count drops from 3.84M to 57. Adoption / `lstsq` removal decisions remain open on [#4](https://github.com/s-sasaki-earthsea-wizard/MintPy/issues/4). |

## GalapagosSenDT128

Source: [Zenodo 4743058](https://zenodo.org/records/4743058) — `GalapagosSenDT128.tar.xz` (21.5 GB), preloaded MintPy HDF5 stack (Yunjun et al. 2019 / Gregg et al. 2022). ~12.6× pixels (3.4M total, 1.1M inverted post quality mask) and 1.65× kept ifgs (475) vs FernandinaSenDT128 — chosen as the large-scene companion to upstream RFC [insarlab#1489](https://github.com/insarlab/MintPy/issues/1489).

| Date (JST) | Report | Code under test | Highlights |
|---|---|---|---|
| 2026-05-06 | [`report_large_scene.md`](https://github.com/s-sasaki-earthsea-wizard/mintpy-benchmark/blob/019ceba/reports/report_large_scene.md) | [`11b94388`](https://github.com/s-sasaki-earthsea-wizard/MintPy/commit/11b94388) (`main`, post-PR #11) | `cpu` vs `solver=torch` on `--dostep invert_network`. **36.4× step wall** / **44.4× internal** speedup (cpu 6189 s → torch 170.06 s on RTX 5080 / SSD), abs RMS max ~16 µm (float32 round-off level). Speedup grows from Fernandina tutorial (4.49× wall / 16.5× internal) by 2.7× because GPU occupancy was the binding constraint at tutorial scale and is no longer; closes [#6](https://github.com/s-sasaki-earthsea-wizard/MintPy/issues/6). |

## Methodology

Per-step timing via [`run_bench.sh`](https://github.com/s-sasaki-earthsea-wizard/mintpy-benchmark/blob/45dd50e/run_bench.sh) — one Python process per step using `--dostep`, with `/usr/bin/time -v` capturing wall time and max RSS. Both wall time (with process startup) and the script's internal `Time used:` are recorded.

Sweep and profile harnesses ([`run_chunk_sweep.sh`](https://github.com/s-sasaki-earthsea-wizard/mintpy-benchmark/blob/45dd50e/run_chunk_sweep.sh), [`run_profile_pyspy.sh`](https://github.com/s-sasaki-earthsea-wizard/mintpy-benchmark/blob/45dd50e/run_profile_pyspy.sh), [`run_profile_torch.sh`](https://github.com/s-sasaki-earthsea-wizard/mintpy-benchmark/blob/cea7573/run_profile_torch.sh) + [`profile_torch.py`](https://github.com/s-sasaki-earthsea-wizard/mintpy-benchmark/blob/cea7573/profile_torch.py)) live alongside the reports. The torch.profiler harness emits a Chrome trace that is reduced offline by [`parse_trace.py`](https://github.com/s-sasaki-earthsea-wizard/mintpy-benchmark/blob/cea7573/parse_trace.py) — `prof.key_averages()` overflows on this workload's event count even with `active=1`. All harnesses share an OOM safety net via [`lib/setup_ulimit.sh`](https://github.com/s-sasaki-earthsea-wizard/mintpy-benchmark/blob/cea7573/lib/setup_ulimit.sh) (caps virtual memory at 80% of physical RAM).

Raw run artifacts (`logs_<tag>/`) are intentionally untracked — they hold machine-dependent values (wall time, RSS, hostname, absolute paths) that have no meaning on a different host. Numerical findings are transcribed into the corresponding report by hand.
