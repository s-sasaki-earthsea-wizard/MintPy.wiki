# Performance Benchmarks

This page indexes performance benchmarks of `smallbaselineApp.py` on tutorial datasets.
Each entry links to a report committed at a specific revision so the figures stay in
sync with the code that produced them.

## FernandinaSenDT128

| Date (JST) | Revision | Report | Highlights |
|---|---|---|---|
| 2026-04-26 | [`85ae4f2`](https://github.com/s-sasaki-earthsea-wizard/MintPy/commit/85ae4f29a09a20f7e464862038ad03a73e8b64a6) (PR [#1](https://github.com/s-sasaki-earthsea-wizard/MintPy/pull/1)) | [report_baseline.md](https://github.com/s-sasaki-earthsea-wizard/MintPy/blob/85ae4f29a09a20f7e464862038ad03a73e8b64a6/benchmark/report_baseline.md) | CPU baseline before GPU work. `invert_network` 43.5% of internal compute. |

## Methodology

Per-step timing via [`benchmark/run_bench.sh`](https://github.com/s-sasaki-earthsea-wizard/MintPy/blob/main/benchmark/run_bench.sh) — one Python process per step using `--dostep`, with `/usr/bin/time -v` capturing wall time and max RSS. Both wall time (with process startup) and the script's internal `Time used:` are recorded. Hardware/OS details are captured per run in `benchmark/logs_<tag>/machine_info.txt`.

Raw per-step logs and `summary.tsv` are kept under `benchmark/logs_<tag>/` alongside each report.
