Welcome to the MintPy wiki!

## Pages
- [GPU Quick Start](./GPU-Quick-Start) — fresh-environment recipe for running `smallbaselineApp.py` end-to-end with the opt-in torch solver
- [Performance Benchmarks](./Performance-Benchmarks) — `smallbaselineApp.py` per-step timing on tutorial datasets
- [Upstream PR Checklist](./Upstream-PR-Checklist) — what to do (and not do) when sending changes from this fork to `insarlab/MintPy`
- [gels QR vs. Normal Equation + Cholesky](./gels-QR-vs-Normal-Equation-Cholesky) — algorithm and library-implementation comparison underpinning the Phase 2 (#4) solver swap
- [GPU Speedup Scaling Model](./GPU-Speedup-Scaling-Model) — why speedup tracks K (= batch dimension) much more strongly than D or P; closed-form model fitted against the `correct_topography` 5-scene survey and `invert_network` data
