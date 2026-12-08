# Benchmarks

    python3 benchmarks/run_suite.py                  # Linux NVIDIA GPU
    python3 benchmarks/run_suite.py --mode dry-run   # synthetic schema check
    cliffguard report artifacts/results.json -o artifacts/report.html

Run `scripts/gpu_smoke_test.sh` first on a new machine.

The CUDA kernels (`cfd`, `lbm`, `stencil3d`, `fdtd2d`, `md`) are small
self-contained kernels of each type with synthetic inputs. They are **not** the
Rodinia or PolyBench programs, and results are not comparable with published
figures for those suites. `md` is the negative control (arithmetic-bound).
`triton_bench.py` holds `matmul` and `fused_attention`.

Nothing here has been run on a GPU yet.
