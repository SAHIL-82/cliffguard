# CliffGuard

Occupancy-cliff and spill-aware GPU kernel co-optimizer and profiler for
NVIDIA CUDA/PTX (including CUDA 13.0 `.pragma "enable_smem_spilling"`) and
OpenAI Triton.

## Architecture

| Module | Files | Purpose |
|---|---|---|
| 1. Hardware model | `arch_specs.py`, `occupancy_wave.py` | SMSP occupancy, wave quantization, `__launch_bounds__` register-cap ladder |
| 2. Triage | `parsers/ptxas_parser.py`, `parsers/ncu_parser.py`, `triage.py` | Parse `ptxas -v` and `ncu --csv`, classify bottlenecks into 5 regimes, or abstain as unclassified |
| 3. CUDA gate | `cuda_gate.py` | SMEM-spilling eligibility, frontier generation, occupancy-collapse guard |
| 4. Triton and benchmarking | `triton_plugin.py`, `bench_harness.py` | Config pruning, `maxnreg` cliff snapping, benchmark and parity harness |

All files live under `cliffguard/`. These modules are the planned design;
they are implemented in phases.

## Running on a GPU (Linux, CUDA toolkit)

Not yet exercised on real hardware.

- `cuda_gate.run_gate(..., compiler=NvccCompiler(arch, include_dir=...))`
  compiles the baseline and candidates with `nvcc`.
- Write a driver around `cliffguard/native/cliffguard_bench.cuh`, build it with
  `nvcc -I cliffguard/native`, and time it with `bench_harness.run_native`.
- `bench_harness.run_compute_sanitizer` wraps `compute-sanitizer` if installed.

## Development

    python3 -m venv .venv
    .venv/bin/pip install -e '.[test]'
    .venv/bin/pytest -v
