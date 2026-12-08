# CliffGuard: Project Specification and Guardrails

The rules below are non-negotiable.

## 1. Architecture scope (4 modules)

1. `cliffguard/arch_specs.py`, `cliffguard/occupancy_wave.py`: exact SMSP
   hardware occupancy, wave quantization, `__launch_bounds__` register-cap ladder.
2. `cliffguard/parsers/ptxas_parser.py`, `cliffguard/parsers/ncu_parser.py`,
   `cliffguard/triage.py`: static `ptxas -v` and runtime `ncu --csv` parsers and a
   5-regime deterministic bottleneck classifier (plus an `UNCLASSIFIED` fallback),
   with an explicit abstain policy for compute-saturated and unclassified kernels.
3. `cliffguard/cuda_gate.py`: CUDA 13.0 `.pragma "enable_smem_spilling"` static
   eligibility checker, precedence-safe frontier generator, 100 KB SMEM
   occupancy-collapse guard.
4. `cliffguard/triton_plugin.py`, `cliffguard/bench_harness.py`: Triton
   `prune_configs_by` analytical pruner, parallel JIT `maxnreg` cliff snapper,
   L2-flushed median/P20-P80 benchmark and numerical parity harness.

The offline core has zero heavy runtime dependencies. Python >= 3.10.

## 2. NVIDIA hardware tables (must match exactly)

All targets: `regs_per_sm=65536`, `max_regs_per_block=65536`,
`max_regs_per_thread=255`, `u_reg=256` (8 regs/thread per warp),
`g_warp=4` (4 SMSPs).

| arch | example | SMs | max_warps | max_blocks | smem_max_kb | smem_block_max_kb | u_smem | carveouts (KB) |
|---|---|---|---|---|---|---|---|---|
| sm_75 | T4 | 40 | 32 | 16 | 64 | 64 | 256 | not specified |
| sm_80 | A100 | 108 | 64 | 32 | 164 | 163 | 128 | 0, 8, 16, 32, 64, 100, 132, 164 |
| sm_86 | RTX 3090 / A40 | - | 48 | 16 | 100 | 99 | 128 | 0, 8, 16, 32, 64, 100 |
| sm_89 | RTX 4090 / L4 | - | 48 | 24 | 100 | 99 | 128 | 0, 8, 16, 32, 64, 100 |
| sm_90 | H100 | - | 64 | 32 | 228 | 227 | 128 | 0, 8, 16, 32, 64, 100, 132, 164, 196, 228 |

SM counts marked `-` vary by SKU: the caller must supply them. Never guess
values that are not in this table.

## 3. Compiler precedence and CUDA 13.0 safety rules

- `--maxrregcount` is silently ignored if `__launch_bounds__` or `__maxnreg__`
  is present.
- `__launch_bounds__` and `__maxnreg__` are mutually exclusive on the same kernel.
- `.pragma "enable_smem_spilling";` requires all of:
  - placement inside the `__global__` function body
  - `sm_75+`
  - whole-program mode (`-rdc=false`)
  - static shared memory only (no `extern __shared__`)
  - no `-G` / `-ewp`
  - no `setmaxnreg`
  - no non-inlined device-ABI calls (`C7800`)
  - explicit `__launch_bounds__`
- On `sm_86`/`sm_89`, SMEM spilling that drops residency by 50% or more is
  allowed only if baseline static spill bytes exceed
  `min_spill_bytes_for_severe_drop` (default 64).
- Guard against both 100 KB (`sm_86`/`sm_89`) SMEM occupancy collapse and
  non-monotonic `ptxas` spill increases.

## 4. Triage regimes (5 deterministic classes plus a fallback)

- `L2_DRAM_SPILL_THRASHING`
- `LSU_THROTTLED_L1_SPILL`
- `WAVE_OCCUPANCY_CLIFF`
- `SMEM_BANK_OR_CARVEOUT_BOUND`
- `COMPUTE_OR_BW_SATURATED` (explicit abstain)
- `UNCLASSIFIED` (6th value: no rule matched; always `abstain=True`)

Support both 2025/2026 `ncu` stall metric names
(`smsp__average_warps_issue_stalled_<reason>_per_issue_active.ratio`) and the
legacy `.pct` suffixes.

## 5. Git and testing hygiene

- Local CPU unit tests must pass via `pytest` before every commit.
- Commit after every completed module using Conventional Commits (`feat:`,
  `fix:`, `test:`, `docs:`) and push to `origin main`.
- Never force-push. Never skip verification steps.
