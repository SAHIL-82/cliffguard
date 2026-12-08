"""Triton autotune hooks: analytical pre-filter, JIT cliff snapping, warmed timing.

Usage (Triton is only imported when a GPU feature is actually used):

    pruner = TritonCliffPruner(kernel=lambda: matmul_kernel)

    @triton.autotune(configs=[...], key=["M", "N", "K"],
                     prune_configs_by=pruner.prune_configs_by(),
                     do_bench=warmed_do_bench)
    @triton.jit
    def matmul_kernel(...): ...

Without `kernel=`, only the analytical pre-filter runs.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .arch_specs import ArchSpec, get_arch
from .bench_harness import DEFAULT_WARMUP, MIN_RUNS, BenchResult, benchmark
from .occupancy_wave import (
    MAX_THREADS_PER_BLOCK, WARP_SIZE, compute_occupancy, compute_waves,
    find_register_cliffs,
)
from .parsers.ptxas_parser import parse_ptxas_log

MAX_SNAP_DISTANCE = 8


@dataclass(frozen=True)
class JitStats:
    registers: int
    smem_bytes: int
    spill_bytes: int  # ptxas spill stores + loads


# JIT hook: (config, nargs, kwargs) -> JitStats. Raises if compilation fails.
Jit = Callable[[Any, Mapping[str, Any], Mapping[str, Any]], JitStats]
SmemEstimator = Callable[[Mapping[str, Any], Mapping[str, Any]], "int | None"]
GridEstimator = Callable[[Mapping[str, Any], Mapping[str, Any]], "int | None"]


def _first(mapping: Mapping[str, Any], *names: str):
    return next((mapping[n] for n in names if n in mapping), None)


def _block(params: Mapping[str, Any], dim: str):
    return _first(params, f"BLOCK_{dim}", f"BLOCK_SIZE_{dim}")


def gemm_smem_estimate(
    params: Mapping[str, Any], dtype_bytes: int
) -> int | None:
    """num_stages * (BLOCK_M + BLOCK_N) * BLOCK_K * dtype_bytes.

    A deliberately simple upper-end estimate of the pipelined A and B tiles.
    """
    m, n, k = (_block(params, d) for d in "MNK")
    if None in (m, n, k):
        return None
    return params.get("num_stages", 3) * (m + n) * k * dtype_bytes


def gemm_grid_estimate(
    params: Mapping[str, Any], nargs: Mapping[str, Any]
) -> int | None:
    m, n = nargs.get("M"), nargs.get("N")
    bm, bn = _block(params, "M"), _block(params, "N")
    if None in (m, n, bm, bn):
        return None
    return math.ceil(m / bm) * math.ceil(n / bn)


def detect_device() -> tuple[str, int] | None:
    """(arch, SM count) of the current CUDA device, if torch can see one."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        major, minor = torch.cuda.get_device_capability()
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        return f"sm_{major}{minor}", props.multi_processor_count
    except ImportError:
        return None


class TritonCliffPruner:
    def __init__(
        self,
        arch: str | ArchSpec | None = None,
        *,
        num_sms: int | None = None,
        kernel: Callable[[], Any] | None = None,
        jit: Jit | None = None,
        dtype_bytes: int | None = None,
        smem_estimator: SmemEstimator | None = None,
        grid_estimator: GridEstimator = gemm_grid_estimate,
        min_wave_efficiency: float = 0.5,
        max_synthesized_variants: int = 4,
        require_wave_reduction: bool = False,
        max_workers: int = 4,
        ptxas: str | None = None,
    ):
        self.arch, self.num_sms = arch, num_sms
        self.jit = jit or (TritonJit(kernel, self, ptxas) if kernel else None)
        self.dtype_bytes = dtype_bytes
        self.smem_estimator = smem_estimator
        self.grid_estimator = grid_estimator
        self.min_wave_efficiency = min_wave_efficiency
        self.max_synthesized_variants = max_synthesized_variants
        # Off by default: more resident warps can hide latency even when the
        # wave count of a large grid stays the same.
        self.require_wave_reduction = require_wave_reduction
        self.max_workers = max_workers
        self.log: list[str] = []  # why configs were dropped or added
        self._records: list[tuple[dict, int | None, JitStats | None]] = []

    def prune_configs_by(self, top_k: float | int = 1.0) -> dict:
        return {"early_config_prune": self.early_config_prune,
                "perf_model": self.perf_model, "top_k": top_k}

    # -- inputs -----------------------------------------------------------

    def _resolve_device(self) -> tuple[ArchSpec, int | None]:
        arch, sms = self.arch, self.num_sms
        if arch is None:
            found = detect_device()
            if found is None:
                raise RuntimeError("pass arch=...: no CUDA device to detect it from")
            arch, sms = found[0], sms or found[1]
        spec = get_arch(arch)
        return spec, sms or spec.num_sms

    def _dtype_bytes(self, nargs: Mapping[str, Any]) -> int | None:
        if self.dtype_bytes:
            return self.dtype_bytes
        return next((v.element_size() for v in nargs.values()
                     if hasattr(v, "element_size")), None)

    def estimate_smem(self, config, nargs: Mapping[str, Any]) -> int | None:
        params = config.all_kwargs()
        if self.smem_estimator:
            return self.smem_estimator(params, nargs)
        size = self._dtype_bytes(nargs)
        return gemm_smem_estimate(params, size) if size else None

    # -- stage 1: analytical ----------------------------------------------

    def analytical_filter(
        self, configs: Sequence, nargs: Mapping[str, Any]
    ) -> list:
        """Drop SMEM overflows and badly quantized grids. No compilation.

        Registers are unknown here, so residency is an upper bound.
        """
        spec, sms = self._resolve_device()
        fits, scored = [], []
        for config in configs:
            params = config.all_kwargs()
            tpb = config.num_warps * WARP_SIZE
            smem = self.estimate_smem(config, nargs)
            if tpb > MAX_THREADS_PER_BLOCK:
                self.log.append(f"{params}: {tpb} threads/block exceeds the limit")
                continue
            occ = compute_occupancy(spec, tpb, 1, smem or 0)
            if occ.b_res == 0:
                self.log.append(f"{params}: SMEM overflow or block cannot launch "
                                f"({smem} bytes)")
                continue
            fits.append(config)
            grid = self.grid_estimator(params, nargs)
            efficiency = (compute_waves(grid, occ.b_res, sms).wave_efficiency
                          if grid and sms else None)
            scored.append((config, efficiency))

        kept = [c for c, e in scored if e is None or e >= self.min_wave_efficiency]
        if not kept and fits:
            # Small problems can be inefficient for every config.
            best = max(e for _, e in scored)
            kept = [c for c, e in scored if e == best]
            self.log.append(f"all configs below the wave-efficiency floor; "
                            f"kept the best ({best:.0%})")
        else:
            for c, e in scored:
                if c not in kept:
                    self.log.append(f"{c.all_kwargs()}: wave efficiency {e:.0%}")
        return kept

    # -- stage 2: JIT and cliff snapping -----------------------------------

    def _compile_all(self, configs, nargs, kwargs) -> list:
        def one(config):
            try:
                return config, self.jit(config, nargs, kwargs), None
            except Exception as exc:  # any compile failure drops the config
                return config, None, exc

        # The first compile runs alone so one-time initialization is not raced.
        results = [one(c) for c in configs[:1]]
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            results += pool.map(one, configs[1:])
        for config, _, error in results:
            if error:
                self.log.append(f"{config.all_kwargs()}: compile failed: {error}")
        return [(c, s) for c, s, error in results if error is None]

    def snap_target(
        self, spec: ArchSpec, sms: int | None, tpb: int, stats: JitStats,
        grid: int | None,
    ) -> tuple[int, int] | None:
        """(maxnreg, registers to shed) if snapping is worth trying."""
        report = find_register_cliffs(
            spec, tpb, stats.smem_bytes, stats.registers)
        target = report.snap_down
        if target is None:
            return None  # already at peak occupancy
        if any(c.max_regs == stats.registers for c in report.cliffs):
            return None  # already sits on a cliff boundary
        distance = stats.registers - target.max_regs
        if not 1 <= distance <= MAX_SNAP_DISTANCE:
            return None
        if self.require_wave_reduction and grid and sms and report.current.b_res:
            if (compute_waves(grid, target.b_res, sms).waves
                    >= compute_waves(grid, report.current.b_res, sms).waves):
                return None  # more residency would not remove a wave
        return target.max_regs, distance

    def _synthesize(self, compiled, nargs, kwargs) -> list:
        spec, sms = self._resolve_device()
        wanted = []
        for config, stats in compiled:
            if config.maxnreg is not None:
                continue
            snap = self.snap_target(
                spec, sms, config.num_warps * WARP_SIZE, stats,
                self.grid_estimator(config.all_kwargs(), {**nargs, **kwargs}))
            if snap:
                wanted.append((snap[1], len(wanted), config, stats, snap[0]))

        existing = [c for c, _ in compiled]
        variants, parents = [], {}
        for _, _, parent, stats, maxnreg in sorted(wanted, key=lambda w: w[:2]):
            if len(variants) >= self.max_synthesized_variants:
                break
            variant = type(parent)(
                dict(parent.kwargs), num_warps=parent.num_warps,
                num_stages=parent.num_stages, num_ctas=parent.num_ctas,
                maxnreg=maxnreg, pre_hook=parent.pre_hook,
                **({"ir_override": parent.ir_override}
                   if getattr(parent, "ir_override", None) is not None else {}))
            # An equal-comparing Config would collide in Triton's timing dict.
            if variant in existing or variant in variants:
                continue
            variants.append(variant)
            parents[id(variant)] = (stats, maxnreg)

        accepted = []
        for variant, stats in self._compile_all(variants, nargs, kwargs):
            parent_stats, maxnreg = parents[id(variant)]
            if stats.registers > maxnreg:
                self.log.append(f"{variant.all_kwargs()}: maxnreg not honoured")
            elif stats.spill_bytes > parent_stats.spill_bytes:
                self.log.append(f"{variant.all_kwargs()}: rejected, spills grew "
                                f"{parent_stats.spill_bytes} -> {stats.spill_bytes} B")
            else:
                self.log.append(f"{variant.all_kwargs()}: synthesized from "
                                f"{parent_stats.registers} registers")
                accepted.append((variant, stats))
        return accepted

    def early_config_prune(self, configs, nargs, **kwargs) -> list:
        """Triton hook. Never returns an empty list."""
        configs = list(configs)
        self.log, self._records = [], []
        params = {**nargs, **kwargs}
        kept = self.analytical_filter(configs, params)
        if not kept:
            warnings.warn("cliffguard: every config was rejected; keeping all "
                          "so Triton can report the failure")
            return configs
        if self.jit is None:
            for c in kept:
                self._record(c, params, None)
            return kept
        compiled = self._compile_all(kept, nargs, kwargs)
        if not compiled:
            warnings.warn("cliffguard: no config compiled; skipping JIT pruning")
            return kept
        compiled += self._synthesize(compiled, nargs, kwargs)
        for config, stats in compiled:
            self._record(config, params, stats)
        return [c for c, _ in compiled]

    # -- perf model --------------------------------------------------------

    def _record(self, config, nargs, stats: JitStats | None) -> None:
        self._records.append((
            config.all_kwargs(),
            self.grid_estimator(config.all_kwargs(), nargs), stats))

    def perf_model(self, **params) -> float:
        """Rough relative cost, lower is better; only matters when top_k < all.

        waves * tile area, doubled if the config spills. Not a time estimate.
        """
        matches = [r for r in self._records
                   if all(k in params and params[k] == v for k, v in r[0].items())]
        if not matches:
            return math.inf
        _, grid, stats = max(matches, key=lambda r: len(r[0]))
        if not grid:
            return math.inf
        spec, sms = self._resolve_device()
        tpb = params.get("num_warps", 4) * WARP_SIZE
        occ = compute_occupancy(
            spec, tpb, stats.registers if stats else 1,
            stats.smem_bytes if stats else 0)
        if not occ.b_res or not sms:
            return math.inf
        area = (_block(params, "M") or 1) * (_block(params, "N") or 1)
        penalty = 2.0 if stats and stats.spill_bytes else 1.0
        return compute_waves(grid, occ.b_res, sms).waves * area * penalty


# --- real Triton JIT ---------------------------------------------------

def _find_ptxas(explicit: str | None) -> str:
    candidates = [explicit, os.environ.get("TRITON_PTXAS_PATH"), shutil.which("ptxas")]
    try:
        import triton
        candidates.append(str(
            Path(triton.__file__).parent / "backends/nvidia/bin/ptxas"))
    except ImportError:
        pass
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    raise RuntimeError("ptxas not found; pass ptxas=... or set TRITON_PTXAS_PATH")


class TritonJit:
    """Compile a config without launching it, then re-run ptxas -v on its PTX.

    Triton discards the ptxas log, so it is regenerated here. Triton passes
    shared memory dynamically, so SMEM comes from the kernel metadata.
    """

    def __init__(self, kernel: Callable[[], Any], pruner: TritonCliffPruner,
                 ptxas: str | None = None, run=subprocess.run):
        self.kernel, self.pruner = kernel, pruner
        self.ptxas, self.run = ptxas, run

    def __call__(self, config, nargs, kwargs) -> JitStats:
        fn = self.kernel()
        fn = getattr(fn, "fn", fn)  # unwrap an Autotuner to its JITFunction
        compiled = fn.warmup(
            *nargs.values(), grid=(1, 1, 1), **kwargs, **config.all_kwargs())
        spec, _ = self.pruner._resolve_device()
        with tempfile.TemporaryDirectory(prefix="cliffguard-") as tmp:
            source = Path(tmp) / "kernel.ptx"
            source.write_text(compiled.asm["ptx"])
            proc = self.run(
                [_find_ptxas(self.ptxas), "-v", "--regAllocOptLevel=2",
                 f"--gpu-name={spec.name}", str(source), "-o", str(source) + ".o"],
                capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(f"ptxas failed: {proc.stderr[-2000:]}")
        records = parse_ptxas_log(proc.stderr + proc.stdout)
        if len(records) != 1 or records[0].registers is None:
            raise RuntimeError("could not read ptxas statistics for the kernel")
        stats = records[0]
        return JitStats(
            stats.registers, compiled.metadata.shared,
            stats.spill_stores_bytes + stats.spill_loads_bytes)


# --- warmed benchmarking ------------------------------------------------

def warmed_do_bench(
    fn: Callable[[], Any], *args, prewarm: int = DEFAULT_WARMUP,
    do_bench: Callable | None = None, synchronize: Callable[[], None] | None = None,
    **kwargs,
):
    """triton.testing.do_bench, preceded by real warmup launches.

    do_bench sizes its repetition counts from a short estimate taken right
    after a single call; warming first keeps cold-start cost out of it.
    do_bench itself clears L2 before each timed run.
    """
    if do_bench is None:
        from triton.testing import do_bench
    if synchronize is None:
        import torch
        synchronize = torch.cuda.synchronize
    for _ in range(prewarm):
        fn()
    synchronize()
    return do_bench(fn, *args, **kwargs)


def flushed_bench(
    fn: Callable[[], Any], *, warmup: int = DEFAULT_WARMUP, runs: int = MIN_RUNS,
    torch_module: Any = None,
) -> BenchResult:
    """CUDA-event timing with an explicit flush buffer of twice the L2 size."""
    torch = torch_module
    if torch is None:
        import torch
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    l2 = getattr(props, "l2_cache_size", None) or 128 * 1024 * 1024
    buffer = torch.empty(2 * l2, dtype=torch.uint8, device="cuda")
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)

    def time_once() -> float:
        start.record()
        fn()
        stop.record()
        stop.synchronize()
        return start.elapsed_time(stop)

    return benchmark(time_once, buffer.zero_, warmup=warmup, runs=runs)
