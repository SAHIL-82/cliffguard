#!/usr/bin/env python3
"""Run the CliffGuard benchmark suite and write results.json.

    python3 benchmarks/run_suite.py                  # Linux NVIDIA GPU
    python3 benchmarks/run_suite.py --mode dry-run   # synthetic, any machine

Variants per benchmark: baseline, naive_cap_32, smem_spill (unconditional) and
cliffguard. The "oracle" for selection regret is the fastest parity-passing
configuration among all candidates, including ones the gate rejected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from cliffguard import bench_harness as bh  # noqa: E402
from cliffguard import cuda_gate as cg  # noqa: E402
from cliffguard.arch_specs import ARCHS, get_arch  # noqa: E402
from cliffguard.occupancy_wave import compute_occupancy, compute_waves  # noqa: E402
from cliffguard.parsers import ncu_parser as ncu  # noqa: E402
from cliffguard.parsers.ptxas_parser import parse_ptxas_log  # noqa: E402
from cliffguard.report import SCHEMA_VERSION, validate_results  # noqa: E402
from cliffguard.triage import diagnose  # noqa: E402

TPB = 256
# name -> (source file, kernel, elements, negative control)
CUDA_BENCHMARKS = {
    "cfd": ("cfd.cu", "cfd", 96 ** 3, False),
    "lbm": ("lbm.cu", "lbm", 96 ** 3, False),
    "stencil3d": ("stencil3d.cu", "stencil3d", 128 ** 3, False),
    "fdtd2d": ("fdtd2d.cu", "fdtd2d", 2048 ** 2, False),
    "md": ("md.cu", "md", 1 << 18, True),
}
TRITON_BENCHMARKS = ("matmul", "fused_attention")
ALL_BENCHMARKS = (*CUDA_BENCHMARKS, *TRITON_BENCHMARKS)
STALL_REASONS = ("long_scoreboard", "short_scoreboard", "lg_throttle",
                 "mio_throttle", "math_pipe_throttle", "wait", "not_selected")


def ncu_metrics() -> list[str]:
    return [
        ncu.SM_THROUGHPUT[0], ncu.DRAM_THROUGHPUT[0], ncu.L1_HIT[0], ncu.L2_HIT[0],
        ncu.LOCAL_LD, ncu.LOCAL_LD_HIT, ncu.LOCAL_LD_MISS,
        ncu.SMEM_CONFLICTS[0], ncu.SMEM_ACCESSES[0],
        *(f"smsp__average_warps_issue_stalled_{r}_per_issue_active.ratio"
          for r in STALL_REASONS),
    ]


# --- schema helpers ------------------------------------------------------

def unavailable(reason: str) -> dict:
    return {"available": False, "reason": reason}


def variant(config: str, timing, registers: int, spill: int, smem: int,
            arch: str, tpb: int, grid: int, sms: int, parity) -> dict:
    occ = compute_occupancy(arch, tpb, registers, smem)
    waves = compute_waves(grid, occ.b_res, sms) if occ.b_res else None
    return {
        "available": True,
        "config": config,
        "threads_per_block": tpb,
        "time_ms": {"median": timing[0], "p20": timing[1], "p80": timing[2]},
        "ptxas": {"registers": registers, "spill_bytes": spill, "smem_bytes": smem},
        "occupancy": {
            "blocks_per_sm": occ.b_res, "occupancy": occ.occ_theo,
            "waves": waves.waves if waves else None,
            "wave_efficiency": waves.wave_efficiency if waves else None},
        "parity": {"max_abs_diff": parity.max_abs_diff,
                   "tolerance": parity.tolerance, "passed": parity.passed},
    }


def entry(name: str, kind: str, negative: bool, status: str = "ok", **extra) -> dict:
    return {"name": name, "kind": kind, "negative_control": negative,
            "status": status, **extra}


# --- CUDA ----------------------------------------------------------------

class BinaryCompiler:
    """cuda_gate compiler hook that links executables and caches them."""

    def __init__(self, arch: str, workdir: Path, nvcc: str = "nvcc"):
        self.arch, self.workdir, self.nvcc = arch, Path(workdir), nvcc
        self.cache: dict[str, cg.CompileResult] = {}

    def binary(self, source: str, flags) -> Path:
        key = hashlib.sha256(json.dumps([source, list(flags)]).encode()).hexdigest()
        return self.workdir / f"{key[:16]}.bin"

    def __call__(self, source: str, flags) -> cg.CompileResult:
        binary = self.binary(source, flags)
        if binary.name not in self.cache:
            path = binary.with_suffix(".cu")
            path.write_text(source)
            cmd = [self.nvcc, "-O3", f"-arch={self.arch}", *flags, "-Xptxas=-v",
                   "-I", str(bh.NATIVE_INCLUDE_DIR), "-I", str(HERE / "common"),
                   str(path), "-o", str(binary)]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            self.cache[binary.name] = cg.CompileResult(
                proc.returncode, proc.stdout + proc.stderr)
        return self.cache[binary.name]

    def cuda_version(self):
        return cg.NvccCompiler(self.arch, self.nvcc).cuda_version()


def profile(binary: Path, kernel: str):
    """One profiled launch with ncu: (record, "") or (None, why)."""
    if shutil.which("ncu") is None:
        return None, "ncu not found"
    proc = subprocess.run(
        ["ncu", "--csv", "--metrics", ",".join(ncu_metrics()), str(binary),
         "--warmup", "0", "--runs", "1"],
        capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0:
        return None, "ncu failed (often counter permissions)"
    try:
        launches = [k for k in ncu.parse_ncu_csv(proc.stdout)
                    if re.search(rf"\b{kernel}\b", k.kernel_name) and k.metrics]
    except ValueError as exc:
        return None, str(exc)
    return (launches[0], "") if launches else (None, "kernel not in ncu output")


def run_cuda(name: str, arch: str, compiler: BinaryCompiler, *,
             oracle: bool = True) -> dict:
    filename, kernel, elems, negative = CUDA_BENCHMARKS[name]
    source = (HERE / filename).read_text()
    spec = get_arch(arch)
    grid = math.ceil(elems / TPB)
    dump = compiler.workdir / f"{name}.out"

    def build(text, flags=()):
        result = compiler(text, flags)
        if result.returncode != 0:
            raise RuntimeError(f"compile failed: {result.output[-1500:]}")
        stats = cg.match_kernel(parse_ptxas_log(result.output), kernel, arch)
        if isinstance(stats, str):
            raise RuntimeError(stats)
        return compiler.binary(text, flags), stats

    def measure(binary, carveout=None):
        extra = [] if carveout is None else [
            "--carveout-kb", str(carveout), "--smem-max-kb", str(spec.smem_max_kb)]
        result = bh.run_native(binary, dump=dump, extra_args=extra)
        return result, bh.load_array(dump, "fp32")

    base_bin, base_stats = build(source)
    base_result, reference = measure(base_bin)
    sms = int(base_result.info["sms"])
    if base_result.info["cc"] != arch:
        raise RuntimeError(f"device is {base_result.info['cc']}, not {arch}")

    def record(config, result, output, stats):
        return variant(
            config, (result.median_ms, result.p20_ms, result.p80_ms),
            stats.registers, stats.spill_stores_bytes + stats.spill_loads_bytes,
            stats.smem_bytes, arch, TPB, grid, sms,
            bh.check_parity(reference, output, "fp32"))

    variants = {"baseline": record("as written", base_result, reference, base_stats)}

    def fixed(key, config, text, flags=()):
        try:
            binary, stats = build(text, flags)
            variants[key] = record(config, *measure(binary), stats)
        except (RuntimeError, ValueError, OSError) as exc:
            variants[key] = unavailable(str(exc))

    decl = cg.find_kernels(source)[kernel]
    unbounded = source
    if decl.launch_bounds_span:  # --maxrregcount is ignored with launch bounds
        a, b = decl.launch_bounds_span
        unbounded = source[:a] + source[b:]
    fixed("naive_cap_32", "-maxrregcount=32", unbounded, ["-maxrregcount=32"])

    eligibility = cg.check_eligibility(
        source, kernel, (), arch, cuda_version=compiler.cuda_version(),
        will_add_launch_bounds=True)
    if eligibility.eligible:
        bounds = decl.launch_bounds or ()
        bpm = int(bounds[1]) if len(bounds) > 1 else 1
        fixed("smem_spill", f"pragma, __launch_bounds__({TPB}, {bpm})",
              cg.inject_pragma(cg.set_launch_bounds(source, kernel, TPB, bpm), kernel))
    else:
        variants["smem_spill"] = unavailable(
            "; ".join(r.code.value for r in eligibility.refusals))

    started = time.monotonic()
    launch, why = profile(base_bin, kernel)
    diagnosis = diagnose(base_stats, launch, num_sms=sms, threads_per_block=TPB,
                         grid_blocks=grid)
    profile_s = time.monotonic() - started
    # Without counters triage cannot judge, so the benchmarks decide instead.
    abstained = diagnosis.abstain and launch is not None
    triage = {
        "regime": diagnosis.regime.value, "abstain": diagnosis.abstain,
        "counters_available": launch is not None,
        "reasons": list(diagnosis.confidence_reasons) + ([why] if why else [])}

    best = ("baseline (kept)", base_result, reference, base_stats)
    oracle_ms = base_result.median_ms
    tuning = {"cliffguard_s": profile_s, "exhaustive_s": None}
    if oracle or not abstained:
        started = time.monotonic()
        report = cg.run_gate(source, kernel, arch, compiler,
                             threads_per_block=[TPB])
        gate_s = time.monotonic() - started
        accepted_s = all_s = 0.0
        for ev in report.evaluations:
            tried = ev.accepted and not abstained
            if ev.stats is None or not ev.occupancy or not ev.occupancy.b_res:
                continue
            if not (tried or oracle):
                continue
            c = ev.candidate
            started = time.monotonic()
            try:
                binary = compiler.binary(
                    cg.render_candidate(source, kernel, c), [])
                result, output = measure(binary, c.smem_carveout_kb)
            except (RuntimeError, ValueError, OSError):
                continue
            finally:
                elapsed = time.monotonic() - started
                all_s += elapsed
                accepted_s += elapsed if tried else 0.0
            if not bh.check_parity(reference, output, "fp32").passed:
                continue
            oracle_ms = min(oracle_ms, result.median_ms)
            if tried and result.median_ms < best[1].median_ms:
                label = (f"__launch_bounds__({TPB}, {c.min_blocks_per_sm}), "
                         f"smem spill {'on' if c.enable_smem_spilling else 'off'}, "
                         f"carveout {c.smem_carveout_kb} KB")
                best = (label, result, output, ev.stats)
        if not abstained:
            tuning["cliffguard_s"] += gate_s + accepted_s
        if oracle:
            tuning["exhaustive_s"] = gate_s + all_s
    variants["cliffguard"] = record(*best)

    return entry(
        name, "cuda", negative, threads_per_block=TPB, grid_blocks=grid,
        triage=triage, variants=variants, tuning=tuning,
        selection_regret=(bh.selection_regret(oracle_ms, best[1].median_ms)
                          if oracle else None))


# --- dry run -------------------------------------------------------------

def dry_run(names) -> list[dict]:
    """Invented numbers that exercise the schema. Not measurements."""
    arch, sms, grid = "sm_89", 58, 8192
    ok = bh.check_parity([0.0], [0.0], "fp32")
    out = []
    for i, name in enumerate(names):
        negative = name == "md"
        kind = "triton" if name in TRITON_BENCHMARKS else "cuda"
        t = 4.0 + i

        def fake(config, scale, regs, spill, smem=0):
            ms = t * scale
            return variant(config, (ms, ms * 0.98, ms * 1.03), regs, spill, smem,
                           arch, TPB, grid, sms, ok)

        out.append(entry(
            name, kind, negative, threads_per_block=TPB, grid_blocks=grid,
            triage={
                "regime": "COMPUTE_OR_BW_SATURATED" if negative
                else "WAVE_OCCUPANCY_CLIFF",
                "abstain": negative, "counters_available": True,
                "reasons": ["synthetic dry-run entry"]},
            variants={
                "baseline": fake("synthetic", 1.0, 40 if negative else 66, 0),
                "naive_cap_32": fake("synthetic", 1.2, 32, 128),
                "smem_spill": (unavailable("not applicable to Triton")
                               if kind == "triton"
                               else fake("synthetic", 0.95, 64, 0, 4096)),
                "cliffguard": fake("synthetic pick", 1.0 if negative else 0.8,
                                   40 if negative else 64, 0)},
            tuning={"cliffguard_s": 12.0 + i, "exhaustive_s": 60.0 + i},
            selection_regret=0.0 if negative else 0.02))
    return out


def build_results(mode: str, environment: dict, benchmarks: list[dict]) -> dict:
    data = {
        "schema_version": SCHEMA_VERSION, "mode": mode,
        "synthetic": mode == "dry-run",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": environment, "benchmarks": benchmarks}
    validate_results(data)
    return data


def detect_arch() -> str:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=60, check=True)
    return "sm_" + proc.stdout.splitlines()[0].strip().replace(".", "")


def run_gpu(names, arch: str, nvcc: str, oracle: bool) -> list[dict]:
    results = []
    with tempfile.TemporaryDirectory(prefix="cliffguard-suite-") as tmp:
        for name in names:
            print(f"[{name}] running", file=sys.stderr)
            kind = "triton" if name in TRITON_BENCHMARKS else "cuda"
            try:
                if kind == "cuda":
                    work = Path(tmp) / name
                    work.mkdir()
                    results.append(run_cuda(
                        name, arch, BinaryCompiler(arch, work, nvcc), oracle=oracle))
                else:
                    from triton_bench import run_triton
                    results.append(run_triton(name, arch, oracle=oracle))
            except ImportError as exc:
                results.append(entry(name, kind, False, "skipped", error=str(exc)))
            except Exception as exc:  # record and continue with the others
                results.append(entry(name, kind, name == "md", "error",
                                     error=f"{type(exc).__name__}: {exc}"))
            print(f"[{name}] {results[-1]['status']}", file=sys.stderr)
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--mode", choices=("gpu", "dry-run"), default="gpu")
    parser.add_argument("--out", default=str(HERE.parent / "artifacts" / "results.json"))
    parser.add_argument("--only", nargs="+", choices=ALL_BENCHMARKS)
    parser.add_argument("--arch", choices=ARCHS)
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument("--no-oracle", action="store_true",
                        help="faster: no exhaustive sweep, so no regret figures")
    args = parser.parse_args(argv)
    names = args.only or list(ALL_BENCHMARKS)

    if args.mode == "dry-run":
        data = build_results("dry-run", {"arch": "sm_89", "num_sms": 58},
                             dry_run(names))
    else:
        try:
            arch = args.arch or detect_arch()
            get_arch(arch)
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
            print(f"error: no usable NVIDIA GPU ({exc}); try --mode dry-run",
                  file=sys.stderr)
            return 2
        data = build_results(
            "gpu", {"arch": arch}, run_gpu(names, arch, args.nvcc, not args.no_oracle))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2))
    print(out)
    return int(any(b["status"] == "error" for b in data["benchmarks"]))


if __name__ == "__main__":
    sys.exit(main())
