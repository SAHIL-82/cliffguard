"""Benchmark statistics, numerical parity and runtime hooks.

GPU timing happens inside a native driver built on native/cliffguard_bench.cuh
(cudaEvent timing, L2 flush). `benchmark()` offers the same protocol for
in-process callables, and DryRunRunner replaces the GPU in dry runs.
"""

from __future__ import annotations

import math
import shutil
import statistics
import struct
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable, Sequence

DEFAULT_WARMUP = 50
MIN_RUNS = 30
NATIVE_INCLUDE_DIR = Path(__file__).parent / "native"
TOLERANCES = {"fp16": 1e-3, "bf16": 1e-3, "fp32": 1e-5, "fp64": 1e-12}

Run = Callable[..., "subprocess.CompletedProcess[str]"]


# --- statistics ---------------------------------------------------------

@dataclass(frozen=True)
class BenchResult:
    median_ms: float
    p20_ms: float
    p80_ms: float
    samples_ms: tuple[float, ...]
    info: dict[str, str] = field(default_factory=dict)  # native driver facts


def summarize(samples_ms: Iterable[float]) -> BenchResult:
    samples = tuple(samples_ms)
    if len(samples) < MIN_RUNS:
        raise ValueError(f"need >= {MIN_RUNS} timed runs, got {len(samples)}")
    if not all(math.isfinite(s) and s > 0 for s in samples):
        raise ValueError("timings must be finite and > 0")
    p20, _, _, p80 = statistics.quantiles(samples, n=5, method="inclusive")
    return BenchResult(statistics.median(samples), p20, p80, samples)


def benchmark(
    time_once: Callable[[], float],
    flush_l2: Callable[[], None],
    *,
    warmup: int = DEFAULT_WARMUP,
    runs: int = MIN_RUNS,
) -> BenchResult:
    """time_once() launches the kernel and returns elapsed milliseconds."""
    if runs < MIN_RUNS:
        raise ValueError(f"runs must be >= {MIN_RUNS}")
    for _ in range(warmup):
        time_once()
    samples = []
    for _ in range(runs):
        flush_l2()
        samples.append(time_once())
    return summarize(samples)


class DryRunRunner:
    """Stand-in for a GPU: replays timings and counts calls."""

    def __init__(self, timings_ms: Sequence[float] = (1.0,)):
        self.timings = tuple(timings_ms)
        self.launches = 0
        self.flushes = 0

    def time_once(self) -> float:
        value = self.timings[self.launches % len(self.timings)]
        self.launches += 1
        return value

    def flush_l2(self) -> None:
        self.flushes += 1


def geometric_mean(values: Sequence[float]) -> float:
    if not values or any(v <= 0 for v in values):
        raise ValueError("geometric mean needs a non-empty set of positive values")
    return statistics.geometric_mean(values)


def selection_regret(t_oracle: float, t_selected: float) -> float:
    """1 - T_oracle / T_selected: 0 when the best configuration was selected."""
    if t_oracle <= 0 or t_selected <= 0:
        raise ValueError("times must be > 0")
    if t_oracle > t_selected:
        raise ValueError("oracle time cannot exceed the selected time")
    return 1.0 - t_oracle / t_selected


# --- native driver ------------------------------------------------------

def run_native(
    binary: str | Path,
    *,
    warmup: int = DEFAULT_WARMUP,
    runs: int = MIN_RUNS,
    dump: str | Path | None = None,
    extra_args: Sequence[str] = (),
    timeout: float = 600,
    run: Run = subprocess.run,
) -> BenchResult:
    """Run a driver built on cliffguard_bench.cuh and summarize its timings."""
    if runs < MIN_RUNS:
        raise ValueError(f"runs must be >= {MIN_RUNS}")
    cmd = [str(binary), "--warmup", str(warmup), "--runs", str(runs)]
    if dump is not None:
        cmd += ["--dump", str(dump)]
    proc = run(cmd + list(extra_args), capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"benchmark driver failed ({proc.returncode}): {proc.stderr}")

    fields: dict[str, list[str]] = {}
    for line in proc.stdout.splitlines():
        key, _, value = line.partition(" ")
        if key.startswith("CLIFFGUARD_"):
            fields.setdefault(key, []).append(value)
    try:
        l2 = int(fields["CLIFFGUARD_L2_BYTES"][0])
        flush = int(fields["CLIFFGUARD_FLUSH_BYTES"][0])
    except KeyError:
        raise RuntimeError("driver did not report its L2 flush size") from None
    if flush <= l2:
        raise RuntimeError(f"flush buffer ({flush} B) must exceed L2 ({l2} B)")
    samples = [float(v) for v in fields.get("CLIFFGUARD_TIME_MS", [])]
    if len(samples) != runs:
        raise RuntimeError(f"expected {runs} timings, got {len(samples)}")
    info = {key.removeprefix("CLIFFGUARD_").lower(): values[0]
            for key, values in fields.items() if key != "CLIFFGUARD_TIME_MS"}
    return replace(summarize(samples), info=info)


# --- numerical parity ---------------------------------------------------

@dataclass(frozen=True)
class Parity:
    passed: bool
    max_abs_diff: float
    tolerance: float


def load_array(path: str | Path, dtype: str) -> list[float]:
    """Read a raw little-endian dump written by the native driver."""
    data = Path(path).read_bytes()
    size = {"fp16": 2, "bf16": 2, "fp32": 4, "fp64": 8}[dtype]
    if len(data) % size:
        raise ValueError(f"{path}: size is not a multiple of {size}")
    count = len(data) // size
    if dtype == "bf16":  # the upper 16 bits of an fp32
        return [struct.unpack("<f", b"\0\0" + data[i:i + 2])[0]
                for i in range(0, len(data), 2)]
    code = {"fp16": "e", "fp32": "f", "fp64": "d"}[dtype]
    return list(struct.unpack(f"<{count}{code}", data))


def max_abs_diff(reference: Sequence[float], candidate: Sequence[float]) -> float:
    """inf on a NaN or infinity that the other side does not match."""
    if len(reference) != len(candidate):
        raise ValueError(f"length mismatch: {len(reference)} vs {len(candidate)}")
    worst = 0.0
    for a, b in zip(reference, candidate):
        if a == b or (math.isnan(a) and math.isnan(b)):
            continue
        diff = abs(a - b)
        if math.isnan(diff):
            return math.inf
        worst = max(worst, diff)
    return worst


def check_parity(
    reference: Sequence[float], candidate: Sequence[float], dtype: str
) -> Parity:
    try:
        tolerance = TOLERANCES[dtype]
    except KeyError:
        raise ValueError(f"unknown dtype {dtype!r}") from None
    if not reference:
        raise ValueError("nothing to compare")
    diff = max_abs_diff(reference, candidate)
    return Parity(diff <= tolerance, diff, tolerance)


# --- compute-sanitizer --------------------------------------------------

@dataclass(frozen=True)
class SanitizerResult:
    status: str  # "passed", "failed" or "skipped" (tool not installed)
    output: str = ""


def run_compute_sanitizer(
    command: Sequence[str],
    *,
    tool: str = "memcheck",
    executable: str = "compute-sanitizer",
    timeout: float = 1800,
    run: Run = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
) -> SanitizerResult:
    path = which(executable)
    if path is None:
        return SanitizerResult("skipped", f"{executable} not found on PATH")
    proc = run(
        [path, "--tool", tool, "--error-exitcode", "99", *command],
        capture_output=True, text=True, timeout=timeout)
    return SanitizerResult(
        "passed" if proc.returncode == 0 else "failed", proc.stdout + proc.stderr)
