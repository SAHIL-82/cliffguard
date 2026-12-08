"""CUDA 13.0 SMEM-spilling gate: eligibility, frontier, compile and guards.

The source scan is lexical. It sees only the given translation unit (not
included headers) and does not expand macros, so compiler output is checked
again after compilation (e.g. for C7800).
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Callable, Sequence

from .arch_specs import ArchSpec, get_arch
from .occupancy_wave import (
    InfeasibleLaunchBounds, Occupancy, compute_occupancy, launch_bounds_reg_cap,
)
from .parsers.ptxas_parser import KernelStats, parse_ptxas_log

MIN_CUDA = (13, 0)
COLLAPSE_ARCHS = ("sm_86", "sm_89")  # 100 KB of SMEM per SM
SEVERE_DROP = 0.5
MIN_SPILL_BYTES_FOR_SEVERE_DROP = 64
PRAGMA_BLOCK = (
    "\n#if defined(__CUDA_ARCH__) && (CUDART_VERSION >= 13000)\n"
    '    asm(".pragma \\"enable_smem_spilling\\";");\n'
    "#endif\n"
)


# --- source scanning ----------------------------------------------------

_TOKEN = re.compile(
    r'//[^\n]*|/\*.*?\*/|R"([^(\s]*)\(.*?\)\1"|"(?:\\.|[^"\\\n])*"|(?<![0-9])\'(?:\\.|[^\'\\\n])*\'',
    re.S,
)


def _blank(text: str) -> str:
    return re.sub(r"[^\n]", " ", text)


def _mask(source: str, keep_strings: bool = False) -> str:
    """Blank out comments (and string literals) while preserving offsets."""
    def repl(m: re.Match) -> str:
        token = m[0]
        if keep_strings and not token.startswith("/"):
            return token
        return _blank(token)
    return _TOKEN.sub(repl, source)


def _closing_paren(text: str, open_index: int) -> int:
    depth = 0
    for i in range(open_index, len(text)):
        depth += {"(": 1, ")": -1}.get(text[i], 0)
        if depth == 0:
            return i
    raise ValueError("unbalanced parentheses in source")


@dataclass(frozen=True)
class KernelDecl:
    name: str
    name_start: int
    body_start: int  # offset just after the opening brace
    launch_bounds: tuple[str, ...] | None = None
    launch_bounds_span: tuple[int, int] | None = None
    has_maxnreg: bool = False


_ATTRIBUTE = re.compile(r"\b(__launch_bounds__|__maxnreg__|__attribute__|__declspec|alignas)\s*\(")
_NAME_PAREN = re.compile(r"\b([A-Za-z_]\w*)\s*\(")


def find_kernels(source: str) -> dict[str, KernelDecl]:
    """All `__global__` function definitions in the source."""
    masked = _mask(source)
    # Preprocessor lines (e.g. `#define KERNEL __global__`) are not definitions.
    masked = re.sub(r"(?m)^[ \t]*#(?:[^\n]*\\\n)*[^\n]*", lambda m: _blank(m[0]), masked)
    kernels: dict[str, KernelDecl] = {}
    for start in (m.start() for m in re.finditer(r"\b__global__\b", masked)):
        # Attributes may precede __global__, so scan from the previous statement.
        head = max(masked.rfind(c, 0, start) for c in ";{}") + 1
        pos, bounds, span, maxnreg, name = head, None, None, False, None
        while name is None:
            attr = _ATTRIBUTE.search(masked, pos)
            ident = _NAME_PAREN.search(masked, pos)
            if ident is None:
                break
            if attr and attr.start() <= ident.start():
                end = _closing_paren(masked, attr.end() - 1)
                if attr[1] == "__launch_bounds__":
                    args = source[attr.end():end]
                    bounds = tuple(a.strip() for a in _split_args(args))
                    span = (attr.start(), end + 1)
                elif attr[1] == "__maxnreg__":
                    maxnreg = True
                pos = end + 1
            elif ident.start() < start:
                pos = ident.end()  # a macro call ahead of __global__
            else:
                name = ident
        if name is None:
            continue
        end = _closing_paren(masked, name.end() - 1)
        brace = re.compile(r"[{;]").search(masked, end + 1)
        if brace is None or brace[0] == ";":
            continue  # declaration only
        kernels[name[1]] = KernelDecl(
            name[1], name.start(), brace.end(), bounds, span, maxnreg)
    return kernels


def _split_args(text: str) -> list[str]:
    parts, depth, last = [], 0, 0
    for i, ch in enumerate(text):
        depth += {"(": 1, ")": -1}.get(ch, 0)
        if ch == "," and depth == 0:
            parts.append(text[last:i])
            last = i + 1
    return parts + [text[last:]]


def _kernel(source: str, name: str) -> KernelDecl:
    try:
        return find_kernels(source)[name]
    except KeyError:
        raise ValueError(f"no __global__ definition of {name!r} found") from None


# --- eligibility and precedence -----------------------------------------

class Refusal(str, Enum):
    EXTERN_SHARED = "extern __shared__ (dynamic shared memory)"
    RDC = "relocatable device code (-rdc=true)"
    DEVICE_DEBUG = "device debug (-G)"
    EXTENSIBLE_WHOLE_PROGRAM = "extensible whole program (-ewp)"
    SETMAXNREG = "setmaxnreg (dynamic register reallocation)"
    DEVICE_ABI_CALL = "non-inlined device-ABI call (C7800)"
    MISSING_LAUNCH_BOUNDS = "no explicit __launch_bounds__"
    MAXNREG = "__maxnreg__ excludes the required __launch_bounds__"
    ARCH_TOO_OLD = "architecture older than sm_75"
    CUDA_TOO_OLD = "CUDA toolkit older than 13.0"


@dataclass(frozen=True)
class RefusalReason:
    code: Refusal
    detail: str


@dataclass(frozen=True)
class Eligibility:
    refusals: tuple[RefusalReason, ...] = ()

    @property
    def eligible(self) -> bool:
        return not self.refusals


def _has_flag(flags: Sequence[str], names: Sequence[str], value: str | None = None) -> bool:
    """Match `-f`, or with value: `-f=value` / `-f value`."""
    for i, flag in enumerate(flags):
        key, eq, val = flag.partition("=")
        if key in names:
            if value is None:
                return True
            if (val if eq else "".join(flags[i + 1:i + 2])) == value:
                return True
    return False


def check_eligibility(
    source: str,
    kernel: str,
    flags: Sequence[str] = (),
    arch: str = "sm_80",
    *,
    cuda_version: tuple[int, int] | None = None,
    will_add_launch_bounds: bool = False,
) -> Eligibility:
    """All reasons why enable_smem_spilling must not be used on this kernel."""
    decl = _kernel(source, kernel)
    code = _mask(source)
    with_strings = _mask(source, keep_strings=True)  # setmaxnreg hides in asm()
    found: list[RefusalReason] = []

    def refuse(reason: Refusal, detail: str) -> None:
        found.append(RefusalReason(reason, detail))

    if re.search(r"\bextern\b[^;{}()]*\b__shared__\b|\b__shared__\b[^;{}()]*\bextern\b", code):
        refuse(Refusal.EXTERN_SHARED, "extern __shared__ declaration in source")
    if (_has_flag(flags, ("-rdc", "--relocatable-device-code"), "true")
            or _has_flag(flags, ("-dc", "--device-c"))):
        refuse(Refusal.RDC, "compile flags request relocatable device code")
    if _has_flag(flags, ("-G", "--device-debug")):
        refuse(Refusal.DEVICE_DEBUG, "compile flags include -G")
    if _has_flag(flags, ("-ewp", "--extensible-whole-program")):
        refuse(Refusal.EXTENSIBLE_WHOLE_PROGRAM, "compile flags include -ewp")
    if "setmaxnreg" in with_strings:
        refuse(Refusal.SETMAXNREG, "setmaxnreg appears in source")
    # Conservative: any of these anywhere in the translation unit.
    if re.search(r"\b__noinline__\b|\bnoinline\b", code):
        refuse(Refusal.DEVICE_ABI_CALL, "source marks a function noinline")
    elif re.search(r"\bextern\b(?:\s*\"C\")?[^;{}()]*\b__device__\b", code):
        refuse(Refusal.DEVICE_ABI_CALL, "source declares an external __device__ function")
    if decl.has_maxnreg:
        refuse(Refusal.MAXNREG, f"{kernel} uses __maxnreg__")
    elif decl.launch_bounds is None and not will_add_launch_bounds:
        refuse(Refusal.MISSING_LAUNCH_BOUNDS, f"{kernel} has no __launch_bounds__")
    if int(re.sub(r"\D", "", arch)) < 75:
        refuse(Refusal.ARCH_TOO_OLD, arch)
    if cuda_version is not None and cuda_version < MIN_CUDA:
        refuse(Refusal.CUDA_TOO_OLD, "%d.%d" % cuda_version)
    return Eligibility(tuple(found))


@dataclass(frozen=True)
class Conflict:
    fatal: bool
    message: str


def _is_maxrregcount(flag: str) -> bool:
    return bool(re.match(r"(?:-Xptxas[= ])?(?:.*,)?--?maxrregcount\b", flag))


def strip_maxrregcount(flags: Sequence[str]) -> list[str]:
    """Remove --maxrregcount in all spellings, including via -Xptxas."""
    out: list[str] = []
    skip_value = False
    for flag in flags:
        if skip_value and re.fullmatch(r"(?:-Xptxas=)?\d+", flag):
            skip_value = False
            continue
        if skip_value and flag == "-Xptxas":
            continue
        skip_value = False
        if _is_maxrregcount(flag):
            skip_value = not re.search(r"maxrregcount[= ,]\d+", flag)
            if out and out[-1] == "-Xptxas":
                out.pop()
            continue
        out.append(flag)
    return out


def detect_precedence_conflicts(
    source: str, kernel: str, flags: Sequence[str] = ()
) -> list[Conflict]:
    decl = _kernel(source, kernel)
    conflicts = []
    if decl.launch_bounds is not None and decl.has_maxnreg:
        conflicts.append(Conflict(
            True, "__launch_bounds__ and __maxnreg__ are mutually exclusive"))
    if any(map(_is_maxrregcount, flags)) and (decl.launch_bounds or decl.has_maxnreg):
        conflicts.append(Conflict(
            False, "--maxrregcount is silently ignored for this kernel"))
    return conflicts


# --- frontier -----------------------------------------------------------

@dataclass(frozen=True)
class Candidate:
    threads_per_block: int
    min_blocks_per_sm: int
    enable_smem_spilling: bool
    smem_carveout_kb: int | None  # None: arch has no carveout table
    reg_cap: int

    @property
    def build_key(self) -> tuple[int, int, bool]:
        """Carveout is a runtime setting and does not change the binary."""
        return (self.threads_per_block, self.min_blocks_per_sm, self.enable_smem_spilling)


def generate_frontier(
    arch: str | ArchSpec,
    threads_per_block: Sequence[int],
    smem_bytes: int = 0,
    *,
    allow_smem_spilling: bool = True,
) -> list[Candidate]:
    """Cliff-aligned candidates, with infeasible and dominated ones removed.

    Per block size, only the highest min_blocks_per_sm for each register cap is
    kept. Without spilling, only the smallest carveout that fits is kept.
    smem_bytes is the kernel's total shared memory before any spill space.
    """
    spec = get_arch(arch)
    candidates: list[Candidate] = []
    for tpb in threads_per_block:
        best_bpm: dict[int, int] = {}
        for bpm in range(1, spec.max_blocks + 1):
            try:
                cap = launch_bounds_reg_cap(spec, tpb, bpm)
            except InfeasibleLaunchBounds:
                continue
            occ = compute_occupancy(spec, tpb, cap, smem_bytes)
            if occ.b_res >= bpm:
                best_bpm[cap] = bpm
        for cap, bpm in sorted(best_bpm.items(), key=lambda kv: kv[1]):
            need = bpm * (-(-smem_bytes // spec.u_smem) * spec.u_smem)
            if spec.carveouts_kb is None:
                plain, spilling = [None], [None]
            else:
                plain = [kb for kb in spec.carveouts_kb if kb * 1024 >= need][:1]
                spilling = [kb for kb in spec.carveouts_kb if kb * 1024 > need]
            candidates += [Candidate(tpb, bpm, False, kb, cap) for kb in plain]
            if allow_smem_spilling:
                candidates += [Candidate(tpb, bpm, True, kb, cap) for kb in spilling]
    return candidates


# --- source rewriting ---------------------------------------------------

def inject_pragma(source: str, kernel: str) -> str:
    """Insert the guarded pragma as the first statement of the kernel body."""
    start = _kernel(source, kernel).body_start
    if source[start:].startswith(PRAGMA_BLOCK):
        return source
    return source[:start] + PRAGMA_BLOCK + source[start:]


def set_launch_bounds(source: str, kernel: str, tpb: int, min_bpm: int) -> str:
    decl = _kernel(source, kernel)
    if decl.has_maxnreg:
        raise ValueError(
            f"{kernel} uses __maxnreg__, which excludes __launch_bounds__")
    text = f"__launch_bounds__({tpb}, {min_bpm})"
    if decl.launch_bounds_span:
        a, b = decl.launch_bounds_span
        return source[:a] + text + source[b:]
    return source[:decl.name_start] + text + " " + source[decl.name_start:]


def render_candidate(source: str, kernel: str, candidate: Candidate) -> str:
    out = set_launch_bounds(
        source, kernel, candidate.threads_per_block, candidate.min_blocks_per_sm)
    return inject_pragma(out, kernel) if candidate.enable_smem_spilling else out


# --- compilation --------------------------------------------------------

@dataclass(frozen=True)
class CompileResult:
    returncode: int
    output: str


Compiler = Callable[[str, Sequence[str]], CompileResult]


class NvccCompiler:
    """Compile source text with nvcc, returning its combined output."""

    def __init__(self, arch: str, nvcc: str = "nvcc",
                 include_dir: str | Path | None = None, timeout: float = 600):
        self.arch, self.nvcc = arch, nvcc
        self.include_dir, self.timeout = include_dir, timeout

    def command(self, source_path: str, flags: Sequence[str]) -> list[str]:
        cmd = [self.nvcc, *flags]
        if not any(f.startswith(("-arch", "--gpu-architecture", "-gencode",
                                 "--generate-code")) for f in flags):
            cmd.append(f"-arch={self.arch}")
        if self.include_dir:
            cmd += ["-I", str(self.include_dir)]
        if "-Xptxas=-v" not in cmd:
            cmd.append("-Xptxas=-v")
        return cmd + ["-c", source_path, "-o", source_path + ".o"]

    def __call__(self, source: str, flags: Sequence[str]) -> CompileResult:
        with tempfile.TemporaryDirectory(prefix="cliffguard-") as tmp:
            path = Path(tmp) / "kernel.cu"
            path.write_text(source)
            try:
                proc = subprocess.run(
                    self.command(str(path), flags), capture_output=True,
                    text=True, timeout=self.timeout)
            except (OSError, subprocess.TimeoutExpired) as exc:
                return CompileResult(127, str(exc))
            return CompileResult(proc.returncode, proc.stdout + proc.stderr)

    def cuda_version(self) -> tuple[int, int] | None:
        try:
            out = subprocess.run([self.nvcc, "--version"], capture_output=True,
                                 text=True, timeout=60).stdout
        except (OSError, subprocess.TimeoutExpired):
            return None
        m = re.search(r"release (\d+)\.(\d+)", out)
        return (int(m[1]), int(m[2])) if m else None


def match_kernel(
    records: list[KernelStats], kernel: str, arch: str
) -> KernelStats | str:
    mangled = re.compile(rf"^_Z.*?(?<!\d){len(kernel)}{re.escape(kernel)}")
    hits = [r for r in records
            if r.arch == arch and (r.name == kernel or mangled.match(r.name))]
    if len(hits) == 1 and hits[0].registers is not None:
        return hits[0]
    if len(hits) > 1:
        return f"ambiguous: {len(hits)} ptxas entries match {kernel} on {arch}"
    return f"no ptxas statistics for {kernel} on {arch}"


@dataclass(frozen=True)
class Build:
    stats: KernelStats | None = None
    error: str | None = None


def _build(compiler: Compiler, source: str, flags: Sequence[str],
           kernel: str, arch: str) -> Build:
    result = compiler(source, flags)
    if "C7800" in result.output:
        return Build(error="compiler reported C7800 (non-inlined device-ABI call)")
    if result.returncode != 0:
        return Build(error=f"compile failed ({result.returncode}): {result.output[-2000:]}")
    match = match_kernel(parse_ptxas_log(result.output), kernel, arch)
    return Build(error=match) if isinstance(match, str) else Build(stats=match)


# --- regression guards --------------------------------------------------

def _spill_bytes(stats: KernelStats) -> int:
    return stats.spill_stores_bytes + stats.spill_loads_bytes


def occupancy_collapse_guard(
    arch: str, baseline: Occupancy, base_stats: KernelStats,
    cand: Occupancy, cand_stats: KernelStats,
    min_spill_bytes_for_severe_drop: int = MIN_SPILL_BYTES_FOR_SEVERE_DROP,
) -> str | None:
    """Reject a loss of residency on 100 KB parts that spill savings don't cover.

    Residency is compared in resident warps/SM so that block sizes can differ.
    "Covered" means the fraction of spill bytes removed is at least the fraction
    of resident warps lost. A loss of half or more additionally requires baseline
    spill bytes above min_spill_bytes_for_severe_drop, because tiny spills are
    likely absorbed by L1. This is a static heuristic, not a performance model.
    """
    if arch not in COLLAPSE_ARCHS:
        return None
    before, after = baseline.b_res * baseline.w_b, cand.b_res * cand.w_b
    if after >= before:
        return None
    lost = (before - after) / before
    spilled = _spill_bytes(base_stats)
    if lost >= SEVERE_DROP and spilled <= min_spill_bytes_for_severe_drop:
        return (f"severe occupancy drop on {arch}: resident warps/SM {before} -> "
                f"{after} ({lost:.0%} lost), but baseline spills are only {spilled} "
                f"bytes (need > {min_spill_bytes_for_severe_drop})")
    saved = (spilled - _spill_bytes(cand_stats)) / spilled if spilled else 0.0
    if saved >= lost:
        return None
    return (f"occupancy collapse on {arch}: resident warps/SM {before} -> {after} "
            f"({lost:.0%} lost) with only {max(saved, 0):.0%} spill reduction")


def spill_increase_guard(reference: KernelStats, cand: KernelStats) -> str | None:
    before, after = _spill_bytes(reference), _spill_bytes(cand)
    if after > before:
        return (f"non-monotonic ptxas spills: {before} -> {after} bytes "
                "after enabling SMEM spilling")
    return None


# --- pipeline -----------------------------------------------------------

@dataclass(frozen=True)
class Evaluation:
    candidate: Candidate
    accepted: bool
    reasons: tuple[str, ...] = ()
    stats: KernelStats | None = None
    occupancy: Occupancy | None = None


@dataclass(frozen=True)
class GateReport:
    baseline: KernelStats
    baseline_occupancy: Occupancy
    eligibility: Eligibility
    conflicts: tuple[Conflict, ...]
    evaluations: tuple[Evaluation, ...]

    @property
    def accepted(self) -> list[Evaluation]:
        return [e for e in self.evaluations if e.accepted]


def run_gate(
    source: str,
    kernel: str,
    arch: str,
    compiler: Compiler,
    *,
    flags: Sequence[str] = (),
    threads_per_block: Sequence[int],
    baseline_threads_per_block: int | None = None,
    dynamic_smem_bytes: int = 0,
    cuda_version: tuple[int, int] | None = None,
    max_workers: int = 4,
    min_spill_bytes_for_severe_drop: int = MIN_SPILL_BYTES_FOR_SEVERE_DROP,
) -> GateReport:
    """Compile the unchanged baseline and every candidate, then apply guards.

    "Accepted" means the candidate survived static checks and is worth
    benchmarking, not that it is faster. Changing threads_per_block also needs
    the host launch and any block-size-dependent kernel code to match.
    """
    spec = get_arch(arch)
    if cuda_version is None and hasattr(compiler, "cuda_version"):
        cuda_version = compiler.cuda_version()
    conflicts = detect_precedence_conflicts(source, kernel, flags)
    if any(c.fatal for c in conflicts) or _kernel(source, kernel).has_maxnreg:
        raise ValueError(
            f"{kernel} uses __maxnreg__; a __launch_bounds__ frontier would conflict")
    base_tpb = baseline_threads_per_block or threads_per_block[0]

    base = _build(compiler, source, list(flags), kernel, arch)
    if base.stats is None:
        raise RuntimeError(f"baseline build failed: {base.error}")
    base_occ = compute_occupancy(
        spec, base_tpb, base.stats.registers,
        base.stats.smem_bytes + dynamic_smem_bytes)

    eligibility = check_eligibility(
        source, kernel, flags, arch,
        cuda_version=cuda_version, will_add_launch_bounds=True)
    frontier = generate_frontier(
        spec, threads_per_block, base.stats.smem_bytes + dynamic_smem_bytes,
        allow_smem_spilling=eligibility.eligible)

    # Every spilling build needs its non-spilling twin as the reference.
    keys = {c.build_key: c for c in frontier}
    cand_flags = strip_maxrregcount(flags)

    def build(candidate: Candidate) -> Build:
        return _build(compiler, render_candidate(source, kernel, candidate),
                      cand_flags, kernel, arch)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        builds = dict(zip(keys, pool.map(build, keys.values())))

    evaluations = []
    for cand in frontier:
        built = builds[cand.build_key]
        if built.stats is None:
            evaluations.append(Evaluation(cand, False, (built.error,)))
            continue
        run_spec = (spec if cand.smem_carveout_kb is None
                    else replace(spec, smem_max_kb=cand.smem_carveout_kb))
        occ = compute_occupancy(
            run_spec, cand.threads_per_block, built.stats.registers,
            built.stats.smem_bytes + dynamic_smem_bytes)
        reasons = []
        if occ.b_res == 0:
            reasons.append("block cannot launch with this carveout")
        elif cand.enable_smem_spilling:
            twin = builds.get((*cand.build_key[:2], False))
            reference = twin.stats if twin and twin.stats else base.stats
            reasons += filter(None, (
                spill_increase_guard(reference, built.stats),
                occupancy_collapse_guard(
                    arch, base_occ, base.stats, occ, built.stats,
                    min_spill_bytes_for_severe_drop),
            ))
        evaluations.append(Evaluation(
            cand, not reasons, tuple(reasons), built.stats, occ))

    return GateReport(base.stats, base_occ, eligibility,
                      tuple(conflicts), tuple(evaluations))
