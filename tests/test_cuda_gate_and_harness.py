import math
import struct
import subprocess

import pytest

from cliffguard import bench_harness as bh
from cliffguard import cuda_gate as cg
from cliffguard.occupancy_wave import compute_occupancy
from cliffguard.parsers.ptxas_parser import KernelStats

PLAIN = """\
// extern __shared__ in a comment, setmaxnreg too
#include <cstdio>
__global__ void __launch_bounds__(256, 2) foo(float* x) {
    __shared__ float tile[256];
    const char* s = "} extern __shared__ {";
    x[0] = tile[0];
}
"""
BARE = "__global__ void foo(float* x) { x[0] = 1; }\n"


def codes(source, flags=(), arch="sm_80", **kw):
    return {r.code for r in cg.check_eligibility(source, "foo", flags, arch, **kw).refusals}


# --- kernel discovery and injection --------------------------------------

@pytest.mark.parametrize("header", [
    "__global__ void foo(int a)",
    "__global__ void __launch_bounds__(256) foo(int a)",
    "template <int N>\n__global__ void __launch_bounds__(N * (2), 3)\nfoo(int a = (1))",
    "__launch_bounds__(64) __global__ void foo(int a)",
    'extern "C" __global__ __attribute__((used)) void foo(int a)',
])
def test_pragma_lands_first_inside_the_body(header):
    source = f"__global__ void foo(int);\n{header}\n{{\n  a++;\n}}\n"
    out = cg.inject_pragma(source, "foo")
    brace = out.index("{", out.index(header))
    assert out[brace + 1:].startswith(cg.PRAGMA_BLOCK)
    assert out.count("enable_smem_spilling") == 1
    assert cg.inject_pragma(out, "foo") == out


def test_pragma_text_and_guard():
    out = cg.inject_pragma(PLAIN, "foo")
    assert 'asm(".pragma \\"enable_smem_spilling\\";");' in out
    assert "#if defined(__CUDA_ARCH__) && (CUDART_VERSION >= 13000)" in out
    assert out.index("enable_smem_spilling") < out.index("__shared__ float tile")


def test_only_the_named_kernel_is_changed():
    source = BARE + BARE.replace("foo", "bar")
    out = cg.inject_pragma(source, "bar")
    assert out.index("enable_smem_spilling") > out.index("bar(")


def test_missing_kernel_and_macro_definition():
    with pytest.raises(ValueError):
        cg.inject_pragma("#define K __global__ void foo()\n", "foo")


def test_set_launch_bounds_replaces_or_inserts():
    assert "__launch_bounds__(512, 3) foo(" in cg.set_launch_bounds(PLAIN, "foo", 512, 3)
    assert "void __launch_bounds__(128, 4) foo(" in cg.set_launch_bounds(BARE, "foo", 128, 4)
    with pytest.raises(ValueError):
        cg.set_launch_bounds("__global__ void __maxnreg__(32) foo() {}", "foo", 64, 1)


def test_macro_before_global_and_digit_separators():
    source = ("ALIGN(4) __global__ void foo(int a) { f(1'000, \"} extern __shared__\", 2'000); }\n")
    assert "foo" in cg.find_kernels(source)
    assert codes(source, will_add_launch_bounds=True) == set()


# --- eligibility ---------------------------------------------------------

def test_eligible_kernel_ignores_comments_and_strings():
    assert cg.check_eligibility(PLAIN, "foo", ["-O3", "-g", "-rdc=false"], "sm_75").eligible


@pytest.mark.parametrize("extra,code", [
    ("extern __shared__ float d[];", cg.Refusal.EXTERN_SHARED),
    ("extern __shared__ __align__(16) char d[];", cg.Refusal.EXTERN_SHARED),
    ('__device__ void f() { asm volatile("setmaxnreg.inc.sync.aligned.u32 40;"); }',
     cg.Refusal.SETMAXNREG),
    ("__device__ __noinline__ void f() {}", cg.Refusal.DEVICE_ABI_CALL),
    ("__device__ __attribute__((noinline)) void f() {}", cg.Refusal.DEVICE_ABI_CALL),
    ("extern __device__ void f();", cg.Refusal.DEVICE_ABI_CALL),
])
def test_source_refusals(extra, code):
    assert codes(extra + "\n" + PLAIN) == {code}


@pytest.mark.parametrize("flags,code", [
    (["-rdc=true"], cg.Refusal.RDC),
    (["-rdc", "true"], cg.Refusal.RDC),
    (["--relocatable-device-code=true"], cg.Refusal.RDC),
    (["-dc"], cg.Refusal.RDC),
    (["-G"], cg.Refusal.DEVICE_DEBUG),
    (["--device-debug"], cg.Refusal.DEVICE_DEBUG),
    (["-ewp"], cg.Refusal.EXTENSIBLE_WHOLE_PROGRAM),
    (["--extensible-whole-program"], cg.Refusal.EXTENSIBLE_WHOLE_PROGRAM),
])
def test_flag_refusals(flags, code):
    assert codes(PLAIN, flags) == {code}


def test_launch_bounds_arch_and_version_refusals():
    assert codes(BARE) == {cg.Refusal.MISSING_LAUNCH_BOUNDS}
    assert codes(BARE, will_add_launch_bounds=True) == set()
    assert codes("__global__ void __maxnreg__(64) foo() {}") == {cg.Refusal.MAXNREG}
    assert codes(PLAIN, arch="sm_70") == {cg.Refusal.ARCH_TOO_OLD}
    assert codes(PLAIN, cuda_version=(12, 9)) == {cg.Refusal.CUDA_TOO_OLD}
    assert codes(PLAIN, cuda_version=(13, 1)) == set()


# --- precedence ----------------------------------------------------------

def test_precedence_conflicts():
    both = "__global__ void __launch_bounds__(64) __maxnreg__(32) foo() {}"
    assert [c.fatal for c in cg.detect_precedence_conflicts(both, "foo")] == [True]
    (ignored,) = cg.detect_precedence_conflicts(PLAIN, "foo", ["-maxrregcount=64"])
    assert not ignored.fatal and "ignored" in ignored.message
    assert cg.detect_precedence_conflicts(BARE, "foo", ["-maxrregcount=64"]) == []


@pytest.mark.parametrize("flags", [
    ["-maxrregcount=64"], ["--maxrregcount", "64"], ["-Xptxas=-maxrregcount=64"],
    ["-Xptxas", "-maxrregcount=64"], ["-Xptxas", "--maxrregcount", "-Xptxas", "64"],
    ["-Xptxas=--maxrregcount,64"],
])
def test_strip_maxrregcount(flags):
    assert cg.strip_maxrregcount(["-O3", *flags, "-lm"]) == ["-O3", "-lm"]


# --- frontier ------------------------------------------------------------

def test_frontier_is_cliff_aligned_and_pruned():
    plain = cg.generate_frontier("sm_80", [256], 0, allow_smem_spilling=False)
    assert [(c.min_blocks_per_sm, c.reg_cap) for c in plain] == [
        (1, 255), (2, 128), (3, 80), (4, 64), (5, 48), (6, 40), (8, 32)]
    assert {c.smem_carveout_kb for c in plain} == {0}
    assert not any(c.enable_smem_spilling for c in plain)


def test_frontier_respects_smem_and_arch_limits():
    frontier = cg.generate_frontier("sm_86", [256], 30 * 1024)
    assert max(c.min_blocks_per_sm for c in frontier) <= 3
    for c in frontier:
        assert c.smem_carveout_kb * 1024 >= c.min_blocks_per_sm * 30 * 1024
    assert any(c.enable_smem_spilling for c in frontier)
    assert {c.smem_carveout_kb for c in cg.generate_frontier("sm_75", [256])} == {None}


# --- guards and pipeline -------------------------------------------------

def occ(arch, regs, smem):
    return compute_occupancy(arch, 256, regs, smem)


def stats(spill=0, smem=0, regs=32):
    return KernelStats("foo", "sm_86", regs, smem, spill_stores_bytes=spill)


@pytest.mark.parametrize("arch", ["sm_86", "sm_89"])
def test_collapse_guard(arch):
    base, small = occ(arch, 32, 0), occ(arch, 32, 46080)
    assert small.b_res < base.b_res
    # No spill reduction, or too little to cover the loss.
    assert cg.occupancy_collapse_guard(arch, base, stats(), small, stats())
    assert cg.occupancy_collapse_guard(arch, base, stats(100), small, stats(90))
    assert cg.occupancy_collapse_guard(arch, base, stats(100), small, stats(0)) is None
    assert cg.occupancy_collapse_guard(arch, base, stats(), base, stats()) is None


def test_collapse_guard_only_on_100kb_parts():
    base, small = occ("sm_90", 32, 0), occ("sm_90", 32, 98 * 1024)
    assert cg.occupancy_collapse_guard("sm_90", base, stats(), small, stats()) is None


def test_spill_increase_guard():
    assert cg.spill_increase_guard(stats(64), stats(128))
    assert cg.spill_increase_guard(stats(64), stats(64)) is None
    assert cg.spill_increase_guard(stats(64), stats(0)) is None


def fake_compiler(arch, spill_plain, spill_pragma, smem_pragma=0, log=None):
    def compile_(source, flags):
        if log is not None:
            log.append((source, tuple(flags)))
        pragma = "enable_smem_spilling" in source
        spill = spill_pragma if pragma else spill_plain
        smem = smem_pragma if pragma else 0
        return cg.CompileResult(0, (
            f"ptxas info    : Compiling entry function '_Z3fooPf' for '{arch}'\n"
            f"ptxas info    : Function properties for _Z3fooPf\n"
            f"    0 bytes stack frame, {spill} bytes spill stores, 0 bytes spill loads\n"
            f"ptxas info    : Used 32 registers, used 0 barriers, {smem} bytes smem\n"))
    return compile_


def gate(compiler, arch="sm_86", source=BARE, **kw):
    return cg.run_gate(source, "foo", arch, compiler, threads_per_block=[256], **kw)


def spilling(report):
    return [e for e in report.evaluations if e.candidate.enable_smem_spilling]


def test_pipeline_rejects_occupancy_collapse():
    report = gate(fake_compiler("sm_86", 0, 0, smem_pragma=46080))
    assert spilling(report) and not any(e.accepted for e in spilling(report))
    assert any("severe occupancy drop" in r for e in spilling(report) for r in e.reasons)


def test_pipeline_rejects_spill_increase():
    report = gate(fake_compiler("sm_90", 64, 128), arch="sm_90")
    assert all("non-monotonic" in e.reasons[0] for e in spilling(report) if e.occupancy.b_res)
    assert all(e.accepted for e in report.evaluations if not e.candidate.enable_smem_spilling)


def test_pipeline_accepts_good_spilling_and_dedupes_builds():
    log = []
    report = gate(fake_compiler("sm_90", 64, 0, 4096, log), arch="sm_90",
                  flags=["-maxrregcount=40"])
    assert any(e.accepted for e in spilling(report))
    builds = {e.candidate.build_key for e in report.evaluations}
    assert len(log) == len(builds) + 1  # plus the baseline
    base_source, base_flags = log[0]
    assert base_source == BARE and base_flags == ("-maxrregcount=40",)
    assert all(flags == () for _, flags in log[1:])


def test_pipeline_ineligible_kernel_gets_no_pragma():
    log = []
    report = gate(fake_compiler("sm_86", 0, 0, log=log), flags=["-G"])
    assert not report.eligibility.eligible and not spilling(report)
    assert not any("enable_smem_spilling" in s for s, _ in log)


def test_pipeline_detects_old_toolkit_from_compiler():
    class Old:
        def __call__(self, source, flags):
            return fake_compiler("sm_86", 0, 0)(source, flags)

        def cuda_version(self):
            return (12, 8)

    report = gate(Old())
    assert not spilling(report)
    assert report.eligibility.refusals[0].code is cg.Refusal.CUDA_TOO_OLD


def test_pipeline_compile_errors():
    good = fake_compiler("sm_86", 0, 0)

    def c7800(source, flags):
        if "enable_smem_spilling" in source:
            return cg.CompileResult(0, "warning C7800: ...")
        return good(source, flags)

    assert all("C7800" in e.reasons[0] for e in spilling(gate(c7800)))
    with pytest.raises(RuntimeError):
        gate(lambda s, f: cg.CompileResult(1, "boom"))
    with pytest.raises(RuntimeError, match="no ptxas statistics"):
        gate(fake_compiler("sm_80", 0, 0))
    with pytest.raises(ValueError):
        gate(good, source="__global__ void __maxnreg__(32) foo() {}")


def test_nvcc_command_and_missing_compiler():
    compiler = cg.NvccCompiler("sm_90", nvcc="/nonexistent/nvcc", include_dir="/src")
    cmd = compiler.command("k.cu", ["-O3"])
    assert "-arch=sm_90" in cmd and "-Xptxas=-v" in cmd and "/src" in cmd
    assert "-arch=sm_90" not in compiler.command("k.cu", ["-arch=sm_80"])
    assert compiler("x", []).returncode == 127
    assert compiler.cuda_version() is None


# --- harness -------------------------------------------------------------

def test_benchmark_warmup_flush_and_quantiles():
    runner = bh.DryRunRunner([100.0] * 50 + [float(i) for i in range(1, 32)])
    result = bh.benchmark(runner.time_once, runner.flush_l2, runs=31)
    assert (runner.launches, runner.flushes) == (81, 31)
    assert (result.p20_ms, result.median_ms, result.p80_ms) == (7.0, 16.0, 25.0)


def test_too_few_runs_and_bad_samples():
    runner = bh.DryRunRunner()
    with pytest.raises(ValueError):
        bh.benchmark(runner.time_once, runner.flush_l2, runs=29)
    with pytest.raises(ValueError):
        bh.summarize([1.0] * 29 + [0.0])


def test_geomean_and_regret():
    assert bh.geometric_mean([1, 4]) == pytest.approx(2.0)
    assert bh.selection_regret(8, 10) == pytest.approx(0.2)
    assert bh.selection_regret(5, 5) == 0
    for bad in (lambda: bh.geometric_mean([]), lambda: bh.geometric_mean([1, 0]),
                lambda: bh.selection_regret(2, 1)):
        with pytest.raises(ValueError):
            bad()


@pytest.mark.parametrize("dtype,tol", [
    ("fp16", 1e-3), ("bf16", 1e-3), ("fp32", 1e-5), ("fp64", 1e-12)])
def test_parity_tolerances(dtype, tol):
    assert bh.check_parity([0.0], [tol * 0.9], dtype).passed
    assert not bh.check_parity([0.0], [tol * 1.1], dtype).passed


def test_parity_non_finite_and_errors():
    nan, inf = math.nan, math.inf
    assert bh.max_abs_diff([nan, inf], [nan, inf]) == 0
    assert bh.max_abs_diff([1.0], [nan]) == inf
    assert bh.max_abs_diff([inf], [-inf]) == inf
    for args in (([1.0], [], "fp32"), ([], [], "fp32"), ([1.0], [1.0], "int8")):
        with pytest.raises(ValueError):
            bh.check_parity(*args)


def test_load_array(tmp_path):
    path = tmp_path / "a.bin"
    for dtype, data in [("fp32", struct.pack("<2f", 1.5, -2)),
                        ("fp64", struct.pack("<2d", 1.5, -2)),
                        ("fp16", struct.pack("<2e", 1.5, -2)),
                        ("bf16", bytes.fromhex("c03f00c0"))]:
        path.write_bytes(data)
        assert bh.load_array(path, dtype) == [1.5, -2.0], dtype


def completed(stdout="", returncode=0):
    return lambda cmd, **kw: subprocess.CompletedProcess(cmd, returncode, stdout, "err")


def driver_output(runs=30, l2=100, flush=200):
    return (f"app noise\nCLIFFGUARD_L2_BYTES {l2}\nCLIFFGUARD_FLUSH_BYTES {flush}\n"
            + "CLIFFGUARD_TIME_MS 2.5\n" * runs)


def test_run_native():
    assert bh.run_native("drv", run=completed(driver_output())).median_ms == 2.5
    for run in (completed(driver_output(runs=29)), completed(driver_output(flush=100)),
                completed("CLIFFGUARD_TIME_MS 1\n"), completed(returncode=2)):
        with pytest.raises(RuntimeError):
            bh.run_native("drv", run=run)


def test_compute_sanitizer_hook():
    seen = []

    def run(cmd, **kw):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "ok", "")

    which = lambda name: "/opt/cs"
    assert bh.run_compute_sanitizer(["./drv"], run=run, which=which).status == "passed"
    assert seen[0] == ["/opt/cs", "--tool", "memcheck", "--error-exitcode", "99", "./drv"]
    assert bh.run_compute_sanitizer(
        ["./drv"], run=completed(returncode=99), which=which).status == "failed"
    assert bh.run_compute_sanitizer(["./drv"], which=lambda n: None).status == "skipped"


def test_native_header_is_present():
    assert (bh.NATIVE_INCLUDE_DIR / "cliffguard_bench.cuh").is_file()
