import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from cliffguard import cuda_gate as cg
from cliffguard import triton_plugin as tp
from cliffguard.cli import main
from cliffguard.occupancy_wave import compute_occupancy
from cliffguard.parsers.ptxas_parser import KernelStats

FIXTURES = Path(__file__).parent / "fixtures"


class Config:
    """Mirrors triton.Config's constructor and all_kwargs()."""

    def __init__(self, kwargs, num_warps=4, num_stages=3, num_ctas=1,
                 maxnreg=None, pre_hook=None):
        self.kwargs, self.num_warps, self.num_stages = kwargs, num_warps, num_stages
        self.num_ctas, self.maxnreg, self.pre_hook = num_ctas, maxnreg, pre_hook

    def all_kwargs(self):
        out = {**self.kwargs, "num_warps": self.num_warps,
               "num_ctas": self.num_ctas, "num_stages": self.num_stages}
        if self.maxnreg is not None:
            out["maxnreg"] = self.maxnreg
        return out


def cfg(m=64, n=64, k=32, **kw):
    return Config({"BLOCK_M": m, "BLOCK_N": n, "BLOCK_K": k}, **kw)


BIG = {"M": 8192, "N": 8192, "K": 8192}


def pruner(jit=None, **kw):
    kw.setdefault("dtype_bytes", 2)
    return tp.TritonCliffPruner("sm_80", jit=jit, **kw)


def mock_jit(regs_by_m, spills=lambda c: 0, calls=None):
    def jit(config, nargs, kwargs):
        if calls is not None:
            calls.append(config)
        regs = config.maxnreg or regs_by_m[config.kwargs["BLOCK_M"]]
        return tp.JitStats(regs, 4096, spills(config))
    return jit


def variants(configs):
    return {(c.kwargs["BLOCK_M"], c.maxnreg) for c in configs if c.maxnreg}


# --- analytical filter ---------------------------------------------------

def test_smem_overflow_is_rejected():
    small, huge = cfg(), cfg(512, 512, 64)  # 24 KB and 384 KB
    p = pruner()
    assert p.early_config_prune([small, huge], BIG) == [small]
    assert any("SMEM overflow" in line for line in p.log)


def test_custom_smem_estimator():
    p = pruner(smem_estimator=lambda params, nargs: params["BLOCK_M"] * 2048)
    keep, drop = cfg(64), cfg(128)
    assert p.early_config_prune([keep, drop], BIG) == [keep]


def test_dtype_bytes_inferred_from_tensor_arguments():
    p = tp.TritonCliffPruner("sm_80")
    nargs = {**BIG, "a": SimpleNamespace(element_size=lambda: 4)}
    assert p.estimate_smem(cfg(), nargs) == 3 * 128 * 32 * 4


def test_low_wave_efficiency_is_rejected():
    nargs = {"M": 1088, "N": 1024}  # 272 blocks of 64x64, 1088 of 32x32
    p = pruner(num_sms=108, min_wave_efficiency=0.9,
               grid_estimator=lambda params, a: params["grid"])
    full = Config({"grid": 1728})  # one full wave at 16 blocks/SM
    poor = Config({"grid": 1729})  # a second, nearly empty wave
    assert p.early_config_prune([full, poor], nargs) == [full]
    assert any("wave efficiency" in line for line in p.log)


def test_never_returns_empty():
    p = pruner(grid_estimator=lambda params, a: params["grid"])
    a, b = Config({"grid": 1}), Config({"grid": 2})
    assert p.early_config_prune([a, b], {}) == [b]  # best of a poor set
    huge = [cfg(512, 512, 64)]
    with pytest.warns(UserWarning):
        assert pruner().early_config_prune(huge, BIG) == huge


# --- JIT and snapping ----------------------------------------------------

def test_cliff_snapping_66_and_42_but_not_64():
    configs = [cfg(32), cfg(64), cfg(128)]
    p = pruner(mock_jit({32: 66, 64: 42, 128: 64}))
    out = p.early_config_prune(configs, BIG)
    assert out[:3] == configs
    assert variants(out) == {(32, 64), (64, 40)}


def test_no_snap_when_waves_would_not_drop():
    p = pruner(mock_jit({64: 66}), require_wave_reduction=True)
    # 4096 blocks: 6 waves at 7 blocks/SM, 5 at 8.
    assert variants(p.early_config_prune([cfg()], {"M": 4096, "N": 4096})) == {(64, 64)}
    # 384 blocks: one wave either way.
    assert variants(p.early_config_prune([cfg()], {"M": 512, "N": 3072})) == set()


def test_problem_size_passed_as_keywords():
    p = pruner(mock_jit({64: 66}), require_wave_reduction=True)
    out = p.early_config_prune([cfg()], {}, M=512, N=3072)
    assert variants(out) == set()


def test_variant_cap_prefers_smallest_distance():
    p = pruner(mock_jit({32: 70, 64: 65}), max_synthesized_variants=1)
    assert variants(p.early_config_prune([cfg(32), cfg(64)], BIG)) == {(64, 64)}
    p = pruner(mock_jit({32: 70}), max_synthesized_variants=0)
    assert variants(p.early_config_prune([cfg(32)], BIG)) == set()


def test_variant_rejected_when_spills_grow():
    p = pruner(mock_jit({64: 66}, spills=lambda c: 128 if c.maxnreg else 0))
    assert variants(p.early_config_prune([cfg()], BIG)) == set()
    assert any("spills grew" in line for line in p.log)


def test_compile_failures_are_dropped():
    def jit(config, nargs, kwargs):
        if config.kwargs["BLOCK_M"] == 32:
            raise RuntimeError("boom")
        return tp.JitStats(64, 0, 0)

    good = cfg(64)
    assert pruner(jit).early_config_prune([cfg(32), good], BIG) == [good]

    def broken(*a):
        raise RuntimeError("no GPU")

    with pytest.warns(UserWarning):
        assert pruner(broken).early_config_prune([good], BIG) == [good]


def test_perf_model_works_with_triton_calling_convention():
    p = pruner(mock_jit({64: 66}))
    hooks = p.prune_configs_by(top_k=1)
    assert set(hooks) == {"early_config_prune", "perf_model", "top_k"}
    parent, variant = hooks["early_config_prune"]([cfg()], BIG)
    costs = [hooks["perf_model"](**BIG, **c.all_kwargs()) for c in (parent, variant)]
    assert costs[1] < costs[0]
    assert hooks["perf_model"](**BIG, BLOCK_M=7) == float("inf")


def test_triton_jit_uses_warmup_and_ptxas():
    seen = {}

    def warmup(*args, **kw):
        seen.update(args=args, kw=kw)
        return SimpleNamespace(asm={"ptx": ".version 9.0"},
                               metadata=SimpleNamespace(shared=1234))

    autotuner = SimpleNamespace(fn=SimpleNamespace(warmup=warmup))
    log = (FIXTURES / "ptxas_cuda13_no_smem_spilling.log").read_text()
    run = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", log)
    jit = tp.TritonJit(lambda: autotuner, pruner(), ptxas=__file__, run=run)
    assert jit(cfg(maxnreg=64), {"x": 1}, {}) == tp.JitStats(255, 1234, 352)
    assert seen["args"] == (1,) and seen["kw"]["maxnreg"] == 64
    assert "launch" not in seen["kw"] and seen["kw"]["grid"] == (1, 1, 1)


def test_imports_without_triton_or_torch():
    code = ("import sys, cliffguard.triton_plugin, cliffguard.cli; "
            "assert 'triton' not in sys.modules and 'torch' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_warmed_do_bench_order():
    events = []
    result = tp.warmed_do_bench(
        lambda: events.append("run"), prewarm=3,
        synchronize=lambda: events.append("sync"),
        do_bench=lambda fn, **kw: events.append(("bench", kw)) or [1, 2, 3],
        quantiles=(0.5, 0.2, 0.8))
    assert result == [1, 2, 3]
    assert events == ["run"] * 3 + ["sync", ("bench", {"quantiles": (0.5, 0.2, 0.8)})]


def test_flushed_bench_flushes_a_buffer_larger_than_l2():
    seen = {"flushes": 0}

    class Event:
        def __init__(self, **kw): pass
        def record(self): pass
        def synchronize(self): pass
        def elapsed_time(self, other): return 2.0

    def zero():
        seen["flushes"] += 1

    def empty(n, **kw):
        seen["bytes"] = n
        return SimpleNamespace(zero_=zero)

    torch = SimpleNamespace(uint8=None, empty=empty, cuda=SimpleNamespace(
        Event=Event, current_device=lambda: 0,
        get_device_properties=lambda d: SimpleNamespace(l2_cache_size=1000)))
    result = tp.flushed_bench(lambda: None, torch_module=torch)
    assert result.median_ms == 2.0
    assert seen == {"flushes": 30, "bytes": 2000}


# --- severe-drop threshold ------------------------------------------------

@pytest.mark.parametrize("arch", ["sm_86", "sm_89"])
def test_severe_drop_needs_enough_baseline_spill(arch):
    base = compute_occupancy(arch, 256, 32, 0)
    cand = compute_occupancy(arch, 256, 32, 46080)
    assert cand.b_res <= base.b_res / 2

    def guard(spill, **kw):
        return cg.occupancy_collapse_guard(
            arch, base, KernelStats("k", arch, spill_stores_bytes=spill),
            cand, KernelStats("k", arch), **kw)

    assert "severe occupancy drop" in guard(32)
    assert "severe occupancy drop" in guard(64)  # must exceed, not equal
    assert guard(65) is None
    assert guard(32, min_spill_bytes_for_severe_drop=16) is None


def test_mild_drop_is_not_subject_to_the_threshold():
    base = compute_occupancy("sm_86", 256, 32, 0)  # 6 blocks
    cand = compute_occupancy("sm_86", 256, 32, 25 * 1024)  # 4 blocks
    assert (base.b_res, cand.b_res) == (6, 4)
    assert cg.occupancy_collapse_guard(
        "sm_86", base, KernelStats("k", "sm_86", spill_stores_bytes=8),
        cand, KernelStats("k", "sm_86")) is None


# --- CLI ------------------------------------------------------------------

def cli_json(capsys, *argv):
    assert main([*argv, "--json"]) == 0
    return json.loads(capsys.readouterr().out)


def test_cli_occupancy(capsys):
    argv = ["occupancy", "--arch", "sm_90", "--threads", "64", "--regs", "136",
            "--grid", "8192", "--num-sms", "132"]
    data = cli_json(capsys, *argv)
    assert data["occupancy"]["b_res"] == 6 and data["waves"]["waves"] == 11
    assert data["snap_down"] == {"max_regs": 128, "b_res": 8}
    assert main(argv) == 0
    assert "18.75%" in capsys.readouterr().out


def test_cli_triage(capsys):
    argv = ["triage", "--ptxas", str(FIXTURES / "ptxas_cuda13_no_smem_spilling.log"),
            "--ncu", str(FIXTURES / "ncu_l2_dram_thrash.csv")]
    (result,) = cli_json(capsys, *argv, "--kernel", "foo")
    assert result["regime"] == "L2_DRAM_SPILL_THRASHING" and not result["abstain"]
    assert main(argv) == 0
    assert "regime : L2_DRAM_SPILL_THRASHING" in capsys.readouterr().out


def test_cli_triage_refuses_to_guess(capsys):
    assert main(["triage", "--ptxas", str(FIXTURES / "ptxas_cuda12.log")]) == 2
    assert "narrow with --kernel" in capsys.readouterr().err
    assert main(["triage", "--ncu", str(FIXTURES / "ncu_md_saturated.csv"),
                 "--kernel", "other"]) == 2
    assert main(["triage"]) == 2
    capsys.readouterr()
    (r,) = cli_json(capsys, "triage", "--ptxas", str(FIXTURES / "ptxas_cuda12.log"),
                    "--kernel", "tiled")
    assert r["kernel"] == "_Z5tiledPf"


def test_cli_gate_dry_run(capsys, tmp_path):
    source = tmp_path / "k.cu"
    source.write_text("__global__ void __launch_bounds__(256) foo(float* x) {}\n")
    argv = ["gate", str(source), "--arch", "sm_86", "--dry-run"]
    data = cli_json(capsys, *argv)
    assert data["smem_spilling_eligible"] and data["candidates"]
    data = cli_json(capsys, *argv, "--flags=-G -maxrregcount=64")
    assert [r["code"] for r in data["refusals"]] == ["DEVICE_DEBUG"]
    assert data["conflicts"] and not any(
        c["candidate"]["enable_smem_spilling"] for c in data["candidates"])
    assert main(argv) == 0
    assert "nothing compiled" in capsys.readouterr().out


def test_cli_gate_errors(capsys, tmp_path):
    source = tmp_path / "k.cu"
    source.write_text("__global__ void foo() {}\n")
    assert main(["gate", str(source), "--arch", "sm_86", "--dry-run"]) == 2
    assert "--threads" in capsys.readouterr().err
    assert main(["gate", str(tmp_path / "no.cu"), "--arch", "sm_86"]) == 2
