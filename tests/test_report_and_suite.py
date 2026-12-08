import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from cliffguard import cuda_gate as cg
from cliffguard import report as rp
from cliffguard.cli import main
from cliffguard.parsers import ncu_parser as ncu
from cliffguard.triton_plugin import JitStats, TritonCliffPruner

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))
import run_suite  # noqa: E402

SCRIPT = ROOT / "scripts" / "gpu_smoke_test.sh"


@pytest.fixture
def results(tmp_path):
    path = tmp_path / "results.json"
    subprocess.run([sys.executable, str(ROOT / "benchmarks" / "run_suite.py"),
                    "--mode", "dry-run", "--out", str(path)], check=True,
                   capture_output=True)
    return path


def test_dry_run_schema(results):
    data = json.loads(results.read_text())
    rp.validate_results(data)
    assert data["mode"] == "dry-run" and data["synthetic"] is True
    assert [b["name"] for b in data["benchmarks"]] == [
        "cfd", "lbm", "stencil3d", "fdtd2d", "md", "matmul", "fused_attention"]
    for b in data["benchmarks"]:
        assert set(b["variants"]) == set(rp.VARIANTS)
        assert {"median", "p20", "p80"} == set(b["variants"]["baseline"]["time_ms"])
    md = data["benchmarks"][4]
    assert md["negative_control"] and md["triage"]["abstain"]


@pytest.mark.parametrize("mutate", [
    lambda d: d.pop("mode"),
    lambda d: d.update(synthetic=False),
    lambda d: d["benchmarks"][0]["variants"].pop("smem_spill"),
    lambda d: d["benchmarks"][0]["variants"]["baseline"].pop("parity"),
])
def test_schema_violations(results, mutate):
    data = json.loads(results.read_text())
    mutate(data)
    with pytest.raises(ValueError):
        rp.validate_results(data)


def test_report_cli(results, tmp_path):
    out = tmp_path / "report.html"
    assert main(["report", str(results), "-o", str(out)]) == 0
    html = out.read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>") and html.rstrip().endswith("</html>")
    for section in ('id="summary"', 'id="cliff-chart"', 'id="comparison"',
                    "SYNTHETIC DRY-RUN DATA", "Geometric mean speedup",
                    "Tuning-time reduction", "Mean selection regret",
                    "Abstain accuracy", "COMPUTE_OR_BW_SATURATED", "✓ pass",
                    "fused_attention", "1.25×"):
        assert section in html, section
    assert not re.search(r'(src|href)\s*=\s*"https?:', html)  # works offline
    chart = json.loads(re.search(r'id="chart-data">(.*?)</script>', html, re.S)[1])
    assert len(chart) == 7
    assert all(step[0] % 8 == 0 or step[0] == 255
               for c in chart for curve in c["curves"] for step in curve["steps"])


def test_summary_and_real_run_has_no_banner(results):
    data = json.loads(results.read_text())
    s = rp.summarize_results(data)
    assert s["geomean_speedup"] == pytest.approx(1.25)
    assert (s["speedup_n"], s["abstain_accuracy"]) == (6, 1.0)
    data.update(mode="gpu", synthetic=False)
    assert "SYNTHETIC" not in rp.render_report(data)


def test_report_escapes_input_and_lists_failures(results):
    data = json.loads(results.read_text())
    data["benchmarks"][0]["name"] = "</script><img src=x>"
    data["benchmarks"][1] = {"name": "lbm", "kind": "cuda", "negative_control": False,
                             "status": "error", "error": "<b>boom</b>"}
    html = rp.render_report(data)
    assert "<img src=x>" not in html and "<b>boom</b>" not in html
    assert 'id="not-run"' in html


def test_report_cli_rejects_bad_input(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    assert main(["report", str(bad)]) == 2


# --- suite internals with a fake GPU --------------------------------------

@pytest.mark.parametrize("name,saturated", [("stencil3d", False), ("md", True)])
def test_run_cuda_with_mocked_compiler_and_gpu(tmp_path, monkeypatch, name, saturated):
    kernel = run_suite.CUDA_BENCHMARKS[name][1]

    class FakeCompiler(run_suite.BinaryCompiler):
        def __call__(self, source, flags):
            spill = 64 if flags else 0
            return cg.CompileResult(0, (
                f"ptxas info    : Compiling entry function '{kernel}' for 'sm_80'\n"
                f"ptxas info    : Function properties for {kernel}\n"
                f"    0 bytes stack frame, {spill} bytes spill stores, "
                "0 bytes spill loads\n"
                "ptxas info    : Used 66 registers\n"))

        def cuda_version(self):
            return (13, 0)

    def run_native(binary, *, dump, extra_args=()):
        Path(dump).write_bytes(b"\0" * 8)
        ms = 2.0 if extra_args else 3.0  # gate candidates are "faster"
        return run_suite.bh.BenchResult(ms, ms, ms, (ms,) * 30,
                                        {"sms": "108", "cc": "sm_80"})

    def profile(binary, kernel_name):
        metrics = {"sm__throughput.avg.pct_of_peak_sustained_elapsed":
                   90.0 if saturated else 30.0}
        return ncu.NcuKernel(kernel_name, metrics=metrics), ""

    monkeypatch.setattr(run_suite.bh, "run_native", run_native)
    monkeypatch.setattr(run_suite, "profile", profile)
    result = run_suite.run_cuda(name, "sm_80", FakeCompiler("sm_80", tmp_path))
    data = run_suite.build_results("gpu", {"arch": "sm_80"}, [result])
    chosen = data["benchmarks"][0]["variants"]["cliffguard"]
    if saturated:
        assert result["triage"]["abstain"]
        assert chosen["config"] == "baseline (kept)"
        assert result["selection_regret"] == pytest.approx(1 - 2.0 / 3.0)
    else:
        # 66 registers is just above a cliff: the gate runs, a faster build wins.
        assert not result["triage"]["abstain"]
        assert chosen["time_ms"]["median"] == 2.0
        assert result["selection_regret"] == 0.0


def test_gpu_mode_without_a_gpu(monkeypatch, tmp_path):
    def missing():
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(run_suite, "detect_arch", missing)
    assert run_suite.main(["--out", str(tmp_path / "r.json")]) == 2
    assert not (tmp_path / "r.json").exists()


@pytest.mark.parametrize("name", run_suite.CUDA_BENCHMARKS)
def test_benchmark_sources_are_gateable(name):
    filename, kernel, _, _ = run_suite.CUDA_BENCHMARKS[name]
    source = (ROOT / "benchmarks" / filename).read_text()
    assert cg.check_eligibility(source, kernel, (), "sm_80",
                                will_add_launch_bounds=True).eligible


def test_smoke_kernel_pressure():
    source = (ROOT / "benchmarks" / "smoke_reg_spill.cu").read_text()
    decl = cg.find_kernels(source)["smoke_reg_spill"]
    assert decl.launch_bounds == ("CG_TPB", "4")  # 64-register cap
    assert len(re.findall(r"float v\d\d = in\[", source)) == 96


# --- smoke script ----------------------------------------------------------

def test_smoke_script_is_executable_and_parses():
    assert os.access(SCRIPT, os.X_OK)
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


def test_smoke_script_queries_every_parser_metric():
    text = SCRIPT.read_text()
    for metric in run_suite.ncu_metrics():
        if not metric.startswith("smsp__average_warps"):
            assert metric in text, metric
    for reason in run_suite.STALL_REASONS:
        assert reason in text


def test_smoke_script_without_gpu_fails_cleanly(tmp_path):
    # Run a copy so that only the temporary artifacts directory is touched.
    copy = tmp_path / "scripts" / "smoke.sh"
    copy.parent.mkdir()
    copy.write_text(SCRIPT.read_text())
    proc = subprocess.run(["/bin/bash", str(copy)], capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin"})
    assert proc.returncode == 1 and "nvidia-smi not found" in proc.stdout


# --- require_wave_reduction -------------------------------------------------

class Config:
    def __init__(self, kwargs, num_warps=4, num_stages=3, num_ctas=1,
                 maxnreg=None, pre_hook=None):
        self.kwargs, self.num_warps, self.num_stages = kwargs, num_warps, num_stages
        self.num_ctas, self.maxnreg, self.pre_hook = num_ctas, maxnreg, pre_hook

    def all_kwargs(self):
        extra = {} if self.maxnreg is None else {"maxnreg": self.maxnreg}
        return {**self.kwargs, "num_warps": self.num_warps, **extra}


@pytest.mark.parametrize("require,expected", [(False, [None, 64]), (True, [None])])
def test_require_wave_reduction(require, expected):
    pruner = TritonCliffPruner(
        "sm_80", jit=lambda c, n, k: JitStats(c.maxnreg or 66, 0, 0),
        grid_estimator=lambda p, a: 700, min_wave_efficiency=0.0,
        require_wave_reduction=require)  # one wave at 7 or 8 blocks/SM
    out = pruner.early_config_prune([Config({})], {})
    assert [c.maxnreg for c in out] == expected


def test_require_wave_reduction_defaults_off():
    assert TritonCliffPruner("sm_80").require_wave_reduction is False
