from pathlib import Path

import pytest

from cliffguard.parsers.ncu_parser import NcuKernel, parse_ncu_csv
from cliffguard.parsers.ptxas_parser import (
    KernelStats, LocalMemoryKind, classify_local_memory, parse_ptxas_log, scan_ptx,
)
from cliffguard.triage import Regime, diagnose

FIXTURES = Path(__file__).parent / "fixtures"


def read(name):
    return (FIXTURES / name).read_text()


def ptxas(name):
    return parse_ptxas_log(read(name))


def ncu(name):
    (kernel,) = parse_ncu_csv(read(name))
    return kernel


def stalls(**values):
    return {f"smsp__average_warps_issue_stalled_{k}_per_issue_active.ratio": v
            for k, v in values.items()}


# --- ptxas ---------------------------------------------------------------

def test_cuda12_multiple_kernels_and_device_function_ignored():
    axpy, tiled = ptxas("ptxas_cuda12.log")
    assert (axpy.name, axpy.arch, axpy.registers) == ("_Z4axpyfPKfPfi", "sm_80", 12)
    assert axpy.cmem_bytes == 388
    assert axpy.smem_bytes == 0
    assert not axpy.has_register_spills and axpy.stack_frame_bytes == 0
    assert (tiled.arch, tiled.registers, tiled.smem_bytes) == ("sm_86", 40, 4096)


def test_cuda13_without_smem_spilling():
    (k,) = ptxas("ptxas_cuda13_no_smem_spilling.log")
    assert (k.registers, k.stack_frame_bytes, k.spill_stores_bytes,
            k.spill_loads_bytes, k.cumulative_stack_bytes) == (255, 176, 176, 176, 176)
    assert classify_local_memory(k) is LocalMemoryKind.REGISTER_SPILL


def test_cuda13_with_smem_spilling():
    (k,) = ptxas("ptxas_cuda13_smem_spilling.log")
    assert (k.registers, k.smem_bytes, k.stack_frame_bytes) == (255, 46080, 0)
    assert classify_local_memory(k) is LocalMemoryKind.NONE


def test_stack_frame_only_is_not_a_spill():
    (k,) = ptxas("ptxas_stack_frame_only.log")
    scan = scan_ptx(read("stack_array.ptx"))["_Z4histPi"]
    assert k.stack_frame_bytes == 256 and not k.has_register_spills
    assert classify_local_memory(k) is LocalMemoryKind.STACK_ONLY
    assert classify_local_memory(k, scan) is LocalMemoryKind.STACK_ONLY


def test_ptx_scan():
    scans = scan_ptx(read("stack_array.ptx"))
    hist = scans["_Z4histPi"]
    assert (hist.ld_local, hist.st_local, hist.local_depot_bytes) == (2, 1, 256)
    assert not scans["helper"].uses_local_memory
    spilled = KernelStats("x", "sm_80", spill_loads_bytes=8)
    assert classify_local_memory(spilled, hist) is LocalMemoryKind.SPILL_AND_STACK


def test_ptxas_empty_and_unrelated_text():
    assert parse_ptxas_log("") == []
    assert parse_ptxas_log("warning: unused variable\n") == []


def test_ptxas_crlf_and_same_kernel_two_archs():
    text = read("ptxas_cuda13_smem_spilling.log")
    both = (text + text.replace("sm_90", "sm_80")).replace("\n", "\r\n")
    assert [k.arch for k in parse_ptxas_log(both)] == ["sm_90", "sm_80"]


# --- ncu -----------------------------------------------------------------

def test_ncu_long_format_with_preamble():
    k = ncu("ncu_l2_dram_thrash.csv")
    assert (k.kernel_name, k.threads_per_block, k.grid_blocks) == ("foo", 256, 4096)
    assert k.stalls()["long_scoreboard"] == 18.2
    assert sum(k.stall_shares().values()) == pytest.approx(1.0)


def test_ncu_wide_legacy_pct():
    k = ncu("ncu_lsu_throttle.csv")
    assert k.stalls()["lg_throttle"] == 34.5
    assert "selected" not in k.stalls()
    assert k.units["lts__t_sector_hit_rate.pct"] == "%"


def test_ncu_thousands_separators_and_na():
    k = ncu("ncu_smem_bound.csv")
    assert k.metrics["l1tex__data_bank_accesses_pipe_lsu_mem_shared.sum"] == 1e7
    assert "unavailable__metric" not in k.metrics


def test_ncu_per_issue_pct_and_ratio_preferred_over_pct():
    pct = "smsp__average_warps_issue_stalled_wait_per_issue_active.pct"
    assert NcuKernel("k", metrics={pct: 5.0}).stalls() == {"wait": 5.0}
    mixed = NcuKernel("k", metrics={pct: 5.0, **stalls(wait=2.0)})
    assert mixed.stalls() == {"wait": 2.0}


def test_ncu_missing_optional_columns():
    (k,) = parse_ncu_csv('"Kernel Name","Metric Name","Metric Value"\n"k","m","1"\n')
    assert k.metrics == {"m": 1.0}
    assert k.threads_per_block is None and k.grid_blocks is None
    assert k.stall_shares() == {}


def test_ncu_multiple_launches():
    text = ('"ID","Kernel Name","Metric Name","Metric Value"\n'
            '"0","k","m","1"\n"1","k","m","2"\n')
    assert [k.metrics["m"] for k in parse_ncu_csv(text)] == [1.0, 2.0]
    wide = '"Kernel Name","m"\n"k","1"\n"k","2"\n'
    assert [k.metrics["m"] for k in parse_ncu_csv(wide)] == [1.0, 2.0]


def test_ncu_rejects_non_ncu_text():
    with pytest.raises(ValueError):
        parse_ncu_csv("==ERROR== nothing was profiled\n")


# --- triage --------------------------------------------------------------

SPILLING = "ptxas_cuda13_no_smem_spilling.log"


def test_regime_l2_dram_spill():
    d = diagnose(ptxas(SPILLING)[0], ncu("ncu_l2_dram_thrash.csv"))
    assert d.regime is Regime.L2_DRAM_SPILL_THRASHING and not d.abstain
    assert [a.rank for a in d.actions] == [1, 2, 3]


def test_regime_lsu_throttle():
    d = diagnose(ptxas(SPILLING)[0], ncu("ncu_lsu_throttle.csv"))
    assert d.regime is Regime.LSU_THROTTLED_L1_SPILL and not d.abstain
    assert "enable_smem_spilling" in d.actions[0].description


def test_regime_wave_cliff_register_snap():
    stats = KernelStats("stencil", "sm_90", registers=136)
    d = diagnose(stats, ncu("ncu_wave_cliff.csv"), num_sms=132)
    assert d.regime is Regime.WAVE_OCCUPANCY_CLIFF and not d.abstain
    assert "__launch_bounds__(64, 8)" in d.actions[0].description
    assert d.occupancy.b_res == 6 and d.waves is not None


def test_regime_wave_cliff_poor_tail():
    stats = KernelStats("k", "sm_80", registers=128)
    d = diagnose(stats, None, threads_per_block=256, grid_blocks=1024 - 160 + 4)
    assert d.regime is Regime.WAVE_OCCUPANCY_CLIFF
    assert d.waves.tail_utilization < 0.5


def test_regime_smem_bank_conflicts():
    stats = KernelStats("transpose", "sm_80", registers=32, smem_bytes=4096)
    d = diagnose(stats, ncu("ncu_smem_bound.csv"))
    assert d.regime is Regime.SMEM_BANK_OR_CARVEOUT_BOUND and not d.abstain
    assert "bank conflicts" in d.confidence_reasons[0]


def test_regime_smem_carveout_from_spill_space():
    d = diagnose(ptxas("ptxas_cuda13_smem_spilling.log")[0], None,
                 threads_per_block=64, dynamic_smem_bytes=60 * 1024)
    assert d.regime is Regime.SMEM_BANK_OR_CARVEOUT_BOUND
    assert d.occupancy.b_smem == 2


def test_md_abstains_even_with_a_register_cliff():
    stats = KernelStats("md", "sm_90", registers=136)
    d = diagnose(stats, ncu("ncu_md_saturated.csv"), threads_per_block=64)
    assert d.regime is Regime.COMPUTE_OR_BW_SATURATED and d.abstain
    assert "SM throughput" in d.confidence_reasons[0]


def test_spills_without_stall_evidence_do_not_force_spill_regime():
    d = diagnose(ptxas(SPILLING)[0], ncu("ncu_md_saturated.csv"))
    assert d.regime is Regime.COMPUTE_OR_BW_SATURATED and d.abstain


def test_stack_frame_only_never_a_spill_regime():
    d = diagnose(ptxas("ptxas_stack_frame_only.log")[0],
                 ncu("ncu_l2_dram_thrash.csv"))
    assert d.regime not in (Regime.L2_DRAM_SPILL_THRASHING,
                            Regime.LSU_THROTTLED_L1_SPILL)
    assert any("zero register spills" in r for r in d.confidence_reasons)


def test_too_few_stall_reasons_disables_stall_rules():
    k = NcuKernel("foo", metrics=stalls(lg_throttle=9.0))
    d = diagnose(ptxas(SPILLING)[0], k)
    assert d.regime is not Regime.LSU_THROTTLED_L1_SPILL
    assert any("stall rules disabled" in r for r in d.confidence_reasons)


def test_no_data_abstains_without_claiming_saturation():
    d = diagnose(None, None)
    assert d.regime is Regime.UNCLASSIFIED and d.abstain
    assert "no rule matched" in d.confidence_reasons[0]


def test_unremarkable_counters_are_unclassified_not_saturated():
    stats = KernelStats("k", "sm_80", registers=32)
    k = NcuKernel("k", metrics={**stalls(wait=1.0, not_selected=1.0, long_scoreboard=1.0),
                                "sm__throughput.avg.pct_of_peak_sustained_elapsed": 40.0})
    d = diagnose(stats, k, threads_per_block=256, grid_blocks=100000)
    assert d.regime is Regime.UNCLASSIFIED and d.abstain


def test_local_load_hit_rate():
    p = "l1tex__t_sectors_pipe_lsu_mem_local_op_ld"
    full = NcuKernel("k", metrics={f"{p}.sum": 200, f"{p}_lookup_hit.sum": 50,
                                   f"{p}_lookup_miss.sum": 150})
    assert full.local_load_l1_hit_rate() == 25.0
    assert NcuKernel("k", metrics={f"{p}.sum": 200, f"{p}_lookup_miss.sum": 150}
                     ).local_load_l1_hit_rate() == 25.0
    assert NcuKernel("k", metrics={f"{p}.sum": 0}).local_load_l1_hit_rate() is None
    assert NcuKernel("k").local_load_l1_hit_rate() is None
    d = diagnose(None, full)
    assert "local-load L1 hit rate 25.0%" in d.confidence_reasons
