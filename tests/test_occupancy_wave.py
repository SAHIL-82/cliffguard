import pytest

from cliffguard.arch_specs import ARCHS, get_arch
from cliffguard.occupancy_wave import (
    InfeasibleLaunchBounds,
    compute_occupancy,
    compute_waves,
    find_register_cliffs,
    launch_bounds_reg_cap,
)

MODERN = ["sm_80", "sm_86", "sm_89", "sm_90"]


# name: (max_warps, max_blocks, smem_max_kb, smem_block_max_kb, u_smem, carveouts)
TABLE = {
    "sm_75": (32, 16, 64, 64, 256, None),
    "sm_80": (64, 32, 164, 163, 128, (0, 8, 16, 32, 64, 100, 132, 164)),
    "sm_86": (48, 16, 100, 99, 128, (0, 8, 16, 32, 64, 100)),
    "sm_89": (48, 24, 100, 99, 128, (0, 8, 16, 32, 64, 100)),
    "sm_90": (64, 32, 228, 227, 128, (0, 8, 16, 32, 64, 100, 132, 164, 196, 228)),
}


@pytest.mark.parametrize("name", TABLE)
def test_hardware_table(name):
    s = get_arch(name)
    assert (s.max_warps, s.max_blocks, s.smem_max_kb, s.smem_block_max_kb,
            s.u_smem, s.carveouts_kb) == TABLE[name]
    assert (s.regs_per_sm, s.max_regs_per_block, s.max_regs_per_thread,
            s.u_reg, s.g_warp) == (65536, 65536, 255, 256, 4)


def test_arch_set_and_sm_counts():
    assert set(ARCHS) == set(TABLE)
    assert get_arch("sm_75").num_sms == 40
    assert get_arch("sm_80").num_sms == 108


def test_unknown_arch():
    with pytest.raises(ValueError):
        get_arch("sm_70")


def test_smsp_partitioning_gives_6_blocks_not_7():
    occ = compute_occupancy("sm_90", 64, 136, 0)
    assert (occ.w_b, occ.r_warp, occ.w_reg_sm) == (2, 4352, 12)
    assert occ.b_res == 6
    assert occ.occ_theo == pytest.approx(0.1875)


@pytest.mark.parametrize("arch", ["sm_80", "sm_90"])
def test_per_block_register_limit(arch):
    assert compute_occupancy(arch, 512, 128).b_res == 1
    assert compute_occupancy(arch, 512, 129).b_res == 0


def test_smem_limits():
    assert compute_occupancy("sm_86", 64, 32, 50 * 1024).b_res == 2
    assert compute_occupancy("sm_86", 64, 32, 50 * 1024 + 1).b_res == 1
    assert compute_occupancy("sm_86", 64, 32, 99 * 1024).b_res == 1
    assert compute_occupancy("sm_86", 64, 32, 99 * 1024 + 1).b_res == 0


@pytest.mark.parametrize("b_res,waves,eff,tail", [
    (2, 5, 0.948, 0.741),
    (3, 4, 0.790, 0.160),
])
def test_wave_quantization(b_res, waves, eff, tail):
    w = compute_waves(1024, b_res, get_arch("sm_80").num_sms)
    assert w.waves == waves
    assert w.wave_efficiency == pytest.approx(eff, abs=1e-3)
    assert w.tail_utilization == pytest.approx(tail, abs=1e-3)


def test_exactly_full_last_wave():
    w = compute_waves(432, 2, 108)
    assert (w.waves, w.wave_efficiency, w.tail_utilization) == (2, 1.0, 1.0)


def test_waves_rejects_unlaunchable_block():
    with pytest.raises(ValueError):
        compute_waves(1024, 0, 108)


@pytest.mark.parametrize("arch", MODERN)
@pytest.mark.parametrize("tpb,bpm,cap", [
    (256, 2, 128), (256, 3, 80), (256, 4, 64),
    (512, 2, 64), (256, 6, 40), (512, 3, 40),
])
def test_launch_bounds_ladder(arch, tpb, bpm, cap):
    assert launch_bounds_reg_cap(arch, tpb, bpm) == cap


@pytest.mark.parametrize("arch", ["sm_80", "sm_90"])
def test_256x8_feasible(arch):
    assert launch_bounds_reg_cap(arch, 256, 8) == 32


@pytest.mark.parametrize("arch", ["sm_86", "sm_89"])
def test_256x8_infeasible(arch):
    with pytest.raises(InfeasibleLaunchBounds):
        launch_bounds_reg_cap(arch, 256, 8)


@pytest.mark.parametrize("arch", ARCHS)
def test_ladder_cap_is_tight_against_occupancy(arch):
    """Every feasible cap sustains its residency target; one more reg does not."""
    for tpb in range(32, 1025, 32):
        for bpm in range(1, get_arch(arch).max_blocks + 1):
            try:
                cap = launch_bounds_reg_cap(arch, tpb, bpm)
            except InfeasibleLaunchBounds:
                continue
            at_cap = compute_occupancy(arch, tpb, cap).b_res
            # At 1 block/SM the per-block register limit applies as well.
            assert at_cap >= bpm, (tpb, bpm, cap)
            if cap < 255:
                assert compute_occupancy(arch, tpb, cap + 1).b_res < bpm


def test_register_cliffs():
    report = find_register_cliffs("sm_90", 64, 0, regs_per_thread=136)
    assert report.current.b_res == 6
    assert (report.headroom.max_regs, report.headroom.b_res) == (168, 6)
    assert (report.snap_down.max_regs, report.snap_down.b_res) == (128, 8)
    for cliff in report.cliffs:
        assert compute_occupancy("sm_90", 64, cliff.max_regs).b_res == cliff.b_res
        if cliff.max_regs < 255:
            assert compute_occupancy("sm_90", 64, cliff.max_regs + 1).b_res < cliff.b_res


def test_register_cliffs_stop_at_block_limit():
    report = find_register_cliffs("sm_80", 512)
    assert report.cliffs[-1].max_regs == 128
    assert report.snap_down is None
