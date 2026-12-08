"""Deterministic 5-regime bottleneck classifier.

Thresholds are initial heuristics that have not been calibrated on hardware.

Rules are evaluated in this order and the first match wins:
  1. L2_DRAM_SPILL_THRASHING     spills + long_scoreboard + L2 miss / DRAM load
  2. LSU_THROTTLED_L1_SPILL      spills + lg_throttle
  3. COMPUTE_OR_BW_SATURATED     SM or DRAM throughput near peak -> abstain
  4. SMEM_BANK_OR_CARVEOUT_BOUND bank conflicts, or SMEM caps residency
  5. WAVE_OCCUPANCY_CLIFF        reachable register cliff, or poor tail wave
If nothing matches, the result is COMPUTE_OR_BW_SATURATED with abstain=True and
a reason saying that saturation was not observed.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .arch_specs import get_arch
from .occupancy_wave import (
    CliffReport, Occupancy, Waves, compute_occupancy, compute_waves,
    find_register_cliffs,
)
from .parsers.ncu_parser import NcuKernel
from .parsers.ptxas_parser import (
    KernelStats, LocalMemoryKind, PtxLocalScan, classify_local_memory,
)

L2_HIT = ("lts__t_sector_hit_rate.pct", "lts__average_t_sector_hit_rate.pct")
DRAM_THROUGHPUT = (
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
)
SM_THROUGHPUT = (
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__compute_throughput.avg.pct_of_peak_sustained_elapsed",
)
SMEM_CONFLICTS = ("l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",)
SMEM_ACCESSES = ("l1tex__data_bank_accesses_pipe_lsu_mem_shared.sum",)


class Regime(str, Enum):
    L2_DRAM_SPILL_THRASHING = "L2_DRAM_SPILL_THRASHING"
    LSU_THROTTLED_L1_SPILL = "LSU_THROTTLED_L1_SPILL"
    WAVE_OCCUPANCY_CLIFF = "WAVE_OCCUPANCY_CLIFF"
    SMEM_BANK_OR_CARVEOUT_BOUND = "SMEM_BANK_OR_CARVEOUT_BOUND"
    COMPUTE_OR_BW_SATURATED = "COMPUTE_OR_BW_SATURATED"


@dataclass(frozen=True)
class Thresholds:
    long_scoreboard_share: float = 0.30
    lg_throttle_share: float = 0.20
    l2_hit_low_pct: float = 70.0
    dram_busy_pct: float = 60.0
    sm_saturated_pct: float = 75.0
    dram_saturated_pct: float = 75.0
    smem_conflict_ratio: float = 0.10
    max_reg_reduction: float = 0.25  # largest cliff snap worth recommending
    poor_tail_utilization: float = 0.50
    max_waves_for_tail: int = 8  # beyond this the tail is amortized
    min_stall_reasons: int = 3  # fewer makes stall shares meaningless


@dataclass(frozen=True)
class Action:
    rank: int
    description: str


@dataclass(frozen=True)
class Diagnosis:
    regime: Regime
    abstain: bool
    confidence_reasons: tuple[str, ...]
    actions: tuple[Action, ...]
    occupancy: Occupancy | None = None
    waves: Waves | None = None


def diagnose(
    stats: KernelStats | None,
    ncu: NcuKernel | None,
    *,
    arch: str | None = None,
    num_sms: int | None = None,
    threads_per_block: int | None = None,
    grid_blocks: int | None = None,
    dynamic_smem_bytes: int = 0,
    ptx_scan: PtxLocalScan | None = None,
    thresholds: Thresholds = Thresholds(),
) -> Diagnosis:
    """Classify one kernel. The caller pairs the ptxas and ncu records.

    Explicit keyword values override what the records provide. Missing inputs
    disable the rules that need them; they are never guessed.
    """
    t = thresholds
    reasons: list[str] = []
    ncu = ncu or NcuKernel(kernel_name=stats.name if stats else "")
    arch = arch or (stats.arch if stats else None)
    tpb = threads_per_block or ncu.threads_per_block
    grid = grid_blocks or ncu.grid_blocks

    occ: Occupancy | None = None
    waves: Waves | None = None
    cliffs: CliffReport | None = None
    if stats and stats.registers and arch and tpb:
        spec = get_arch(arch)
        smem = stats.smem_bytes + dynamic_smem_bytes
        occ = compute_occupancy(spec, tpb, stats.registers, smem)
        cliffs = find_register_cliffs(spec, tpb, smem, stats.registers)
        sms = num_sms or spec.num_sms
        if sms and grid and occ.b_res:
            waves = compute_waves(grid, occ.b_res, sms)
        else:
            reasons.append("wave analysis skipped: SM count or grid size unknown")
    else:
        reasons.append("occupancy analysis skipped: registers, arch or block size unknown")

    shares = ncu.stall_shares()
    if len(shares) < t.min_stall_reasons:
        reasons.append(
            f"stall rules disabled: {len(shares)} stall reasons collected, "
            f"need {t.min_stall_reasons}")
        shares = {}

    spills = bool(stats and stats.has_register_spills)
    if stats is None:
        reasons.append("no ptxas record: register spills cannot be established")
    elif classify_local_memory(stats, ptx_scan) is LocalMemoryKind.STACK_ONLY:
        reasons.append("local memory is stack/array use with zero register spills")

    def done(regime: Regime, why: list[str], actions: list[str],
             abstain: bool = False) -> Diagnosis:
        return Diagnosis(
            regime, abstain, tuple(why + reasons),
            tuple(Action(i, a) for i, a in enumerate(actions, 1)), occ, waves)

    l2_hit = ncu.get(*L2_HIT)
    dram = ncu.get(*DRAM_THROUGHPUT)
    sm = ncu.get(*SM_THROUGHPUT)

    if spills:
        spill_text = (f"ptxas spills: {stats.spill_stores_bytes} B stores, "
                      f"{stats.spill_loads_bytes} B loads")
        scoreboard = shares.get("long_scoreboard", 0.0)
        l2_miss = l2_hit is not None and l2_hit < t.l2_hit_low_pct
        dram_busy = dram is not None and dram >= t.dram_busy_pct
        if scoreboard >= t.long_scoreboard_share and (l2_miss or dram_busy):
            why = [spill_text, f"long_scoreboard is {scoreboard:.0%} of stalls"]
            if l2_miss:
                why.append(f"L2 hit rate {l2_hit:.1f}%")
            if dram_busy:
                why.append(f"DRAM throughput {dram:.1f}% of peak")
            return done(Regime.L2_DRAM_SPILL_THRASHING, why, [
                "Reduce live values (shorter live ranges, rematerialize, split the kernel)",
                "Lower resident blocks with __launch_bounds__ to raise the register "
                "cap and shrink the spill working set",
                "Evaluate CUDA 13.0 enable_smem_spilling (eligibility must be checked first)",
            ])
        throttle = shares.get("lg_throttle", 0.0)
        if throttle >= t.lg_throttle_share:
            return done(Regime.LSU_THROTTLED_L1_SPILL, [
                spill_text, f"lg_throttle is {throttle:.0%} of stalls",
            ], [
                "Evaluate CUDA 13.0 enable_smem_spilling with explicit "
                "__launch_bounds__ (eligibility must be checked first)",
                "Raise the register cap with a lower min-blocks __launch_bounds__ value",
                "Reduce live values or vectorize accesses to cut LSU traffic",
            ])
        reasons.append(f"{spill_text}, but stall counters do not show them as the bottleneck")

    saturated = []
    if sm is not None and sm >= t.sm_saturated_pct:
        saturated.append(f"SM throughput {sm:.1f}% of peak")
    if dram is not None and dram >= t.dram_saturated_pct:
        saturated.append(f"DRAM throughput {dram:.1f}% of peak")
    if saturated:
        return done(Regime.COMPUTE_OR_BW_SATURATED, saturated, [
            "Do not tune occupancy or registers; only algorithmic changes "
            "(less arithmetic or data movement) are likely to help",
        ], abstain=True)

    conflicts, accesses = ncu.get(*SMEM_CONFLICTS), ncu.get(*SMEM_ACCESSES)
    if conflicts is not None and accesses:
        if conflicts / accesses >= t.smem_conflict_ratio:
            return done(Regime.SMEM_BANK_OR_CARVEOUT_BOUND, [
                f"shared-memory bank conflicts per access: {conflicts / accesses:.2f}",
            ], ["Pad or re-stride shared-memory arrays to remove bank conflicts"])

    if occ and occ.b_res:
        spec = get_arch(arch)
        other_limit = min(occ.b_regs, spec.max_warps // occ.w_b, spec.max_blocks)
        if occ.b_smem < other_limit:
            return done(Regime.SMEM_BANK_OR_CARVEOUT_BOUND, [
                f"shared memory caps residency at {occ.b_smem} blocks/SM; "
                f"other limits allow {other_limit}",
            ], [
                "Reduce shared memory per block (smaller tiles or narrower types)",
                "Re-tune block size so more blocks fit in the carveout",
            ])

        target = cliffs.snap_down
        if target and (stats.registers - target.max_regs
                       <= t.max_reg_reduction * stats.registers):
            return done(Regime.WAVE_OCCUPANCY_CLIFF, [
                f"{stats.registers} registers give {occ.b_res} blocks/SM; "
                f"{target.max_regs} would give {target.b_res}",
            ], [
                f"Cap registers with __launch_bounds__({tpb}, {target.b_res}) "
                f"(at most {target.max_regs} regs/thread); do not also use "
                "__maxnreg__, and note --maxrregcount is then ignored",
                "Recompile with -Xptxas=-v and benchmark: new spills can erase the gain",
            ])

        if (waves and waves.waves <= t.max_waves_for_tail
                and waves.tail_utilization < t.poor_tail_utilization):
            return done(Regime.WAVE_OCCUPANCY_CLIFF, [
                f"last of {waves.waves} waves is only "
                f"{waves.tail_utilization:.0%} full",
            ], [
                f"Resize the grid or blocks toward a multiple of "
                f"{waves.blocks_per_wave} blocks per wave",
            ])

    return done(Regime.COMPUTE_OR_BW_SATURATED, [
        "no rule matched: abstaining; saturation was NOT observed in the counters",
    ], ["Collect more counters (all stall reasons, throughput, L2 hit rate)"],
        abstain=True)
