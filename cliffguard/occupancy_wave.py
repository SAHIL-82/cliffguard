"""SMSP-partitioned occupancy, wave quantization and register-cap ladder.

Registers are partitioned across the SMSPs of an SM: a warp's allocation lives
entirely in one SMSP, so warp capacity is floored per SMSP and not per SM.
"""

from __future__ import annotations

from dataclasses import dataclass

from .arch_specs import ArchSpec, get_arch

WARP_SIZE = 32
MAX_THREADS_PER_BLOCK = 1024


class InfeasibleLaunchBounds(ValueError):
    """The requested __launch_bounds__ cannot be satisfied on this arch."""


@dataclass(frozen=True)
class Occupancy:
    w_b: int  # warps per block
    r_warp: int  # registers allocated per warp
    w_reg_sm: int  # register-limited warps per SM (multiple of g_warp)
    b_regs: int  # register-limited blocks per SM
    b_smem: int  # shared-memory-limited blocks per SM
    b_res: int  # resident blocks per SM; 0 means the block cannot launch
    occ_theo: float  # b_res * w_b / max_warps


@dataclass(frozen=True)
class Waves:
    blocks_per_wave: int
    waves: int
    wave_efficiency: float  # grid blocks / slots across all waves
    tail_utilization: float  # fill fraction of the last wave


@dataclass(frozen=True)
class Cliff:
    max_regs: int  # largest regs/thread that still sustains b_res
    b_res: int


@dataclass(frozen=True)
class CliffReport:
    cliffs: tuple[Cliff, ...]  # ascending max_regs, strictly descending b_res
    current: Occupancy | None = None
    snap_down: Cliff | None = None  # nearest lower cap that gains blocks
    headroom: Cliff | None = None  # highest cap that keeps the current b_res


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _warps_per_block(threads_per_block: int) -> int:
    if not 1 <= threads_per_block <= MAX_THREADS_PER_BLOCK:
        raise ValueError(
            f"threads_per_block must be in 1..{MAX_THREADS_PER_BLOCK}, "
            f"got {threads_per_block}"
        )
    return _ceil_div(threads_per_block, WARP_SIZE)


def compute_occupancy(
    arch: str | ArchSpec,
    threads_per_block: int,
    regs_per_thread: int,
    smem_bytes: int = 0,
) -> Occupancy:
    """Theoretical resident blocks per SM.

    SMEM is limited against the arch's largest carveout (smem_max_kb).
    """
    spec = get_arch(arch)
    w_b = _warps_per_block(threads_per_block)
    if not 1 <= regs_per_thread <= spec.max_regs_per_thread:
        raise ValueError(
            f"regs_per_thread must be in 1..{spec.max_regs_per_thread}, "
            f"got {regs_per_thread}"
        )
    if smem_bytes < 0:
        raise ValueError(f"smem_bytes must be >= 0, got {smem_bytes}")

    r_warp = _ceil_div(WARP_SIZE * regs_per_thread, spec.u_reg) * spec.u_reg
    regs_per_smsp = spec.regs_per_sm // spec.g_warp
    w_reg_sm = min(regs_per_smsp // r_warp * spec.g_warp, spec.max_warps)
    b_regs = w_reg_sm // w_b

    if smem_bytes == 0:
        b_smem = spec.max_blocks
    elif smem_bytes > spec.smem_block_max_kb * 1024:
        b_smem = 0
    else:
        alloc = _ceil_div(smem_bytes, spec.u_smem) * spec.u_smem
        b_smem = spec.smem_max_kb * 1024 // alloc

    b_res = min(b_regs, b_smem, spec.max_warps // w_b, spec.max_blocks)
    if w_b * r_warp > spec.max_regs_per_block:
        b_res = 0

    return Occupancy(
        w_b=w_b,
        r_warp=r_warp,
        w_reg_sm=w_reg_sm,
        b_regs=b_regs,
        b_smem=b_smem,
        b_res=b_res,
        occ_theo=b_res * w_b / spec.max_warps,
    )


def compute_waves(
    grid_blocks: int, b_res: int, num_sms: int
) -> Waves:
    if grid_blocks < 1 or num_sms < 1:
        raise ValueError("grid_blocks and num_sms must be >= 1")
    if b_res < 1:
        raise ValueError("b_res must be >= 1: the block cannot launch")
    per_wave = b_res * num_sms
    waves = _ceil_div(grid_blocks, per_wave)
    return Waves(
        blocks_per_wave=per_wave,
        waves=waves,
        wave_efficiency=grid_blocks / (waves * per_wave),
        tail_utilization=(grid_blocks - (waves - 1) * per_wave) / per_wave,
    )


def launch_bounds_reg_cap(
    arch: str | ArchSpec, max_threads_per_block: int, min_blocks_per_sm: int = 1
) -> int:
    """Register cap implied by __launch_bounds__(max_tpb, min_bpm).

    Raises InfeasibleLaunchBounds if the residency target exceeds the arch.
    """
    spec = get_arch(arch)
    w_b = _warps_per_block(max_threads_per_block)
    if min_blocks_per_sm < 1:
        raise ValueError("min_blocks_per_sm must be >= 1")
    if min_blocks_per_sm > spec.max_blocks:
        raise InfeasibleLaunchBounds(
            f"{min_blocks_per_sm} blocks/SM exceeds {spec.name} "
            f"limit of {spec.max_blocks}"
        )
    total_warps = w_b * min_blocks_per_sm
    if total_warps > spec.max_warps:
        raise InfeasibleLaunchBounds(
            f"{total_warps} warps/SM exceeds {spec.name} "
            f"limit of {spec.max_warps}"
        )
    w_smsp = _ceil_div(total_warps, spec.g_warp)
    units_per_smsp = spec.regs_per_sm // spec.g_warp // spec.u_reg  # 64
    regs_per_unit = spec.u_reg // WARP_SIZE  # 8
    return min(
        spec.max_regs_per_thread, units_per_smsp // w_smsp * regs_per_unit
    )


def find_register_cliffs(
    arch: str | ArchSpec,
    threads_per_block: int,
    smem_bytes: int = 0,
    regs_per_thread: int | None = None,
) -> CliffReport:
    """Discrete register boundaries where resident blocks per SM change.

    With regs_per_thread, also report the nearest snap targets around it.
    """
    spec = get_arch(arch)
    cliffs: list[Cliff] = []
    for regs in range(1, spec.max_regs_per_thread + 1):
        b_res = compute_occupancy(spec, threads_per_block, regs, smem_bytes).b_res
        if b_res == 0:
            break  # b_res is non-increasing in regs
        if cliffs and cliffs[-1].b_res == b_res:
            cliffs[-1] = Cliff(regs, b_res)
        else:
            cliffs.append(Cliff(regs, b_res))

    if regs_per_thread is None:
        return CliffReport(tuple(cliffs))

    current = compute_occupancy(spec, threads_per_block, regs_per_thread, smem_bytes)
    snap_down = next(
        (c for c in reversed(cliffs)
         if c.max_regs < regs_per_thread and c.b_res > current.b_res),
        None,
    )
    headroom = next((c for c in cliffs if c.b_res == current.b_res), None)
    return CliffReport(tuple(cliffs), current, snap_down, headroom)
