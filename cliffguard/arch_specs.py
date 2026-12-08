"""NVIDIA per-architecture hardware limits. Values mirror CLAUDE.md section 2."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ArchSpec:
    name: str
    max_warps: int
    max_blocks: int
    smem_max_kb: int
    smem_block_max_kb: int
    u_smem: int
    carveouts_kb: tuple[int, ...] | None = None
    num_sms: int | None = None  # None: varies by SKU, caller must supply it
    regs_per_sm: int = 65536
    max_regs_per_block: int = 65536
    max_regs_per_thread: int = 255
    u_reg: int = 256  # registers per warp allocation unit (8 per thread)
    g_warp: int = 4  # SMSPs per SM


ARCHS: dict[str, ArchSpec] = {
    spec.name: spec
    for spec in (
        ArchSpec("sm_75", 32, 16, 64, 64, 256, num_sms=40),
        ArchSpec("sm_80", 64, 32, 164, 163, 128,
                 (0, 8, 16, 32, 64, 100, 132, 164), num_sms=108),
        ArchSpec("sm_86", 48, 16, 100, 99, 128, (0, 8, 16, 32, 64, 100)),
        ArchSpec("sm_89", 48, 24, 100, 99, 128, (0, 8, 16, 32, 64, 100)),
        ArchSpec("sm_90", 64, 32, 228, 227, 128,
                 (0, 8, 16, 32, 64, 100, 132, 164, 196, 228)),
    )
}


def get_arch(arch: str | ArchSpec) -> ArchSpec:
    if isinstance(arch, ArchSpec):
        return arch
    try:
        return ARCHS[arch]
    except KeyError:
        raise ValueError(
            f"unknown arch {arch!r}; supported: {', '.join(ARCHS)}"
        ) from None
