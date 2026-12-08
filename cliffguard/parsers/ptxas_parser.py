"""Parser for `nvcc -Xptxas=-v` logs, plus a lightweight PTX local-memory scanner."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

_PREFIX = re.compile(r"^\s*ptxas info\s*:\s?")
_ENTRY = re.compile(r"Compiling entry function '([^']+)' for '(sm_\w+)'")
_PROPS = re.compile(r"Function properties for '?([^'\s]+)'?")
_FRAME = re.compile(
    r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads"
)
_USED = re.compile(r"Used (\d+) registers")
_SMEM = re.compile(r"(\d+) bytes smem")
_CMEM = re.compile(r"(\d+) bytes cmem\[(\d+)\]")
_CUMULATIVE = re.compile(r"(\d+) bytes cumulative stack size")


@dataclass
class KernelStats:
    name: str
    arch: str
    registers: int | None = None
    smem_bytes: int = 0  # static; includes ptxas smem spill space if enabled
    cmem_bytes: int = 0  # sum over all constant banks
    stack_frame_bytes: int = 0
    spill_stores_bytes: int = 0
    spill_loads_bytes: int = 0
    cumulative_stack_bytes: int | None = None

    @property
    def has_register_spills(self) -> bool:
        return self.spill_stores_bytes > 0 or self.spill_loads_bytes > 0


def parse_ptxas_log(text: str) -> list[KernelStats]:
    """Return one record per compiled entry function, in log order.

    The same kernel built for several archs yields several records. Non-entry
    device functions are ignored.
    """
    kernels: list[KernelStats] = []
    current: KernelStats | None = None
    for raw in text.splitlines():
        line = _PREFIX.sub("", raw).strip()
        if m := _ENTRY.search(line):
            current = KernelStats(name=m[1], arch=m[2])
            kernels.append(current)
        elif m := _PROPS.search(line):
            # Attach following lines to the matching entry only.
            current = next(
                (k for k in reversed(kernels) if k.name == m[1]), None
            )
        elif current is None:
            continue
        elif m := _FRAME.search(line):
            current.stack_frame_bytes = int(m[1])
            current.spill_stores_bytes = int(m[2])
            current.spill_loads_bytes = int(m[3])
        elif m := _USED.search(line):
            current.registers = int(m[1])
            if s := _SMEM.search(line):
                current.smem_bytes = int(s[1])
            current.cmem_bytes = sum(int(size) for size, _ in _CMEM.findall(line))
            if c := _CUMULATIVE.search(line):
                current.cumulative_stack_bytes = int(c[1])
    return kernels


@dataclass(frozen=True)
class PtxLocalScan:
    function: str
    ld_local: int = 0
    st_local: int = 0
    local_depot_bytes: int = 0

    @property
    def uses_local_memory(self) -> bool:
        return bool(self.ld_local or self.st_local or self.local_depot_bytes)


_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_FUNC = re.compile(r"\.(?:entry|func)\s+(?:\([^)]*\)\s*)?([\w$]+)")
_LD_LOCAL = re.compile(r"\bld(?:\.volatile)?\.local\b")
_ST_LOCAL = re.compile(r"\bst(?:\.volatile)?\.local\b")
_DEPOT = re.compile(r"\.local\s+(?:\.align\s+\d+\s+)?\.b8\s+[\w$]+\[(\d+)\]")


def scan_ptx(text: str) -> dict[str, PtxLocalScan]:
    """Static count of local-memory accesses per function body.

    PTX uses virtual registers, so ptxas register spills never show up here:
    these accesses come from the program itself (e.g. dynamically indexed
    thread-local arrays).
    """
    text = _COMMENT.sub("", text)
    headers = list(_FUNC.finditer(text))
    result: dict[str, PtxLocalScan] = {}
    for i, header in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        chunk = text[header.end():end]
        brace, semi = chunk.find("{"), chunk.find(";")
        if brace < 0 or 0 <= semi < brace:
            continue  # forward declaration
        result[header[1]] = PtxLocalScan(
            function=header[1],
            ld_local=len(_LD_LOCAL.findall(chunk)),
            st_local=len(_ST_LOCAL.findall(chunk)),
            local_depot_bytes=sum(map(int, _DEPOT.findall(chunk))),
        )
    return result


class LocalMemoryKind(str, Enum):
    NONE = "none"
    STACK_ONLY = "stack_only"  # stack frame / local arrays, no register spills
    REGISTER_SPILL = "register_spill"
    SPILL_AND_STACK = "spill_and_stack"


def classify_local_memory(
    stats: KernelStats, scan: PtxLocalScan | None = None
) -> LocalMemoryKind:
    uses_ptx_local = scan is not None and scan.uses_local_memory
    if stats.has_register_spills:
        return (LocalMemoryKind.SPILL_AND_STACK if uses_ptx_local
                else LocalMemoryKind.REGISTER_SPILL)
    if stats.stack_frame_bytes or uses_ptx_local:
        return LocalMemoryKind.STACK_ONLY
    return LocalMemoryKind.NONE
