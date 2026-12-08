"""Parser for `ncu --csv` output, both long and wide (`--page raw`) layouts."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field

_STALL_PATTERNS = (
    # (format name, pattern), in order of preference
    ("ratio", re.compile(
        r"^smsp__average_warps_issue_stalled_(\w+?)_per_issue_active\.ratio$")),
    ("pct", re.compile(
        r"^smsp__average_warps_issue_stalled_(\w+?)_per_issue_active\.pct$")),
    ("pct", re.compile(
        r"^smsp__warp_issue_stalled_(\w+?)_per_warp_active\.pct$")),
)
# Standard Nsight Compute metric names. Confirm against `ncu --query-metrics`
# on the target toolkit. Later entries in a tuple are accepted alternates.
SM_THROUGHPUT = (
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__compute_throughput.avg.pct_of_peak_sustained_elapsed",
)
DRAM_THROUGHPUT = (
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
)
L1_HIT = ("l1tex__t_sector_hit_rate.pct",)
L2_HIT = ("lts__t_sector_hit_rate.pct", "lts__average_t_sector_hit_rate.pct")
LOCAL_LD = "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum"
LOCAL_LD_HIT = "l1tex__t_sectors_pipe_lsu_mem_local_op_ld_lookup_hit.sum"
LOCAL_LD_MISS = "l1tex__t_sectors_pipe_lsu_mem_local_op_ld_lookup_miss.sum"
SMEM_CONFLICTS = ("l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",)
SMEM_ACCESSES = ("l1tex__data_bank_accesses_pipe_lsu_mem_shared.sum",)

_META = {"ID", "Process ID", "Process Name", "Host Name", "Kernel Name",
         "Context", "Stream", "Block Size", "Grid Size", "Device", "CC"}


@dataclass
class NcuKernel:
    kernel_name: str
    launch_id: str = ""
    block_size: tuple[int, ...] | None = None
    grid_size: tuple[int, ...] | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)

    @property
    def threads_per_block(self) -> int | None:
        return _product(self.block_size)

    @property
    def grid_blocks(self) -> int | None:
        return _product(self.grid_size)

    def get(self, *names: str) -> float | None:
        """First of the named metrics that is present."""
        return next((self.metrics[n] for n in names if n in self.metrics), None)

    def local_load_l1_hit_rate(self) -> float | None:
        """Percent of local-memory load sectors that hit in L1."""
        hit, miss = self.metrics.get(LOCAL_LD_HIT), self.metrics.get(LOCAL_LD_MISS)
        total = self.metrics.get(LOCAL_LD)
        if total is None and hit is not None and miss is not None:
            total = hit + miss
        if not total:
            return None
        if hit is None:
            if miss is None:
                return None
            hit = total - miss
        return 100.0 * hit / total

    def stalls(self) -> dict[str, float]:
        """Stall reason -> value, all taken from one metric format.

        Formats have different scales and are never mixed. `selected` is not a
        stall and is excluded.
        """
        for _, pattern in _STALL_PATTERNS:
            found = {
                m[1]: value for name, value in self.metrics.items()
                if (m := pattern.match(name)) and m[1] != "selected"
            }
            if found:
                return found
        return {}

    def stall_shares(self) -> dict[str, float]:
        """Each reason as a fraction of all collected stall reasons."""
        stalls = self.stalls()
        total = sum(stalls.values())
        return {k: v / total for k, v in stalls.items()} if total > 0 else {}


def _product(dims: tuple[int, ...] | None) -> int | None:
    if not dims:
        return None
    out = 1
    for d in dims:
        out *= d
    return out


def _dims(text: str | None) -> tuple[int, ...] | None:
    values = tuple(int(v) for v in re.findall(r"\d+", text or ""))
    return values or None


def _number(text: str | None) -> float | None:
    cleaned = (text or "").strip().replace(",", "").rstrip("%")
    try:
        value = float(cleaned)
    except ValueError:
        return None  # empty, "n/a", "(!) ..." and the like
    return value if value == value and abs(value) != float("inf") else None


def parse_ncu_csv(text: str) -> list[NcuKernel]:
    """Parse ncu CSV console output. Program and ==PROF== preamble is skipped."""
    lines = text.lstrip("﻿").splitlines()
    start = next(
        (i for i, line in enumerate(lines)
         if "Kernel Name" in (header := next(csv.reader([line]), []))
         and len(header) > 1),
        None,
    )
    if start is None:
        raise ValueError("no ncu CSV header with a 'Kernel Name' column found")

    reader = csv.DictReader(
        line for line in lines[start:] if line and not line.startswith("==")
    )
    long_format = "Metric Name" in (reader.fieldnames or [])
    kernels: dict[tuple, NcuKernel] = {}
    units: dict[str, str] = {}

    for index, row in enumerate(reader):
        name = (row.get("Kernel Name") or "").strip()
        if not name:
            if not long_format and index == 0:  # wide layout units row
                units = {k: v for k, v in row.items() if k not in _META and v}
            continue

        launch_id = (row.get("ID") or "").strip()
        # Without an ID column, each wide row is its own launch.
        fallback = "" if long_format or launch_id else index
        key = (row.get("Process ID"), row.get("Device"), launch_id, name, fallback)
        kernel = kernels.get(key)
        if kernel is None:
            kernel = kernels[key] = NcuKernel(
                kernel_name=name,
                launch_id=launch_id,
                block_size=_dims(row.get("Block Size")),
                grid_size=_dims(row.get("Grid Size")),
            )

        if long_format:
            metric = (row.get("Metric Name") or "").strip()
            value = _number(row.get("Metric Value"))
            if metric and value is not None:
                kernel.metrics[metric] = value
                kernel.units[metric] = (row.get("Metric Unit") or "").strip()
        else:
            for column, cell in row.items():
                if column is None or column in _META:
                    continue
                value = _number(cell)
                if value is not None:
                    kernel.metrics[column] = value
                    kernel.units[column] = units.get(column, "")
    return list(kernels.values())
