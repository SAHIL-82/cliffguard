"""`cliffguard` command line: occupancy, triage, gate, report."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from dataclasses import asdict
from pathlib import Path

from . import cuda_gate as cg
from .arch_specs import ARCHS, get_arch
from .occupancy_wave import compute_occupancy, compute_waves, find_register_cliffs
from .parsers.ncu_parser import parse_ncu_csv
from .parsers.ptxas_parser import parse_ptxas_log
from .report import write_report
from .triage import diagnose


def _occupancy(args) -> None:
    spec = get_arch(args.arch)
    occ = compute_occupancy(spec, args.threads, args.regs, args.smem)
    report = find_register_cliffs(spec, args.threads, args.smem, args.regs)
    sms = args.num_sms or spec.num_sms
    waves = None
    if args.grid and sms and occ.b_res:
        waves = compute_waves(args.grid, occ.b_res, sms)
    if args.json:
        print(json.dumps({
            "arch": spec.name, "occupancy": asdict(occ),
            "waves": asdict(waves) if waves else None,
            "cliffs": [asdict(c) for c in report.cliffs],
            "snap_down": asdict(report.snap_down) if report.snap_down else None,
            "headroom": asdict(report.headroom) if report.headroom else None,
        }, indent=2))
        return
    print(f"{spec.name}: {args.threads} threads/block, {args.regs} regs, "
          f"{args.smem} B SMEM")
    print(f"  resident blocks/SM : {occ.b_res} ({occ.occ_theo:.2%} occupancy)")
    print(f"  limits             : registers {occ.b_regs}, SMEM {occ.b_smem}")
    if waves:
        print(f"  waves              : {waves.waves} (efficiency "
              f"{waves.wave_efficiency:.1%}, tail {waves.tail_utilization:.1%})")
    elif args.grid:
        print("  waves              : unavailable (pass --num-sms, or block cannot launch)")
    if report.snap_down:
        print(f"  snap down          : <= {report.snap_down.max_regs} regs gives "
              f"{report.snap_down.b_res} blocks/SM")
    if report.headroom:
        print(f"  headroom           : up to {report.headroom.max_regs} regs keeps "
              f"{report.headroom.b_res} blocks/SM")
    print("  cliffs (max regs -> blocks/SM): "
          + ", ".join(f"{c.max_regs}->{c.b_res}" for c in report.cliffs))


def _one(items: list, what: str, names: list[str]):
    if len(items) == 1:
        return items[0]
    raise ValueError(
        f"{len(items)} {what} match; narrow with --kernel/--arch. "
        f"Available: {', '.join(sorted(set(names))) or 'none'}")


def _triage(args) -> None:
    if not args.ptxas and not args.ncu:
        raise ValueError("pass --ptxas and/or --ncu")
    stats = None
    if args.ptxas:
        records = parse_ptxas_log(Path(args.ptxas).read_text())
        names = [f"{r.name} ({r.arch})" for r in records]
        if args.arch:
            records = [r for r in records if r.arch == args.arch]
        if args.kernel:
            records = [r for r in records
                       if not isinstance(cg.match_kernel([r], args.kernel, r.arch), str)]
        stats = _one(records, "ptxas entries", names)
    launches = [None]
    if args.ncu:
        launches = parse_ncu_csv(Path(args.ncu).read_text())
        names = [k.kernel_name for k in launches]
        if args.kernel:
            pattern = re.compile(rf"(?<!\w){re.escape(args.kernel)}(?!\w)")
            launches = [k for k in launches if pattern.search(k.kernel_name)]
        if not launches or len({k.kernel_name for k in launches}) > 1:
            _one([], "ncu kernels", names)

    results = []
    for launch in launches:
        d = diagnose(stats, launch, arch=args.arch, num_sms=args.num_sms,
                     threads_per_block=args.threads)
        results.append({
            "kernel": launch.kernel_name if launch else stats.name,
            "launch_id": launch.launch_id if launch else None,
            "regime": d.regime.value,
            "abstain": d.abstain,
            "confidence_reasons": list(d.confidence_reasons),
            "actions": [asdict(a) for a in d.actions],
            "occupancy": asdict(d.occupancy) if d.occupancy else None,
            "waves": asdict(d.waves) if d.waves else None,
        })
    if args.json:
        print(json.dumps(results, indent=2))
        return
    for r in results:
        print(f"{r['kernel']} [launch {r['launch_id']}]")
        print(f"  regime : {r['regime']}{' (abstain)' if r['abstain'] else ''}")
        for reason in r["confidence_reasons"]:
            print(f"  because: {reason}")
        for action in r["actions"]:
            print(f"  {action['rank']}. {action['description']}")


def _gate(args) -> None:
    source = Path(args.source).read_text()
    kernels = cg.find_kernels(source)
    name = args.kernel or _one(list(kernels), "kernels", list(kernels))
    if name not in kernels:
        raise ValueError(f"no __global__ definition of {name!r}")
    flags = shlex.split(args.flags)
    tpb = args.threads
    if not tpb:
        bounds = kernels[name].launch_bounds
        if not bounds or not bounds[0].isdigit():
            raise ValueError("pass --threads: no literal __launch_bounds__ to read it from")
        tpb = [int(bounds[0])]

    conflicts = cg.detect_precedence_conflicts(source, name, flags)
    if args.dry_run:
        eligibility = cg.check_eligibility(
            source, name, flags, args.arch, will_add_launch_bounds=True)
        frontier = [] if kernels[name].has_maxnreg else cg.generate_frontier(
            args.arch, tpb, args.smem, allow_smem_spilling=eligibility.eligible)
        evaluations = [{"candidate": asdict(c)} for c in frontier]
    else:
        compiler = cg.NvccCompiler(
            args.arch, include_dir=Path(args.source).resolve().parent)
        report = cg.run_gate(
            source, name, args.arch, compiler, flags=flags, threads_per_block=tpb,
            dynamic_smem_bytes=args.smem,
            min_spill_bytes_for_severe_drop=args.min_spill_bytes_for_severe_drop)
        eligibility = report.eligibility
        evaluations = [{"candidate": asdict(e.candidate), "accepted": e.accepted,
                        "reasons": list(e.reasons)} for e in report.evaluations]

    result = {
        "kernel": name, "arch": args.arch, "dry_run": args.dry_run,
        "smem_spilling_eligible": eligibility.eligible,
        "refusals": [{"code": r.code.name, "detail": r.detail}
                     for r in eligibility.refusals],
        "conflicts": [asdict(c) for c in conflicts],
        "candidates": evaluations,
    }
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print(f"{name} on {args.arch}" + (" (dry run: nothing compiled)" if args.dry_run else ""))
    print(f"  SMEM spilling: {'eligible' if eligibility.eligible else 'REFUSED'}")
    for r in eligibility.refusals:
        print(f"    - {r.code.value}: {r.detail}")
    for c in conflicts:
        print(f"  {'conflict' if c.fatal else 'warning'}: {c.message}")
    print(f"  candidates: {len(evaluations)}")
    for e in evaluations:
        c = e["candidate"]
        status = ""
        if "accepted" in e:
            status = " accepted" if e["accepted"] else f" rejected: {e['reasons'][0]}"
        print(f"    tpb={c['threads_per_block']} min_bpm={c['min_blocks_per_sm']} "
              f"cap={c['reg_cap']} spill={'on' if c['enable_smem_spilling'] else 'off'} "
              f"carveout={c['smem_carveout_kb']}KB{status}")
    if args.dry_run:
        print("  note: preview assumes the SMEM given by --smem; "
              "compile guards have not run")


def _report(args) -> None:
    write_report(args.results, args.output)
    print(args.output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cliffguard", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("occupancy", help="SMSP occupancy, cliffs and waves")
    p.add_argument("--arch", required=True, choices=ARCHS)
    p.add_argument("--threads", type=int, required=True, help="threads per block")
    p.add_argument("--regs", type=int, required=True, help="registers per thread")
    p.add_argument("--smem", type=int, default=0, help="shared memory bytes per block")
    p.add_argument("--grid", type=int, help="total blocks in the grid")
    p.add_argument("--num-sms", type=int)
    p.set_defaults(func=_occupancy)

    p = sub.add_parser("triage", help="diagnose from ptxas and ncu output")
    p.add_argument("--ptxas", help="ptxas -v log")
    p.add_argument("--ncu", help="ncu --csv export")
    p.add_argument("--kernel")
    p.add_argument("--arch", choices=ARCHS)
    p.add_argument("--num-sms", type=int)
    p.add_argument("--threads", type=int, help="override threads per block")
    p.set_defaults(func=_triage)

    p = sub.add_parser("gate", help="SMEM-spilling eligibility and frontier")
    p.add_argument("source", help=".cu file")
    p.add_argument("--arch", required=True, choices=ARCHS)
    p.add_argument("--kernel")
    p.add_argument("--threads", type=int, action="append",
                   help="threads per block (repeatable)")
    p.add_argument("--smem", type=int, default=0,
                   help="dry run: total SMEM bytes; otherwise: dynamic SMEM bytes")
    p.add_argument("--flags", default="", help='nvcc flags, e.g. --flags="-O3 -G"')
    p.add_argument("--dry-run", action="store_true", help="no compiler needed")
    p.add_argument("--min-spill-bytes-for-severe-drop", type=int,
                   default=cg.MIN_SPILL_BYTES_FOR_SEVERE_DROP)
    p.set_defaults(func=_gate)

    for p in sub.choices.values():
        p.add_argument("--json", action="store_true")

    p = sub.add_parser("report", help="static HTML report from results.json")
    p.add_argument("results", help="results.json from benchmarks/run_suite.py")
    p.add_argument("-o", "--output", default="report.html")
    p.set_defaults(func=_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"cliffguard: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
