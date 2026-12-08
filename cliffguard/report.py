"""Static, self-contained HTML report from the benchmark suite's results.json."""

from __future__ import annotations

import json
import math
from html import escape
from pathlib import Path

from .arch_specs import ARCHS
from .bench_harness import geometric_mean
from .occupancy_wave import find_register_cliffs

SCHEMA_VERSION = 1
VARIANTS = ("baseline", "naive_cap_32", "smem_spill", "cliffguard")
VARIANT_LABELS = {"baseline": "Baseline", "naive_cap_32": "Naive cap 32",
                  "smem_spill": "SMEM spill (always)", "cliffguard": "CliffGuard"}


def validate_results(data: dict) -> None:
    """Raise ValueError describing the first schema violation."""
    def need(obj, keys, where):
        if not isinstance(obj, dict):
            raise ValueError(f"{where}: expected an object")
        missing = [k for k in keys if k not in obj]
        if missing:
            raise ValueError(f"{where}: missing {', '.join(missing)}")

    need(data, ("schema_version", "mode", "synthetic", "environment", "benchmarks"),
         "results")
    if data["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version {data['schema_version']}")
    if data["mode"] not in ("gpu", "dry-run"):
        raise ValueError(f"unknown mode {data['mode']!r}")
    if data["synthetic"] != (data["mode"] == "dry-run"):
        raise ValueError("'synthetic' must be true exactly for dry-run data")
    need(data["environment"], ("arch",), "environment")
    for b in data["benchmarks"]:
        need(b, ("name", "kind", "negative_control", "status"), "benchmark")
        where = b["name"]
        if b["status"] != "ok":
            continue
        need(b, ("threads_per_block", "grid_blocks", "triage", "variants",
                 "tuning", "selection_regret"), where)
        need(b["triage"], ("regime", "abstain", "counters_available"), where)
        need(b["tuning"], ("cliffguard_s", "exhaustive_s"), where)
        need(b["variants"], VARIANTS, where)
        for key, v in b["variants"].items():
            at = f"{where}.{key}"
            need(v, ("available",), at)
            if not v["available"]:
                need(v, ("reason",), at)
                continue
            need(v, ("config", "time_ms", "ptxas", "occupancy", "parity"), at)
            need(v["time_ms"], ("median", "p20", "p80"), at)
            need(v["ptxas"], ("registers", "spill_bytes", "smem_bytes"), at)
            need(v["occupancy"], ("blocks_per_sm", "wave_efficiency"), at)
            need(v["parity"], ("max_abs_diff", "passed"), at)
        for key in ("baseline", "cliffguard"):
            if not b["variants"][key]["available"]:
                raise ValueError(f"{where}: {key} must be available when status is ok")


def summarize_results(data: dict) -> dict:
    """Headline numbers; None where the data cannot support one."""
    ok = [b for b in data["benchmarks"] if b["status"] == "ok"]
    speedups = [b["variants"]["baseline"]["time_ms"]["median"]
                / b["variants"]["cliffguard"]["time_ms"]["median"]
                for b in ok if not b["negative_control"]]
    timed = [b["tuning"] for b in ok if b["tuning"]["exhaustive_s"]]
    regrets = [b["selection_regret"] for b in ok if b["selection_regret"] is not None]
    controls = [b for b in ok
                if b["negative_control"] and b["triage"]["counters_available"]]
    return {
        "geomean_speedup": geometric_mean(speedups) if speedups else None,
        "speedup_n": len(speedups),
        "tuning_reduction": (1 - sum(t["cliffguard_s"] for t in timed)
                             / sum(t["exhaustive_s"] for t in timed)) if timed else None,
        "tuning_n": len(timed),
        "mean_regret": sum(regrets) / len(regrets) if regrets else None,
        "regret_n": len(regrets),
        "abstain_accuracy": (sum(b["triage"]["abstain"] for b in controls)
                             / len(controls)) if controls else None,
        "abstain_n": len(controls),
    }


def chart_data(data: dict) -> list[dict]:
    arch = data["environment"]["arch"]
    if arch not in ARCHS:
        return []
    charts = []
    for b in data["benchmarks"]:
        if b["status"] != "ok":
            continue
        curves, points = [], []
        for key in ("baseline", "cliffguard"):
            v = b["variants"][key]
            regs, smem = v["ptxas"]["registers"], v["ptxas"]["smem_bytes"]
            # Each variant has its own block size and SMEM, hence its own curve.
            tpb = v.get("threads_per_block", b["threads_per_block"])
            steps = [[c.max_regs, c.b_res]
                     for c in find_register_cliffs(arch, tpb, smem).cliffs]
            curves.append({"key": key, "steps": steps})
            points.append({"key": key, "regs": regs,
                           "blocks": v["occupancy"]["blocks_per_sm"],
                           "median": v["time_ms"]["median"], "smem": smem,
                           "tpb": tpb})
        charts.append({"name": b["name"], "curves": curves, "points": points})
    return charts


def _fmt(value, pattern: str) -> str:
    return "n/a" if value is None else pattern.format(value)


def _tile(label: str, value: str, note: str) -> str:
    return (f'<div class="tile"><div class="label">{escape(label)}</div>'
            f'<div class="value">{escape(value)}</div>'
            f'<div class="note">{escape(note)}</div></div>')


def _row(bench: dict, key: str, first: bool) -> str:
    cells = []
    if first:
        triage = bench["triage"]
        badge = "abstain" if triage["abstain"] else "act"
        control = ('<span class="muted">negative control</span>'
                   if bench["negative_control"] else "")
        note = ("" if triage["counters_available"]
                else '<span class="muted">no counters</span>')
        cells.append(
            f'<th rowspan="{len(VARIANTS)}" scope="rowgroup">{escape(bench["name"])}'
            f'<span class="badge {badge}">{escape(triage["regime"])}'
            f'{" · abstain" if triage["abstain"] else ""}</span>{control}{note}</th>')
    v = bench["variants"][key]
    cells.append(f"<td>{VARIANT_LABELS[key]}</td>")
    if not v["available"]:
        cells.append(f'<td colspan="8" class="muted">{escape(v["reason"][:300])}</td>')
    else:
        t, p, o, par = v["time_ms"], v["ptxas"], v["occupancy"], v["parity"]
        base = bench["variants"]["baseline"]["time_ms"]["median"]
        diff = par["max_abs_diff"]
        finite = isinstance(diff, (int, float)) and math.isfinite(diff)
        diff_text = f"{diff:.2g}" if finite else "inf"
        status = ('<span class="pass">✓ pass</span>' if par["passed"]
                  else '<span class="fail">✗ FAIL</span>')
        cells += [
            f'<td class="num" title="{escape(v["config"])}">{t["median"]:.3f}'
            f'<span class="muted"> {t["p20"]:.3f}–{t["p80"]:.3f}</span></td>',
            f'<td class="num">{base / t["median"]:.2f}×</td>',
            f'<td class="num">{p["registers"]}</td>',
            f'<td class="num">{p["spill_bytes"]}</td>',
            f'<td class="num">{p["smem_bytes"]}</td>',
            f'<td class="num">{o["blocks_per_sm"]}</td>',
            f'<td class="num">{_fmt(o["wave_efficiency"], "{:.1%}")}</td>',
            f"<td>{status} <span class='muted'>{diff_text}</span></td>",
        ]
    return f'<tr class="{key}">{"".join(cells)}</tr>'


_CSS = """
:root{--bg:#111111;--panel:#191919;--line:#2c2c2a;--ink:#f2f2ef;--muted:#9a998f;
--base:#3987e5;--cg:#d95926}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif}
main{max-width:1180px;margin:0 auto;padding:32px 24px 64px}
h1{font-size:22px;margin:0}h2{font-size:15px;margin:32px 0 12px}
.muted{color:var(--muted);font-weight:400}
.banner{border:1px solid #d9a400;background:#2a2305;color:#ffd75e;padding:12px 16px;
margin:16px 0;border-radius:6px;font-weight:600}
.strip{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}
.tile,.panel{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:16px}
.tile .value{font-size:28px;font-weight:600}
.tile .label,.tile .note{color:var(--muted);font-size:12px}
button{background:none;color:var(--muted);border:1px solid var(--line);border-radius:6px;
padding:4px 12px;margin:0 6px 8px 0;font:inherit;cursor:pointer}
button[aria-pressed=true]{color:var(--ink);border-color:var(--muted)}
.legend span{margin-right:20px}.legend i{display:inline-block;width:10px;height:10px;
margin-right:6px;border-radius:2px}
svg{width:100%;height:auto;display:block}svg text{fill:var(--muted);font-size:11px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{border-bottom:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top}
thead th{color:var(--muted);font-weight:500}
.num{font-variant-numeric:tabular-nums;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
tr.cliffguard td{background:#211a17}
.badge{display:block;width:max-content;margin:4px 0;padding:1px 8px;border-radius:4px;
font:11px ui-monospace,Menlo,monospace;border:1px solid var(--line)}
.badge.abstain{color:var(--muted)}.badge.act{border-color:#8a8a80}
th .muted{display:block;font-size:11px}
.pass{color:#3fbf5f}.fail{color:#ff6b6b;font-weight:600}
#tip{position:fixed;display:none;pointer-events:none;background:#000;border:1px solid var(--line);
border-radius:6px;padding:6px 10px;font-size:12px;white-space:pre}
"""

_JS = """
const charts = JSON.parse(document.getElementById("chart-data").textContent);
const svg = document.getElementById("chart"), tip = document.getElementById("tip");
const NS = "http://www.w3.org/2000/svg", W = 1100, H = 360, L = 48, R = 16, T = 12, B = 36;
const color = {baseline: "var(--base)", cliffguard: "var(--cg)"};
const label = {baseline: "Baseline", cliffguard: "CliffGuard"};
function el(tag, attrs, text) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  svg.appendChild(e);
  return e;
}
function blocksAt(steps, regs) {
  const s = steps.find(s => regs <= s[0]);
  return s ? s[1] : 0;
}
function draw(chart) {
  svg.replaceChildren();
  const top = Math.max(1, ...chart.curves.flatMap(c => c.steps.map(s => s[1])),
                       ...chart.points.map(p => p.blocks));
  const x = r => L + (W - L - R) * r / 256, y = b => H - B - (H - T - B) * b / top;
  for (let r = 0; r <= 256; r += 8) {
    el("line", {x1: x(r), x2: x(r), y1: T, y2: H - B, stroke: "var(--line)",
                "stroke-width": r % 32 ? 0.5 : 1});
    if (r % 32 === 0) el("text", {x: x(r), y: H - B + 16, "text-anchor": "middle"}, r);
  }
  for (let b = 0; b <= top; b += Math.max(1, Math.ceil(top / 8))) {
    el("line", {x1: L, x2: W - R, y1: y(b), y2: y(b), stroke: "var(--line)"});
    el("text", {x: L - 8, y: y(b) + 4, "text-anchor": "end"}, b);
  }
  el("text", {x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle"}, "registers / thread");
  el("text", {x: 12, y: H / 2, transform: `rotate(-90 12 ${H / 2})`,
              "text-anchor": "middle"}, "resident blocks / SM");
  chart.curves.forEach(c => {
    let prev = 0, d = "";
    c.steps.forEach(([regs, blocks], i) => {
      d += (i ? "V" : `M${x(prev)},`) + y(blocks) + "H" + x(regs);
      prev = regs;
    });
    el("path", {d, fill: "none", stroke: color[c.key], "stroke-width": 2,
                "stroke-dasharray": c.key === "cliffguard" ? "6 4" : "none"});
  });
  chart.points.forEach(p => {
    const base = p.key === "baseline";
    el("circle", {cx: x(p.regs), cy: y(p.blocks), r: base ? 8 : 5, fill: color[p.key],
                  stroke: "var(--panel)", "stroke-width": 2});
    el("text", {x: x(p.regs) + 10, y: y(p.blocks) + (base ? -8 : 16)},
       `${label[p.key]} ${p.regs} → ${p.blocks}`);
  });
  const cross = el("line", {y1: T, y2: H - B, stroke: "var(--muted)", visibility: "hidden"});
  const hit = el("rect", {x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent"});
  hit.addEventListener("mousemove", ev => {
    const box = svg.getBoundingClientRect();
    const px = (ev.clientX - box.left) * W / box.width;
    const regs = Math.min(255, Math.max(1, Math.round((px - L) * 256 / (W - L - R))));
    cross.setAttribute("x1", x(regs));
    cross.setAttribute("x2", x(regs));
    cross.setAttribute("visibility", "visible");
    let text = `${regs} registers`;
    chart.curves.forEach(c => {
      text += `\\n${label[c.key]} curve: ${blocksAt(c.steps, regs)} blocks/SM`;
    });
    chart.points.filter(p => Math.abs(p.regs - regs) <= 3).forEach(p => {
      text += `\\n● ${label[p.key]}: ${p.median.toFixed(3)} ms, ${p.tpb} threads, ${p.smem} B SMEM`;
    });
    tip.textContent = text;
    tip.style.display = "block";
    tip.style.left = Math.min(ev.clientX + 14, window.innerWidth - 300) + "px";
    tip.style.top = ev.clientY + 14 + "px";
  });
  hit.addEventListener("mouseleave", () => {
    tip.style.display = "none";
    cross.setAttribute("visibility", "hidden");
  });
  document.getElementById("cliffs").textContent = chart.curves.map(c =>
    `${label[c.key]} cliffs (max regs → blocks): ` +
    c.steps.map(s => `${s[0]}→${s[1]}`).join(", ")).join("\\n");
}
const picker = document.getElementById("picker");
charts.forEach((chart, i) => {
  const b = document.createElement("button");
  b.textContent = chart.name;
  b.setAttribute("aria-pressed", i === 0);
  b.onclick = () => {
    picker.querySelectorAll("button").forEach(o => o.setAttribute("aria-pressed", o === b));
    draw(chart);
  };
  picker.appendChild(b);
});
if (charts.length) draw(charts[0]);
"""


def render_report(data: dict) -> str:
    validate_results(data)
    s = summarize_results(data)
    env = data["environment"]
    banner = ""
    if data["synthetic"]:
        banner = ('<div class="banner" role="alert">SYNTHETIC DRY-RUN DATA — every '
                  "number on this page is invented to test the report. Not GPU "
                  "measurements.</div>")
    tiles = "".join((
        _tile("Geometric mean speedup", _fmt(s["geomean_speedup"], "{:.2f}×"),
              f"baseline / CliffGuard median, {s['speedup_n']} benchmarks, controls excluded"),
        _tile("Tuning-time reduction", _fmt(s["tuning_reduction"], "{:.0%}"),
              f"vs. exhaustive sweep, {s['tuning_n']} benchmarks"),
        _tile("Mean selection regret", _fmt(s["mean_regret"], "{:.1%}"),
              f"1 − oracle / selected, {s['regret_n']} benchmarks"),
        _tile("Abstain accuracy", _fmt(s["abstain_accuracy"], "{:.0%}"),
              f"negative controls with counters: {s['abstain_n']}"),
    ))
    rows, problems = [], []
    for b in data["benchmarks"]:
        if b["status"] == "ok":
            rows.append("<tbody>" + "".join(
                _row(b, key, i == 0) for i, key in enumerate(VARIANTS)) + "</tbody>")
        else:
            error = escape(str(b.get("error", ""))[:600])
            problems.append(f"<li><b>{escape(b['name'])}</b> {escape(b['status'])}: "
                            f"<span class='muted'>{error}</span></li>")
    skipped = (f'<h2 id="not-run">Not run</h2><ul>{"".join(problems)}</ul>'
               if problems else "")
    # "<" is escaped so data can never close the script element.
    payload = json.dumps(chart_data(data)).replace("<", "\\u003c")
    title = "CliffGuard report" + (" (synthetic)" if data["synthetic"] else "")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>{_CSS}</style>
</head>
<body>
<main>
<h1>CliffGuard report</h1>
<div class="muted">arch {escape(str(env['arch']))} · mode {escape(data['mode'])} · {escape(str(data.get('generated_at', '')))}</div>
{banner}
<h2 id="summary">Executive summary</h2>
<div class="strip">{tiles}</div>
<h2 id="cliff-chart">Occupancy-cliff step chart</h2>
<div class="panel">
<div id="picker"></div>
<div class="legend"><span><i style="background:var(--base)"></i>Baseline (solid)</span><span><i style="background:var(--cg)"></i>CliffGuard (dashed)</span></div>
<svg id="chart" viewBox="0 0 1100 360" role="img" aria-label="Resident blocks per SM against registers per thread"></svg>
<div id="cliffs" class="muted num" style="white-space:pre-wrap;font-size:11px"></div>
</div>
<h2 id="comparison">Before / after spill and latency</h2>
<div class="panel scroll">
<table>
<thead><tr><th>Benchmark</th><th>Variant</th><th>Median ms (P20–P80)</th><th>Speedup</th><th>Regs</th><th>Spill B</th><th>SMEM B</th><th>Blocks/SM</th><th>Wave eff.</th><th>Parity (max abs diff)</th></tr></thead>
{"".join(rows)}
</table>
</div>
{skipped}
</main>
<div id="tip"></div>
<script type="application/json" id="chart-data">{payload}</script>
<script>{_JS}</script>
</body>
</html>
"""


def write_report(results: str | Path, output: str | Path) -> None:
    data = json.loads(Path(results).read_text())
    Path(output).write_text(render_report(data), encoding="utf-8")
