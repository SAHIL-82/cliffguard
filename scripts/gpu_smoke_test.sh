#!/usr/bin/env bash
# First-contact check on a Linux NVIDIA GPU. Raw logs go to artifacts/smoke/
# for calibrating ncu_parser.py and triage.py. Needs only bash and the CUDA
# toolkit; Python >= 3.10 and ncu add the optional steps.
set -u -o pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/artifacts/smoke"
mkdir -p "$OUT" || exit 1
rm -f "${OUT:?}"/*
SUMMARY="$OUT/summary.txt"
say() { echo "$*" | tee -a "$SUMMARY"; }

command -v nvidia-smi >/dev/null || { say "FAIL nvidia-smi not found"; exit 1; }
nvidia-smi >"$OUT/nvidia_smi.txt" 2>&1 || { say "FAIL nvidia-smi errored (see nvidia_smi.txt)"; exit 1; }
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv >"$OUT/gpu.csv" 2>&1
CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '. ')"
[[ "$CC" =~ ^[0-9]+$ ]] || { say "FAIL could not read the compute capability"; exit 1; }
ARCH="sm_$CC"
say "OK   GPU arch $ARCH"

command -v nvcc >/dev/null || { say "FAIL nvcc not found"; exit 1; }
nvcc --version >"$OUT/nvcc_version.txt" 2>&1
say "OK   nvcc $(grep -o 'release [0-9.]*' "$OUT/nvcc_version.txt")"

HAVE_NCU=0
if command -v ncu >/dev/null && ncu --version >"$OUT/ncu_version.txt" 2>&1; then
  HAVE_NCU=1; say "OK   ncu available"
else
  say "SKIP ncu not available"
fi

PY=""
if command -v python3 >/dev/null &&
   python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
  PY=python3
  [[ -x "$ROOT/.venv/bin/python" ]] && PY="$ROOT/.venv/bin/python"
  say "OK   python: $($PY --version 2>&1)"
  for module in torch triton; do
    if $PY -c "import $module; print($module.__version__)" >"$OUT/py_$module.txt" 2>&1; then
      say "OK   $module $(tail -n1 "$OUT/py_$module.txt")"
    else
      say "SKIP $module not importable"
    fi
  done
else
  say "SKIP python >= 3.10 not found"
fi

FAILED=0
build() {  # name, extra nvcc flags...
  local name="$1"; shift
  nvcc -O3 -arch="$ARCH" -Xptxas=-v "$@" \
    -I "$ROOT/cliffguard/native" -I "$ROOT/benchmarks/common" \
    "$ROOT/benchmarks/smoke_reg_spill.cu" -o "$OUT/$name" >"$OUT/ptxas_$name.log" 2>&1
}
for variant in "baseline" "smem_spill -DCG_SMEM_SPILL"; do
  read -r name flag <<<"$variant"
  if build "$name" ${flag:+"$flag"}; then
    say "OK   built $name: $(grep -h 'spill stores\|Used .* registers' "$OUT/ptxas_$name.log" | sed 's/^ptxas info *: *//' | tr -s ' ' | paste -sd ';' -)"
    if "$OUT/$name" --dump "$OUT/$name.out" >"$OUT/run_$name.txt" 2>&1; then
      say "OK   ran $name"
    else
      say "FAIL $name did not run (see run_$name.txt)"; FAILED=1
    fi
  else
    say "FAIL build $name (see ptxas_$name.log)"; FAILED=1
  fi
done
if [[ -f "$OUT/baseline.out" && -f "$OUT/smem_spill.out" && -n "$PY" ]]; then
  if PYTHONPATH="$ROOT" $PY - "$OUT" >"$OUT/parity.txt" 2>&1 <<'PY'
import sys
from cliffguard.bench_harness import check_parity, load_array
a, b = (load_array(f"{sys.argv[1]}/{n}.out", "fp32") for n in ("baseline", "smem_spill"))
p = check_parity(a, b, "fp32")
print(p)
sys.exit(not p.passed)
PY
  then say "OK   parity baseline vs smem_spill"; else say "FAIL parity (see parity.txt)"; FAILED=1; fi
fi

# Metric names used by cliffguard/parsers/ncu_parser.py and triage.py.
METRICS="sm__throughput.avg.pct_of_peak_sustained_elapsed
gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed
l1tex__t_sector_hit_rate.pct
lts__t_sector_hit_rate.pct
l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum
l1tex__t_sectors_pipe_lsu_mem_local_op_ld_lookup_hit.sum
l1tex__t_sectors_pipe_lsu_mem_local_op_ld_lookup_miss.sum
l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum
l1tex__data_bank_accesses_pipe_lsu_mem_shared.sum"
for reason in long_scoreboard short_scoreboard lg_throttle mio_throttle math_pipe_throttle wait not_selected; do
  METRICS="$METRICS
smsp__average_warps_issue_stalled_${reason}_per_issue_active.ratio"
done

if [[ $HAVE_NCU == 1 && -x "$OUT/baseline" ]]; then
  ncu --query-metrics >"$OUT/query_metrics.txt" 2>&1 || say "WARN ncu --query-metrics failed"
  while read -r metric; do
    if grep -qw -- "${metric%%.*}" "$OUT/query_metrics.txt"; then
      echo "listed     $metric"
    else
      echo "NOT LISTED $metric"
    fi
  done <<<"$METRICS" >"$OUT/metric_check.txt"
  say "INFO $(grep -c '^NOT LISTED' "$OUT/metric_check.txt") metric base names not listed (see metric_check.txt)"

  LIST="$(paste -sd, - <<<"$METRICS")"
  if ncu --csv --metrics "$LIST" "$OUT/baseline" --warmup 0 --runs 1 >"$OUT/ncu_long.csv" 2>&1; then
    say "OK   ncu --csv"
    ncu --metrics "$LIST" -f -o "$OUT/report" "$OUT/baseline" --warmup 0 --runs 1 >"$OUT/ncu_export.log" 2>&1 &&
      ncu -i "$OUT/report.ncu-rep" --csv --page raw >"$OUT/ncu_raw.csv" 2>&1
    if [[ -n "$PY" ]]; then
      if PYTHONPATH="$ROOT" $PY -m cliffguard.cli triage \
          --ptxas "$OUT/ptxas_baseline.log" --ncu "$OUT/ncu_long.csv" \
          --kernel smoke_reg_spill --json >"$OUT/triage.json" 2>"$OUT/triage.err"; then
        say "OK   triage written to triage.json"
      else
        say "FAIL triage could not read the real logs (see triage.err)"; FAILED=1
      fi
    fi
  else
    say "SKIP ncu profiling failed; often ERR_NVGPUCTRPERM (needs root or counter access). See ncu_long.csv"
  fi
fi

rm -f "$OUT/baseline.out" "$OUT/smem_spill.out"
say "Logs saved in $OUT (they include host and device details; review before sharing)"
exit $FAILED
