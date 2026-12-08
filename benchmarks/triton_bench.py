"""Triton matmul and fused attention benchmarks. Needs torch, triton and a GPU."""

from __future__ import annotations

import math
import time

import torch
import triton
import triton.language as tl

from cliffguard import bench_harness as bh
from cliffguard.triton_plugin import TritonCliffPruner, TritonJit, flushed_bench


@triton.jit
def matmul_kernel(a, b, c, M, N, K,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(a + offs_m[:, None] * K + offs_k[None, :],
                    mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)
        y = tl.load(b + offs_k[:, None] * N + offs_n[None, :],
                    mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(x, y, acc)
    tl.store(c + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@triton.jit
def attention_kernel(q, k, v, o, H, S, D,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    """Softmax attention with an online (streaming) softmax over key blocks."""
    head = tl.program_id(1)
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    base = head * S * D
    qt = tl.load(q + base + offs_m[:, None] * D + offs_d[None, :],
                 mask=offs_m[:, None] < S, other=0.0)
    peak = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    total = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    for start in range(0, S, BLOCK_N):
        n = start + offs_n
        kt = tl.load(k + base + offs_d[:, None] + n[None, :] * D,
                     mask=n[None, :] < S, other=0.0)
        s = tl.dot(qt, kt) * (1.0 / D ** 0.5)
        s = tl.where(n[None, :] < S, s, -float("inf"))
        new_peak = tl.maximum(peak, tl.max(s, 1))
        scale = tl.exp(peak - new_peak)
        p = tl.exp(s - new_peak[:, None])
        total = total * scale + tl.sum(p, 1)
        vt = tl.load(v + base + n[:, None] * D + offs_d[None, :],
                     mask=n[:, None] < S, other=0.0)
        acc = tl.dot(p.to(tl.float32), vt, acc * scale[:, None])
        peak = new_peak
    tl.store(o + base + offs_m[:, None] * D + offs_d[None, :],
             acc / total[:, None], mask=offs_m[:, None] < S)


def _matmul():
    M = N = K = 2048
    # Scaled so that outputs are O(1) and the absolute fp32 tolerance applies.
    a = torch.rand((M, K), device="cuda", dtype=torch.float32) / K
    b = torch.rand((K, N), device="cuda", dtype=torch.float32)
    c = torch.empty((M, N), device="cuda", dtype=torch.float32)
    configs = [
        triton.Config({"BLOCK_M": m, "BLOCK_N": n, "BLOCK_K": k}, num_warps=w)
        for m, n in ((64, 64), (128, 128), (256, 128))
        for k in (32, 64) for w in (4, 8)]
    default = triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=4)
    args = {"a": a, "b": b, "c": c, "M": M, "N": N, "K": K}

    def grid(p):
        return (math.ceil(M / p["BLOCK_M"]), math.ceil(N / p["BLOCK_N"]))

    return matmul_kernel, args, c, configs, default, grid, {}


def _attention():
    H, S, D = 32, 1024, 64
    shape = (H, S, D)
    q, k, v = (torch.randn(shape, device="cuda", dtype=torch.float32) * 0.5
               for _ in range(3))
    o = torch.empty(shape, device="cuda", dtype=torch.float32)
    configs = [
        triton.Config({"BLOCK_M": m, "BLOCK_N": n, "BLOCK_D": D}, num_warps=w)
        for m in (32, 64, 128) for n in (32, 64) for w in (4, 8)]
    default = triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_D": D}, num_warps=4)
    args = {"q": q, "k": k, "v": v, "o": o, "H": H, "S": S, "D": D}

    def grid(p):
        return (math.ceil(S / p["BLOCK_M"]), H)

    options = {
        "smem_estimator": lambda p, a: p.get("num_stages", 3) * 4 * D
        * (p["BLOCK_M"] + 2 * p["BLOCK_N"]),
        "grid_estimator": lambda p, a: math.ceil(S / p["BLOCK_M"]) * H,
    }
    return attention_kernel, args, o, configs, default, grid, options


def run_triton(name: str, arch: str, *, oracle: bool = True) -> dict:
    # Imported here: run_suite is usually __main__ and imports this module.
    from run_suite import entry, unavailable, variant

    kernel, args, output, configs, default, grid, options = (
        _matmul() if name == "matmul" else _attention())
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    pruner = TritonCliffPruner(arch, num_sms=sms, kernel=lambda: kernel, **options)
    jit = TritonJit(lambda: kernel, pruner)

    def measure(config):
        params = config.all_kwargs()
        launch = lambda: kernel[grid(params)](*args.values(), **params)  # noqa: E731
        result = flushed_bench(launch)
        return result, output.detach().clone()

    base_result, reference = measure(default)

    def parity(out):
        diff = (out - reference).abs().max().item()
        diff = math.inf if math.isnan(diff) else diff
        tolerance = bh.TOLERANCES["fp32"]
        return bh.Parity(diff <= tolerance, diff, tolerance)

    def record(config, result, out):
        stats = jit(config, args, {})
        params = config.all_kwargs()
        g = grid(params)
        return variant(
            str(params), (result.median_ms, result.p20_ms, result.p80_ms),
            stats.registers, stats.spill_bytes, stats.smem_bytes, arch,
            config.num_warps * 32, g[0] * g[1], sms, parity(out))

    variants = {"baseline": record(default, base_result, reference),
                "smem_spill": unavailable("not applicable to Triton")}
    capped = triton.Config(dict(default.kwargs), num_warps=default.num_warps, maxnreg=32)
    try:
        variants["naive_cap_32"] = record(capped, *measure(capped))
    except Exception as exc:
        variants["naive_cap_32"] = unavailable(str(exc))

    def sweep(candidates):
        measured = []
        for config in candidates:
            try:
                measured.append((config, *measure(config)))
            except Exception:  # out of resources or ptxas failure
                continue
        return measured

    started = time.monotonic()
    chosen = sweep(pruner.early_config_prune(configs, args))
    cliffguard_s = time.monotonic() - started
    passing = [t for t in chosen if parity(t[2]).passed]
    best = min([(default, base_result, reference), *passing],
               key=lambda t: t[1].median_ms)
    variants["cliffguard"] = record(*best)

    regret = exhaustive_s = None
    if oracle:
        started = time.monotonic()
        everything = sweep(configs)
        exhaustive_s = time.monotonic() - started
        times = [t[1].median_ms for t in [*everything, *passing] if parity(t[2]).passed]
        times += [base_result.median_ms, best[1].median_ms]
        regret = bh.selection_regret(min(times), best[1].median_ms)

    params = best[0].all_kwargs()
    return entry(
        name, "triton", False, threads_per_block=default.num_warps * 32,
        grid_blocks=grid(params)[0] * grid(params)[1],
        triage={"regime": "UNCLASSIFIED", "abstain": True,
                "counters_available": False,
                "reasons": ["triage is not run for Triton kernels"]},
        variants=variants, selection_regret=regret,
        tuning={"cliffguard_s": cliffguard_s, "exhaustive_s": exhaustive_s})
