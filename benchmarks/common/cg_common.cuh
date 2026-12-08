// Shared driver for the CUDA benchmark kernels. Every kernel has the signature
// (const float* in, float* out, int n) and processes `elems` elements.
// Extra flags: --carveout-kb K --smem-max-kb M.
#pragma once

#include "cliffguard_bench.cuh"

#ifndef CG_TPB
#define CG_TPB 256
#endif
#ifndef CG_LAUNCH
#define CG_LAUNCH(fn, grid, block, stream, ...) \
  fn<<<(grid), (block), 0, (stream)>>>(__VA_ARGS__)
#endif

typedef void (*cg_kernel_t)(const float*, float*, int);

inline int cg_main(int argc, char** argv, cg_kernel_t kernel, int n, int elems,
                   int in_fields, int out_fields) {
  int carveout_kb = -1, smem_max_kb = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--carveout-kb")) carveout_kb = std::atoi(argv[i + 1]);
    if (!std::strcmp(argv[i], "--smem-max-kb")) smem_max_kb = std::atoi(argv[i + 1]);
  }
  if (carveout_kb >= 0 && smem_max_kb > 0)
    cliffguard::set_carveout(kernel, carveout_kb, smem_max_kb);

  size_t in_count = static_cast<size_t>(elems) * in_fields;
  size_t out_bytes = static_cast<size_t>(elems) * out_fields * sizeof(float);
  float* host = static_cast<float*>(std::malloc(in_count * sizeof(float)));
  if (!host) return 3;
  unsigned state = 12345u;  // deterministic input in [0.5, 1.5)
  for (size_t i = 0; i < in_count; ++i) {
    state = state * 1664525u + 1013904223u;
    host[i] = 0.5f + (state >> 8) * (1.0f / 16777216.0f);
  }
  float *in = nullptr, *out = nullptr;
  CLIFFGUARD_CHECK(cudaMalloc(&in, in_count * sizeof(float)));
  CLIFFGUARD_CHECK(cudaMalloc(&out, out_bytes));
  CLIFFGUARD_CHECK(cudaMemcpy(in, host, in_count * sizeof(float), cudaMemcpyHostToDevice));
  CLIFFGUARD_CHECK(cudaMemset(out, 0, out_bytes));
  std::free(host);

  int grid = (elems + CG_TPB - 1) / CG_TPB;
  int code = cliffguard::run(
      argc, argv,
      [&](cudaStream_t s) { CG_LAUNCH(kernel, grid, CG_TPB, s, in, out, n); },
      out, out_bytes);
  CLIFFGUARD_CHECK(cudaFree(in));
  CLIFFGUARD_CHECK(cudaFree(out));
  return code;
}
