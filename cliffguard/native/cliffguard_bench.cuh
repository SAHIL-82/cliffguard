// CliffGuard native benchmark driver (header only). Build with nvcc, e.g.
//   nvcc -O3 -arch=sm_90 -I <dir of this header> driver.cu -o driver
//
// int main(int argc, char** argv) {
//   ... allocate and initialize ...
//   return cliffguard::run(argc, argv,
//       [&](cudaStream_t s) { kernel<<<grid, block, 0, s>>>(in, out); },
//       out, n * sizeof(float));
// }
#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CLIFFGUARD_CHECK(call)                                            \
  do {                                                                    \
    cudaError_t cg_err = (call);                                          \
    if (cg_err != cudaSuccess) {                                          \
      std::fprintf(stderr, "cliffguard: %s:%d: %s\n", __FILE__, __LINE__, \
                   cudaGetErrorString(cg_err));                           \
      std::exit(2);                                                       \
    }                                                                     \
  } while (0)

namespace cliffguard {

// Request a shared-memory carveout (a hint to the driver) for a kernel.
template <class Kernel>
void set_carveout(Kernel* kernel, int carveout_kb, int smem_max_kb) {
  int percent = (carveout_kb * 100 + smem_max_kb - 1) / smem_max_kb;
  CLIFFGUARD_CHECK(cudaFuncSetAttribute(
      kernel, cudaFuncAttributePreferredSharedMemoryCarveout, percent));
}

// Flags: --warmup N (default 50), --runs N (default 30), --dump PATH.
// setup(stream) runs untimed before every iteration (reset in-place data).
template <class Launch, class Setup>
int run(int argc, char** argv, Launch launch, const void* output,
        size_t output_bytes, Setup setup) {
  int warmup = 50, runs = 30;
  const char* dump = nullptr;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--warmup")) warmup = std::atoi(argv[i + 1]);
    else if (!std::strcmp(argv[i], "--runs")) runs = std::atoi(argv[i + 1]);
    else if (!std::strcmp(argv[i], "--dump")) dump = argv[i + 1];
  }

  int device = 0;
  cudaDeviceProp prop;
  CLIFFGUARD_CHECK(cudaGetDevice(&device));
  CLIFFGUARD_CHECK(cudaGetDeviceProperties(&prop, device));
  size_t flush_bytes = 2 * static_cast<size_t>(prop.l2CacheSize);
  void* flush = nullptr;
  CLIFFGUARD_CHECK(cudaMalloc(&flush, flush_bytes));
  std::printf("CLIFFGUARD_L2_BYTES %zu\n", static_cast<size_t>(prop.l2CacheSize));
  std::printf("CLIFFGUARD_FLUSH_BYTES %zu\n", flush_bytes);
  std::printf("CLIFFGUARD_SMS %d\n", prop.multiProcessorCount);
  std::printf("CLIFFGUARD_CC sm_%d%d\n", prop.major, prop.minor);

  cudaStream_t stream;
  cudaEvent_t start, stop;
  CLIFFGUARD_CHECK(cudaStreamCreate(&stream));
  CLIFFGUARD_CHECK(cudaEventCreate(&start));
  CLIFFGUARD_CHECK(cudaEventCreate(&stop));

  for (int i = 0; i < warmup; ++i) {
    setup(stream);
    launch(stream);
    CLIFFGUARD_CHECK(cudaGetLastError());
  }
  CLIFFGUARD_CHECK(cudaStreamSynchronize(stream));

  for (int i = 0; i < runs; ++i) {
    setup(stream);
    CLIFFGUARD_CHECK(cudaMemsetAsync(flush, i & 0xff, flush_bytes, stream));
    CLIFFGUARD_CHECK(cudaEventRecord(start, stream));
    launch(stream);
    CLIFFGUARD_CHECK(cudaGetLastError());
    CLIFFGUARD_CHECK(cudaEventRecord(stop, stream));
    CLIFFGUARD_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CLIFFGUARD_CHECK(cudaEventElapsedTime(&ms, start, stop));
    std::printf("CLIFFGUARD_TIME_MS %.9g\n", ms);
  }
  CLIFFGUARD_CHECK(cudaStreamSynchronize(stream));

  if (dump && output) {
    void* host = std::malloc(output_bytes);
    if (!host) return 3;
    CLIFFGUARD_CHECK(cudaMemcpy(host, output, output_bytes, cudaMemcpyDeviceToHost));
    std::FILE* f = std::fopen(dump, "wb");
    if (!f || std::fwrite(host, 1, output_bytes, f) != output_bytes) return 3;
    std::fclose(f);
    std::free(host);
  }

  CLIFFGUARD_CHECK(cudaEventDestroy(start));
  CLIFFGUARD_CHECK(cudaEventDestroy(stop));
  CLIFFGUARD_CHECK(cudaStreamDestroy(stream));
  CLIFFGUARD_CHECK(cudaFree(flush));
  return 0;
}

template <class Launch>
int run(int argc, char** argv, Launch launch, const void* output,
        size_t output_bytes) {
  return run(argc, argv, launch, output, output_bytes, [](cudaStream_t) {});
}

}  // namespace cliffguard
