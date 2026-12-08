// Negative control: arithmetic-bound Lennard-Jones forces with few loads.
#include "cg_common.cuh"

#define CG_NEIGHBORS 256

__global__ void md(const float* __restrict__ in, float* __restrict__ out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  float xi = in[idx], yi = in[n + idx], zi = in[2 * n + idx];
  float fx = 0.0f, fy = 0.0f, fz = 0.0f;
  for (int k = 1; k <= CG_NEIGHBORS; ++k) {
    float t = 0.01f * k;
    float dx = xi - (t + 0.5f), dy = yi - (1.7f - t), dz = zi - 0.3f * t;
    float r2 = dx * dx + dy * dy + dz * dz + 1.0f;
    float inv2 = 1.0f / r2;
    float inv6 = inv2 * inv2 * inv2;
    float s = inv6 * (inv6 - 0.5f) * inv2;
    fx = fmaf(s, dx, fx);
    fy = fmaf(s, dy, fy);
    fz = fmaf(s, dz, fz);
  }
  out[idx] = fx;
  out[n + idx] = fy;
  out[2 * n + idx] = fz;
}

int main(int argc, char** argv) {
  const int n = 1 << 18;
  return cg_main(argc, argv, md, n, n, 3, 3);
}
