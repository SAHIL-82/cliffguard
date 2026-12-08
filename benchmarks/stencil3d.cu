// 27-point 3D stencil (periodic).
#include "cg_common.cuh"

__device__ __forceinline__ int at(int x, int y, int z, int n) {
  return ((z + n) % n * n + (y + n) % n) * n + (x + n) % n;
}

__global__ void stencil3d(const float* __restrict__ in, float* __restrict__ out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n * n * n) return;
  int x = idx % n, y = idx / n % n, z = idx / (n * n);
  float p0 = in[at(x + (-1), y + (-1), z + (-1), n)];
  float p1 = in[at(x + (0), y + (-1), z + (-1), n)];
  float p2 = in[at(x + (1), y + (-1), z + (-1), n)];
  float p3 = in[at(x + (-1), y + (0), z + (-1), n)];
  float p4 = in[at(x + (0), y + (0), z + (-1), n)];
  float p5 = in[at(x + (1), y + (0), z + (-1), n)];
  float p6 = in[at(x + (-1), y + (1), z + (-1), n)];
  float p7 = in[at(x + (0), y + (1), z + (-1), n)];
  float p8 = in[at(x + (1), y + (1), z + (-1), n)];
  float p9 = in[at(x + (-1), y + (-1), z + (0), n)];
  float p10 = in[at(x + (0), y + (-1), z + (0), n)];
  float p11 = in[at(x + (1), y + (-1), z + (0), n)];
  float p12 = in[at(x + (-1), y + (0), z + (0), n)];
  float p13 = in[at(x + (0), y + (0), z + (0), n)];
  float p14 = in[at(x + (1), y + (0), z + (0), n)];
  float p15 = in[at(x + (-1), y + (1), z + (0), n)];
  float p16 = in[at(x + (0), y + (1), z + (0), n)];
  float p17 = in[at(x + (1), y + (1), z + (0), n)];
  float p18 = in[at(x + (-1), y + (-1), z + (1), n)];
  float p19 = in[at(x + (0), y + (-1), z + (1), n)];
  float p20 = in[at(x + (1), y + (-1), z + (1), n)];
  float p21 = in[at(x + (-1), y + (0), z + (1), n)];
  float p22 = in[at(x + (0), y + (0), z + (1), n)];
  float p23 = in[at(x + (1), y + (0), z + (1), n)];
  float p24 = in[at(x + (-1), y + (1), z + (1), n)];
  float p25 = in[at(x + (0), y + (1), z + (1), n)];
  float p26 = in[at(x + (1), y + (1), z + (1), n)];
  out[idx] = 0.4f * p13 + 0.05f * (p4 + p10 + p12 + p14 + p16 + p22) +
             0.02f * (p1 + p3 + p5 + p7 + p9 + p11 + p15 + p17 + p19 + p21 + p23 + p25) + 0.0075f * (p0 + p2 + p6 + p8 + p18 + p20 + p24 + p26);
}

int main(int argc, char** argv) {
  const int n = 128;
  return cg_main(argc, argv, stencil3d, n, n * n * n, 1, 1);
}
