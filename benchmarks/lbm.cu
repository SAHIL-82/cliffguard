// D3Q19 lattice Boltzmann BGK step (pull, periodic).
#include "cg_common.cuh"

__device__ __forceinline__ int at(int x, int y, int z, int n) {
  return ((z + n) % n * n + (y + n) % n) * n + (x + n) % n;
}

__global__ void lbm(const float* __restrict__ in, float* __restrict__ out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int cells = n * n * n;
  if (idx >= cells) return;
  int x = idx % n, y = idx / n % n, z = idx / (n * n);
  const float omega = 1.2f;
  float f0 = (1.0f / 3.0f) * in[0 * cells + at(x - (0), y - (0), z - (0), n)];
  float f1 = (1.0f / 36.0f) * in[1 * cells + at(x - (0), y - (-1), z - (-1), n)];
  float f2 = (1.0f / 36.0f) * in[2 * cells + at(x - (-1), y - (0), z - (-1), n)];
  float f3 = (1.0f / 18.0f) * in[3 * cells + at(x - (0), y - (0), z - (-1), n)];
  float f4 = (1.0f / 36.0f) * in[4 * cells + at(x - (1), y - (0), z - (-1), n)];
  float f5 = (1.0f / 36.0f) * in[5 * cells + at(x - (0), y - (1), z - (-1), n)];
  float f6 = (1.0f / 36.0f) * in[6 * cells + at(x - (-1), y - (-1), z - (0), n)];
  float f7 = (1.0f / 18.0f) * in[7 * cells + at(x - (0), y - (-1), z - (0), n)];
  float f8 = (1.0f / 36.0f) * in[8 * cells + at(x - (1), y - (-1), z - (0), n)];
  float f9 = (1.0f / 18.0f) * in[9 * cells + at(x - (-1), y - (0), z - (0), n)];
  float f10 = (1.0f / 18.0f) * in[10 * cells + at(x - (1), y - (0), z - (0), n)];
  float f11 = (1.0f / 36.0f) * in[11 * cells + at(x - (-1), y - (1), z - (0), n)];
  float f12 = (1.0f / 18.0f) * in[12 * cells + at(x - (0), y - (1), z - (0), n)];
  float f13 = (1.0f / 36.0f) * in[13 * cells + at(x - (1), y - (1), z - (0), n)];
  float f14 = (1.0f / 36.0f) * in[14 * cells + at(x - (0), y - (-1), z - (1), n)];
  float f15 = (1.0f / 36.0f) * in[15 * cells + at(x - (-1), y - (0), z - (1), n)];
  float f16 = (1.0f / 18.0f) * in[16 * cells + at(x - (0), y - (0), z - (1), n)];
  float f17 = (1.0f / 36.0f) * in[17 * cells + at(x - (1), y - (0), z - (1), n)];
  float f18 = (1.0f / 36.0f) * in[18 * cells + at(x - (0), y - (1), z - (1), n)];
  float rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8 + f9 + f10 + f11 + f12 + f13 + f14 + f15 + f16 + f17 + f18;
  float inv = 1.0f / rho;
  float ux = inv * (- f2 + f4 - f6 + f8 - f9 + f10 - f11 + f13 - f15 + f17);
  float uy = inv * (- f1 + f5 - f6 - f7 - f8 + f11 + f12 + f13 - f14 + f18);
  float uz = inv * (- f1 - f2 - f3 - f4 - f5 + f14 + f15 + f16 + f17 + f18);
  float usq = 1.5f * (ux * ux + uy * uy + uz * uz);
  float cu0 = 0.0f;
  out[0 * cells + idx] = f0 - omega * (f0 - (1.0f / 3.0f) * rho * (1.0f + 3.0f * cu0 + 4.5f * cu0 * cu0 - usq));
  float cu1 = - uy - uz;
  out[1 * cells + idx] = f1 - omega * (f1 - (1.0f / 36.0f) * rho * (1.0f + 3.0f * cu1 + 4.5f * cu1 * cu1 - usq));
  float cu2 = - ux - uz;
  out[2 * cells + idx] = f2 - omega * (f2 - (1.0f / 36.0f) * rho * (1.0f + 3.0f * cu2 + 4.5f * cu2 * cu2 - usq));
  float cu3 = - uz;
  out[3 * cells + idx] = f3 - omega * (f3 - (1.0f / 18.0f) * rho * (1.0f + 3.0f * cu3 + 4.5f * cu3 * cu3 - usq));
  float cu4 = + ux - uz;
  out[4 * cells + idx] = f4 - omega * (f4 - (1.0f / 36.0f) * rho * (1.0f + 3.0f * cu4 + 4.5f * cu4 * cu4 - usq));
  float cu5 = + uy - uz;
  out[5 * cells + idx] = f5 - omega * (f5 - (1.0f / 36.0f) * rho * (1.0f + 3.0f * cu5 + 4.5f * cu5 * cu5 - usq));
  float cu6 = - ux - uy;
  out[6 * cells + idx] = f6 - omega * (f6 - (1.0f / 36.0f) * rho * (1.0f + 3.0f * cu6 + 4.5f * cu6 * cu6 - usq));
  float cu7 = - uy;
  out[7 * cells + idx] = f7 - omega * (f7 - (1.0f / 18.0f) * rho * (1.0f + 3.0f * cu7 + 4.5f * cu7 * cu7 - usq));
  float cu8 = + ux - uy;
  out[8 * cells + idx] = f8 - omega * (f8 - (1.0f / 36.0f) * rho * (1.0f + 3.0f * cu8 + 4.5f * cu8 * cu8 - usq));
  float cu9 = - ux;
  out[9 * cells + idx] = f9 - omega * (f9 - (1.0f / 18.0f) * rho * (1.0f + 3.0f * cu9 + 4.5f * cu9 * cu9 - usq));
  float cu10 = + ux;
  out[10 * cells + idx] = f10 - omega * (f10 - (1.0f / 18.0f) * rho * (1.0f + 3.0f * cu10 + 4.5f * cu10 * cu10 - usq));
  float cu11 = - ux + uy;
  out[11 * cells + idx] = f11 - omega * (f11 - (1.0f / 36.0f) * rho * (1.0f + 3.0f * cu11 + 4.5f * cu11 * cu11 - usq));
  float cu12 = + uy;
  out[12 * cells + idx] = f12 - omega * (f12 - (1.0f / 18.0f) * rho * (1.0f + 3.0f * cu12 + 4.5f * cu12 * cu12 - usq));
  float cu13 = + ux + uy;
  out[13 * cells + idx] = f13 - omega * (f13 - (1.0f / 36.0f) * rho * (1.0f + 3.0f * cu13 + 4.5f * cu13 * cu13 - usq));
  float cu14 = - uy + uz;
  out[14 * cells + idx] = f14 - omega * (f14 - (1.0f / 36.0f) * rho * (1.0f + 3.0f * cu14 + 4.5f * cu14 * cu14 - usq));
  float cu15 = - ux + uz;
  out[15 * cells + idx] = f15 - omega * (f15 - (1.0f / 36.0f) * rho * (1.0f + 3.0f * cu15 + 4.5f * cu15 * cu15 - usq));
  float cu16 = + uz;
  out[16 * cells + idx] = f16 - omega * (f16 - (1.0f / 18.0f) * rho * (1.0f + 3.0f * cu16 + 4.5f * cu16 * cu16 - usq));
  float cu17 = + ux + uz;
  out[17 * cells + idx] = f17 - omega * (f17 - (1.0f / 36.0f) * rho * (1.0f + 3.0f * cu17 + 4.5f * cu17 * cu17 - usq));
  float cu18 = + uy + uz;
  out[18 * cells + idx] = f18 - omega * (f18 - (1.0f / 36.0f) * rho * (1.0f + 3.0f * cu18 + 4.5f * cu18 * cu18 - usq));
}

int main(int argc, char** argv) {
  const int n = 96;
  return cg_main(argc, argv, lbm, n, n * n * n, 19, 19);
}
