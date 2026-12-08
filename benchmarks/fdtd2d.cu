// 2D FDTD (TMz) update of Ez, Hx, Hy from the previous step (periodic).
#include "cg_common.cuh"

__global__ void fdtd2d(const float* __restrict__ in, float* __restrict__ out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int cells = n * n;
  if (idx >= cells) return;
  int x = idx % n, y = idx / n;
  int xp = y * n + (x + 1) % n, xm = y * n + (x + n - 1) % n;
  int yp = (y + 1) % n * n + x, ym = (y + n - 1) % n * n + x;
  const float* ez = in;
  const float* hx = in + cells;
  const float* hy = in + 2 * cells;
  out[idx] = ez[idx] + 0.5f * ((hy[idx] - hy[xm]) - (hx[idx] - hx[ym]));
  out[cells + idx] = hx[idx] - 0.5f * (ez[yp] - ez[idx]);
  out[2 * cells + idx] = hy[idx] + 0.5f * (ez[xp] - ez[idx]);
}

int main(int argc, char** argv) {
  const int n = 2048;
  return cg_main(argc, argv, fdtd2d, n, n * n, 3, 3);
}
