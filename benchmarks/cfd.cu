// Compressible Euler: Rusanov flux over the six faces of a structured grid.
#include "cg_common.cuh"

struct State { float r, mx, my, mz, e; };

__device__ __forceinline__ State load(const float* in, int c, int cells) {
  State s;
  s.r = in[c] + 1.0f;
  s.mx = 0.1f * in[cells + c];
  s.my = 0.1f * in[2 * cells + c];
  s.mz = 0.1f * in[3 * cells + c];
  s.e = in[4 * cells + c] + 2.0f;
  return s;
}

__device__ __forceinline__ void face(const State& a, const State& b, int axis,
                                     float sign, State& acc) {
  float ia = 1.0f / a.r, ib = 1.0f / b.r;
  float va = (axis == 0 ? a.mx : axis == 1 ? a.my : a.mz) * ia;
  float vb = (axis == 0 ? b.mx : axis == 1 ? b.my : b.mz) * ib;
  float pa = 0.4f * (a.e - 0.5f * ia * (a.mx * a.mx + a.my * a.my + a.mz * a.mz));
  float pb = 0.4f * (b.e - 0.5f * ib * (b.mx * b.mx + b.my * b.my + b.mz * b.mz));
  float ca = fabsf(va) + sqrtf(fabsf(1.4f * pa * ia));
  float cb = fabsf(vb) + sqrtf(fabsf(1.4f * pb * ib));
  float s = fmaxf(ca, cb);
  float k = 0.5f * sign;
  acc.r += k * (a.r * va + b.r * vb - s * (b.r - a.r));
  acc.mx += k * (a.mx * va + b.mx * vb + (axis == 0 ? pa + pb : 0.0f) - s * (b.mx - a.mx));
  acc.my += k * (a.my * va + b.my * vb + (axis == 1 ? pa + pb : 0.0f) - s * (b.my - a.my));
  acc.mz += k * (a.mz * va + b.mz * vb + (axis == 2 ? pa + pb : 0.0f) - s * (b.mz - a.mz));
  acc.e += k * ((a.e + pa) * va + (b.e + pb) * vb - s * (b.e - a.e));
}

__global__ void cfd(const float* __restrict__ in, float* __restrict__ out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int cells = n * n * n;
  if (idx >= cells) return;
  int x = idx % n, y = idx / n % n, z = idx / (n * n);
  State c = load(in, idx, cells);
  State xm = load(in, idx - x + (x + n - 1) % n, cells);
  State xp = load(in, idx - x + (x + 1) % n, cells);
  State ym = load(in, idx + ((y + n - 1) % n - y) * n, cells);
  State yp = load(in, idx + ((y + 1) % n - y) * n, cells);
  State zm = load(in, idx + ((z + n - 1) % n - z) * n * n, cells);
  State zp = load(in, idx + ((z + 1) % n - z) * n * n, cells);
  State acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  face(c, xp, 0, 1.0f, acc);
  face(xm, c, 0, -1.0f, acc);
  face(c, yp, 1, 1.0f, acc);
  face(ym, c, 1, -1.0f, acc);
  face(c, zp, 2, 1.0f, acc);
  face(zm, c, 2, -1.0f, acc);
  const float dt = 0.01f;
  out[idx] = c.r - dt * acc.r;
  out[cells + idx] = c.mx - dt * acc.mx;
  out[2 * cells + idx] = c.my - dt * acc.my;
  out[3 * cells + idx] = c.mz - dt * acc.mz;
  out[4 * cells + idx] = c.e - dt * acc.e;
}

int main(int argc, char** argv) {
  const int n = 96;
  return cg_main(argc, argv, cfd, n, n * n * n, 5, 5);
}
