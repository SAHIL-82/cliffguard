// Register-pressure smoke kernel: 3D stencil gather + FMA mixing.
// 96 values stay live across a runtime loop, above the 64-register cap implied
// by __launch_bounds__(256, 4), so ptxas is expected to spill.
// Build with -DCG_SMEM_SPILL to opt in to CUDA 13.0 shared-memory spilling.
#include "cg_common.cuh"

#ifndef CG_ROUNDS
#define CG_ROUNDS 8
#endif

__global__ void __launch_bounds__(CG_TPB, 4)
smoke_reg_spill(const float* __restrict__ in, float* __restrict__ out, int n) {
#if defined(CG_SMEM_SPILL) && defined(__CUDA_ARCH__) && (CUDART_VERSION >= 13000)
  asm(".pragma \"enable_smem_spilling\";");
#endif
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int elems = n * n * n;
  if (idx >= elems) return;
  float v00 = in[(idx + 0 + 0 * n + 0 * n * n) % elems];
  float v01 = in[(idx + 1 + 0 * n + 0 * n * n) % elems];
  float v02 = in[(idx + 2 + 0 * n + 0 * n * n) % elems];
  float v03 = in[(idx + 3 + 0 * n + 0 * n * n) % elems];
  float v04 = in[(idx + 0 + 1 * n + 0 * n * n) % elems];
  float v05 = in[(idx + 1 + 1 * n + 0 * n * n) % elems];
  float v06 = in[(idx + 2 + 1 * n + 0 * n * n) % elems];
  float v07 = in[(idx + 3 + 1 * n + 0 * n * n) % elems];
  float v08 = in[(idx + 0 + 2 * n + 0 * n * n) % elems];
  float v09 = in[(idx + 1 + 2 * n + 0 * n * n) % elems];
  float v10 = in[(idx + 2 + 2 * n + 0 * n * n) % elems];
  float v11 = in[(idx + 3 + 2 * n + 0 * n * n) % elems];
  float v12 = in[(idx + 0 + 3 * n + 0 * n * n) % elems];
  float v13 = in[(idx + 1 + 3 * n + 0 * n * n) % elems];
  float v14 = in[(idx + 2 + 3 * n + 0 * n * n) % elems];
  float v15 = in[(idx + 3 + 3 * n + 0 * n * n) % elems];
  float v16 = in[(idx + 0 + 0 * n + 1 * n * n) % elems];
  float v17 = in[(idx + 1 + 0 * n + 1 * n * n) % elems];
  float v18 = in[(idx + 2 + 0 * n + 1 * n * n) % elems];
  float v19 = in[(idx + 3 + 0 * n + 1 * n * n) % elems];
  float v20 = in[(idx + 0 + 1 * n + 1 * n * n) % elems];
  float v21 = in[(idx + 1 + 1 * n + 1 * n * n) % elems];
  float v22 = in[(idx + 2 + 1 * n + 1 * n * n) % elems];
  float v23 = in[(idx + 3 + 1 * n + 1 * n * n) % elems];
  float v24 = in[(idx + 0 + 2 * n + 1 * n * n) % elems];
  float v25 = in[(idx + 1 + 2 * n + 1 * n * n) % elems];
  float v26 = in[(idx + 2 + 2 * n + 1 * n * n) % elems];
  float v27 = in[(idx + 3 + 2 * n + 1 * n * n) % elems];
  float v28 = in[(idx + 0 + 3 * n + 1 * n * n) % elems];
  float v29 = in[(idx + 1 + 3 * n + 1 * n * n) % elems];
  float v30 = in[(idx + 2 + 3 * n + 1 * n * n) % elems];
  float v31 = in[(idx + 3 + 3 * n + 1 * n * n) % elems];
  float v32 = in[(idx + 0 + 0 * n + 2 * n * n) % elems];
  float v33 = in[(idx + 1 + 0 * n + 2 * n * n) % elems];
  float v34 = in[(idx + 2 + 0 * n + 2 * n * n) % elems];
  float v35 = in[(idx + 3 + 0 * n + 2 * n * n) % elems];
  float v36 = in[(idx + 0 + 1 * n + 2 * n * n) % elems];
  float v37 = in[(idx + 1 + 1 * n + 2 * n * n) % elems];
  float v38 = in[(idx + 2 + 1 * n + 2 * n * n) % elems];
  float v39 = in[(idx + 3 + 1 * n + 2 * n * n) % elems];
  float v40 = in[(idx + 0 + 2 * n + 2 * n * n) % elems];
  float v41 = in[(idx + 1 + 2 * n + 2 * n * n) % elems];
  float v42 = in[(idx + 2 + 2 * n + 2 * n * n) % elems];
  float v43 = in[(idx + 3 + 2 * n + 2 * n * n) % elems];
  float v44 = in[(idx + 0 + 3 * n + 2 * n * n) % elems];
  float v45 = in[(idx + 1 + 3 * n + 2 * n * n) % elems];
  float v46 = in[(idx + 2 + 3 * n + 2 * n * n) % elems];
  float v47 = in[(idx + 3 + 3 * n + 2 * n * n) % elems];
  float v48 = in[(idx + 0 + 0 * n + 3 * n * n) % elems];
  float v49 = in[(idx + 1 + 0 * n + 3 * n * n) % elems];
  float v50 = in[(idx + 2 + 0 * n + 3 * n * n) % elems];
  float v51 = in[(idx + 3 + 0 * n + 3 * n * n) % elems];
  float v52 = in[(idx + 0 + 1 * n + 3 * n * n) % elems];
  float v53 = in[(idx + 1 + 1 * n + 3 * n * n) % elems];
  float v54 = in[(idx + 2 + 1 * n + 3 * n * n) % elems];
  float v55 = in[(idx + 3 + 1 * n + 3 * n * n) % elems];
  float v56 = in[(idx + 0 + 2 * n + 3 * n * n) % elems];
  float v57 = in[(idx + 1 + 2 * n + 3 * n * n) % elems];
  float v58 = in[(idx + 2 + 2 * n + 3 * n * n) % elems];
  float v59 = in[(idx + 3 + 2 * n + 3 * n * n) % elems];
  float v60 = in[(idx + 0 + 3 * n + 3 * n * n) % elems];
  float v61 = in[(idx + 1 + 3 * n + 3 * n * n) % elems];
  float v62 = in[(idx + 2 + 3 * n + 3 * n * n) % elems];
  float v63 = in[(idx + 3 + 3 * n + 3 * n * n) % elems];
  float v64 = in[(idx + 0 + 0 * n + 4 * n * n) % elems];
  float v65 = in[(idx + 1 + 0 * n + 4 * n * n) % elems];
  float v66 = in[(idx + 2 + 0 * n + 4 * n * n) % elems];
  float v67 = in[(idx + 3 + 0 * n + 4 * n * n) % elems];
  float v68 = in[(idx + 0 + 1 * n + 4 * n * n) % elems];
  float v69 = in[(idx + 1 + 1 * n + 4 * n * n) % elems];
  float v70 = in[(idx + 2 + 1 * n + 4 * n * n) % elems];
  float v71 = in[(idx + 3 + 1 * n + 4 * n * n) % elems];
  float v72 = in[(idx + 0 + 2 * n + 4 * n * n) % elems];
  float v73 = in[(idx + 1 + 2 * n + 4 * n * n) % elems];
  float v74 = in[(idx + 2 + 2 * n + 4 * n * n) % elems];
  float v75 = in[(idx + 3 + 2 * n + 4 * n * n) % elems];
  float v76 = in[(idx + 0 + 3 * n + 4 * n * n) % elems];
  float v77 = in[(idx + 1 + 3 * n + 4 * n * n) % elems];
  float v78 = in[(idx + 2 + 3 * n + 4 * n * n) % elems];
  float v79 = in[(idx + 3 + 3 * n + 4 * n * n) % elems];
  float v80 = in[(idx + 0 + 0 * n + 5 * n * n) % elems];
  float v81 = in[(idx + 1 + 0 * n + 5 * n * n) % elems];
  float v82 = in[(idx + 2 + 0 * n + 5 * n * n) % elems];
  float v83 = in[(idx + 3 + 0 * n + 5 * n * n) % elems];
  float v84 = in[(idx + 0 + 1 * n + 5 * n * n) % elems];
  float v85 = in[(idx + 1 + 1 * n + 5 * n * n) % elems];
  float v86 = in[(idx + 2 + 1 * n + 5 * n * n) % elems];
  float v87 = in[(idx + 3 + 1 * n + 5 * n * n) % elems];
  float v88 = in[(idx + 0 + 2 * n + 5 * n * n) % elems];
  float v89 = in[(idx + 1 + 2 * n + 5 * n * n) % elems];
  float v90 = in[(idx + 2 + 2 * n + 5 * n * n) % elems];
  float v91 = in[(idx + 3 + 2 * n + 5 * n * n) % elems];
  float v92 = in[(idx + 0 + 3 * n + 5 * n * n) % elems];
  float v93 = in[(idx + 1 + 3 * n + 5 * n * n) % elems];
  float v94 = in[(idx + 2 + 3 * n + 5 * n * n) % elems];
  float v95 = in[(idx + 3 + 3 * n + 5 * n * n) % elems];
  volatile int rounds = CG_ROUNDS;  // keeps the loop from being unrolled
  for (int r = 0, end = rounds; r < end; ++r) {
    v00 = fmaf(0.5f, v00, 0.5f * v37);
    v01 = fmaf(0.5f, v01, 0.5f * v38);
    v02 = fmaf(0.5f, v02, 0.5f * v39);
    v03 = fmaf(0.5f, v03, 0.5f * v40);
    v04 = fmaf(0.5f, v04, 0.5f * v41);
    v05 = fmaf(0.5f, v05, 0.5f * v42);
    v06 = fmaf(0.5f, v06, 0.5f * v43);
    v07 = fmaf(0.5f, v07, 0.5f * v44);
    v08 = fmaf(0.5f, v08, 0.5f * v45);
    v09 = fmaf(0.5f, v09, 0.5f * v46);
    v10 = fmaf(0.5f, v10, 0.5f * v47);
    v11 = fmaf(0.5f, v11, 0.5f * v48);
    v12 = fmaf(0.5f, v12, 0.5f * v49);
    v13 = fmaf(0.5f, v13, 0.5f * v50);
    v14 = fmaf(0.5f, v14, 0.5f * v51);
    v15 = fmaf(0.5f, v15, 0.5f * v52);
    v16 = fmaf(0.5f, v16, 0.5f * v53);
    v17 = fmaf(0.5f, v17, 0.5f * v54);
    v18 = fmaf(0.5f, v18, 0.5f * v55);
    v19 = fmaf(0.5f, v19, 0.5f * v56);
    v20 = fmaf(0.5f, v20, 0.5f * v57);
    v21 = fmaf(0.5f, v21, 0.5f * v58);
    v22 = fmaf(0.5f, v22, 0.5f * v59);
    v23 = fmaf(0.5f, v23, 0.5f * v60);
    v24 = fmaf(0.5f, v24, 0.5f * v61);
    v25 = fmaf(0.5f, v25, 0.5f * v62);
    v26 = fmaf(0.5f, v26, 0.5f * v63);
    v27 = fmaf(0.5f, v27, 0.5f * v64);
    v28 = fmaf(0.5f, v28, 0.5f * v65);
    v29 = fmaf(0.5f, v29, 0.5f * v66);
    v30 = fmaf(0.5f, v30, 0.5f * v67);
    v31 = fmaf(0.5f, v31, 0.5f * v68);
    v32 = fmaf(0.5f, v32, 0.5f * v69);
    v33 = fmaf(0.5f, v33, 0.5f * v70);
    v34 = fmaf(0.5f, v34, 0.5f * v71);
    v35 = fmaf(0.5f, v35, 0.5f * v72);
    v36 = fmaf(0.5f, v36, 0.5f * v73);
    v37 = fmaf(0.5f, v37, 0.5f * v74);
    v38 = fmaf(0.5f, v38, 0.5f * v75);
    v39 = fmaf(0.5f, v39, 0.5f * v76);
    v40 = fmaf(0.5f, v40, 0.5f * v77);
    v41 = fmaf(0.5f, v41, 0.5f * v78);
    v42 = fmaf(0.5f, v42, 0.5f * v79);
    v43 = fmaf(0.5f, v43, 0.5f * v80);
    v44 = fmaf(0.5f, v44, 0.5f * v81);
    v45 = fmaf(0.5f, v45, 0.5f * v82);
    v46 = fmaf(0.5f, v46, 0.5f * v83);
    v47 = fmaf(0.5f, v47, 0.5f * v84);
    v48 = fmaf(0.5f, v48, 0.5f * v85);
    v49 = fmaf(0.5f, v49, 0.5f * v86);
    v50 = fmaf(0.5f, v50, 0.5f * v87);
    v51 = fmaf(0.5f, v51, 0.5f * v88);
    v52 = fmaf(0.5f, v52, 0.5f * v89);
    v53 = fmaf(0.5f, v53, 0.5f * v90);
    v54 = fmaf(0.5f, v54, 0.5f * v91);
    v55 = fmaf(0.5f, v55, 0.5f * v92);
    v56 = fmaf(0.5f, v56, 0.5f * v93);
    v57 = fmaf(0.5f, v57, 0.5f * v94);
    v58 = fmaf(0.5f, v58, 0.5f * v95);
    v59 = fmaf(0.5f, v59, 0.5f * v00);
    v60 = fmaf(0.5f, v60, 0.5f * v01);
    v61 = fmaf(0.5f, v61, 0.5f * v02);
    v62 = fmaf(0.5f, v62, 0.5f * v03);
    v63 = fmaf(0.5f, v63, 0.5f * v04);
    v64 = fmaf(0.5f, v64, 0.5f * v05);
    v65 = fmaf(0.5f, v65, 0.5f * v06);
    v66 = fmaf(0.5f, v66, 0.5f * v07);
    v67 = fmaf(0.5f, v67, 0.5f * v08);
    v68 = fmaf(0.5f, v68, 0.5f * v09);
    v69 = fmaf(0.5f, v69, 0.5f * v10);
    v70 = fmaf(0.5f, v70, 0.5f * v11);
    v71 = fmaf(0.5f, v71, 0.5f * v12);
    v72 = fmaf(0.5f, v72, 0.5f * v13);
    v73 = fmaf(0.5f, v73, 0.5f * v14);
    v74 = fmaf(0.5f, v74, 0.5f * v15);
    v75 = fmaf(0.5f, v75, 0.5f * v16);
    v76 = fmaf(0.5f, v76, 0.5f * v17);
    v77 = fmaf(0.5f, v77, 0.5f * v18);
    v78 = fmaf(0.5f, v78, 0.5f * v19);
    v79 = fmaf(0.5f, v79, 0.5f * v20);
    v80 = fmaf(0.5f, v80, 0.5f * v21);
    v81 = fmaf(0.5f, v81, 0.5f * v22);
    v82 = fmaf(0.5f, v82, 0.5f * v23);
    v83 = fmaf(0.5f, v83, 0.5f * v24);
    v84 = fmaf(0.5f, v84, 0.5f * v25);
    v85 = fmaf(0.5f, v85, 0.5f * v26);
    v86 = fmaf(0.5f, v86, 0.5f * v27);
    v87 = fmaf(0.5f, v87, 0.5f * v28);
    v88 = fmaf(0.5f, v88, 0.5f * v29);
    v89 = fmaf(0.5f, v89, 0.5f * v30);
    v90 = fmaf(0.5f, v90, 0.5f * v31);
    v91 = fmaf(0.5f, v91, 0.5f * v32);
    v92 = fmaf(0.5f, v92, 0.5f * v33);
    v93 = fmaf(0.5f, v93, 0.5f * v34);
    v94 = fmaf(0.5f, v94, 0.5f * v35);
    v95 = fmaf(0.5f, v95, 0.5f * v36);
  }
  out[idx] = (1.0f / 96.0f) * (v00 + v01 + v02 + v03 + v04 + v05 + v06 + v07 +
      v08 + v09 + v10 + v11 + v12 + v13 + v14 + v15 +
      v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23 +
      v24 + v25 + v26 + v27 + v28 + v29 + v30 + v31 +
      v32 + v33 + v34 + v35 + v36 + v37 + v38 + v39 +
      v40 + v41 + v42 + v43 + v44 + v45 + v46 + v47 +
      v48 + v49 + v50 + v51 + v52 + v53 + v54 + v55 +
      v56 + v57 + v58 + v59 + v60 + v61 + v62 + v63 +
      v64 + v65 + v66 + v67 + v68 + v69 + v70 + v71 +
      v72 + v73 + v74 + v75 + v76 + v77 + v78 + v79 +
      v80 + v81 + v82 + v83 + v84 + v85 + v86 + v87 +
      v88 + v89 + v90 + v91 + v92 + v93 + v94 + v95);
}

int main(int argc, char** argv) {
  const int n = 128;
  return cg_main(argc, argv, smoke_reg_spill, n, n * n * n, 1, 1);
}
