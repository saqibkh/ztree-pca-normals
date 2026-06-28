#pragma once
#include <cuda_runtime.h>
#include <cstdint>

// Compute normal vectors for N points via PCA over k nearest neighbours.
// pos_sorted : (N, 3) float, points in Morton-sorted order
// nn_idx     : (N, k) int32, k-NN indices (in Morton-sorted space)
// k          : number of neighbours
// N          : number of points
// normals_out: (N, 3) float output – normals in Morton-sorted order
__global__ void ComputeNormals(
    const float*   pos_sorted,
    const int32_t* nn_idx,
    int            k,
    int            N,
    float*         normals_out
);


