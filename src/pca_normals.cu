#include "pca_normals.cuh"
#include "pca_math.cuh"

/* --------------------------------------------------------------------------- */
/*  ComputeNormals kernel                                                       */
/* --------------------------------------------------------------------------- */

__global__ void ComputeNormals(
    const float*   pos_sorted,   // (N, 3) AoS
    const int32_t* nn_idx,       // (N, k)
    int            k,
    int            N,
    float*         normals_out   // (N, 3)
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    // Build 3x3 covariance matrix (upper triangle) of the k neighbours
    // We use the centroid of the neighbourhood (including point i itself via the kNN list)
    float cx=0,cy=0,cz=0;
    int valid = 0;
    for (int j = 0; j < k; ++j) {
        int nb = nn_idx[i*k + j];
        if (nb < 0 || nb >= N) continue;
        cx += pos_sorted[nb*3+0];
        cy += pos_sorted[nb*3+1];
        cz += pos_sorted[nb*3+2];
        ++valid;
    }
    if (valid < 3) {
        // Not enough neighbours – output zero normal
        normals_out[i*3+0] = 0.f;
        normals_out[i*3+1] = 0.f;
        normals_out[i*3+2] = 1.f;
        return;
    }
    float inv_v = 1.f / valid;
    cx *= inv_v; cy *= inv_v; cz *= inv_v;

    float C00=0,C01=0,C02=0,C11=0,C12=0,C22=0;
    for (int j = 0; j < k; ++j) {
        int nb = nn_idx[i*k + j];
        if (nb < 0 || nb >= N) continue;
        float dx = pos_sorted[nb*3+0] - cx;
        float dy = pos_sorted[nb*3+1] - cy;
        float dz = pos_sorted[nb*3+2] - cz;
        C00 += dx*dx; C01 += dx*dy; C02 += dx*dz;
                      C11 += dy*dy; C12 += dy*dz;
                                    C22 += dz*dz;
    }

    float l1, l2, l3;
    sym3_eigenvalues(C00, C01, C02, C11, C12, C22, l1, l2, l3);

    float vx, vy, vz;
    sym3_eigenvec(C00, C01, C02, C11, C12, C22, l1, vx, vy, vz);

    normals_out[i*3+0] = vx;
    normals_out[i*3+1] = vy;
    normals_out[i*3+2] = vz;
}


