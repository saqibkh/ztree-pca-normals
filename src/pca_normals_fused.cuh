#pragma once

#include <cuda_runtime.h>
#include <math_constants.h>

#include "ztree_cuda/common/data.cuh"
#include "ztree_cuda/common/math.cuh"
#include "ztree_cuda/common/iterators.cuh"
#ifdef rad2
#  undef rad2
#endif
#include "ztree_cuda/knn.cuh"
#include "pca_math.cuh"

/* ===========================================================================
   V1: Fused heap – stores 3D positions in the heap registers.
   Pro: single pass, no re-read.
   Con: 129 registers/thread (kmax=32) → ~22% SM occupancy.
   =========================================================================== */

template<int K>
struct NearestKWithPos {
    float r2s[K];
    float px[K], py[K], pz[K];
    int   n_filled;

    __device__ __forceinline__
    NearestKWithPos() {
        #pragma unroll
        for (int i = 0; i < K; ++i) {
            r2s[i] = CUDART_INF_F;
            px[i] = py[i] = pz[i] = 0.f;
        }
        n_filled = 0;
    }

    __device__ __forceinline__ float max_r2() const { return r2s[K-1]; }

    __device__ __forceinline__
    void consider(float r2, float x, float y, float z) {
        if (r2 > r2s[K-1]) return;
        bool active = true;
        #pragma unroll
        for (int i = K - 2; i >= 0; --i) {
            bool take = active && (r2 < r2s[i]);
            r2s[i+1] = active ? (take ? r2s[i] : r2) : r2s[i+1];
            px[i+1]  = active ? (take ? px[i]  : x)  : px[i+1];
            py[i+1]  = active ? (take ? py[i]  : y)  : py[i+1];
            pz[i+1]  = active ? (take ? pz[i]  : z)  : pz[i+1];
            active = take;
        }
        r2s[0] = active ? r2 : r2s[0];
        px[0]  = active ? x  : px[0];
        py[0]  = active ? y  : py[0];
        pz[0]  = active ? z  : pz[0];
        if (n_filled < K) n_filled++;
    }

    __device__
    void get_normal(float& nx, float& ny, float& nz, int k) const {
        int cnt = (n_filled < k) ? n_filled : k;
        if (cnt < 3) { nx = 0.f; ny = 0.f; nz = 1.f; return; }
        // Single-pass König formula: anchor = first neighbour (px[0]).
        // |dx| ≤ kNN-radius → values are small, no cancellation.
        // C_mean = (M - S·Sᵀ/n) / n  where M = Σ(x-a)(x-a)ᵀ, S = Σ(x-a).
        float ax = px[0], ay = py[0], az = pz[0];
        float Sx=0, Sy=0, Sz=0;
        float C00=0,C01=0,C02=0,C11=0,C12=0,C22=0;
        for (int i = 0; i < cnt; ++i) {
            float dx = px[i]-ax, dy = py[i]-ay, dz = pz[i]-az;
            Sx += dx; Sy += dy; Sz += dz;
            C00 += dx*dx; C01 += dx*dy; C02 += dx*dz;
                          C11 += dy*dy; C12 += dy*dz;
                                        C22 += dz*dz;
        }
        float inv = 1.f / (float)cnt;
        C00 = (C00 - Sx*Sx*inv) * inv;
        C01 = (C01 - Sx*Sy*inv) * inv;
        C02 = (C02 - Sx*Sz*inv) * inv;
        C11 = (C11 - Sy*Sy*inv) * inv;
        C12 = (C12 - Sy*Sz*inv) * inv;
        C22 = (C22 - Sz*Sz*inv) * inv;
        float l1, l2, l3;
        sym3_eigenvalues(C00, C01, C02, C11, C12, C22, l1, l2, l3);
        sym3_eigenvec   (C00, C01, C02, C11, C12, C22, l1, nx, ny, nz);
    }

    __device__
    void get_normal_stddev(float& nx, float& ny, float& nz, float& sd, int k) const {
        int cnt = (n_filled < k) ? n_filled : k;
        if (cnt < 3) { nx = 0.f; ny = 0.f; nz = 1.f; sd = 0.f; return; }
        float ax = px[0], ay = py[0], az = pz[0];
        float Sx=0, Sy=0, Sz=0;
        float C00=0,C01=0,C02=0,C11=0,C12=0,C22=0;
        for (int i = 0; i < cnt; ++i) {
            float dx = px[i]-ax, dy = py[i]-ay, dz = pz[i]-az;
            Sx += dx; Sy += dy; Sz += dz;
            C00 += dx*dx; C01 += dx*dy; C02 += dx*dz;
                          C11 += dy*dy; C12 += dy*dz;
                                        C22 += dz*dz;
        }
        float inv = 1.f / (float)cnt;
        C00 = (C00 - Sx*Sx*inv) * inv;
        C01 = (C01 - Sx*Sy*inv) * inv;
        C02 = (C02 - Sx*Sz*inv) * inv;
        C11 = (C11 - Sy*Sy*inv) * inv;
        C12 = (C12 - Sy*Sz*inv) * inv;
        C22 = (C22 - Sz*Sz*inv) * inv;
        float l1, l2, l3;
        sym3_eigenvalues(C00, C01, C02, C11, C12, C22, l1, l2, l3);
        sym3_eigenvec   (C00, C01, C02, C11, C12, C22, l1, nx, ny, nz);
        sd = sqrtf(l1 > 0.f ? l1 : 0.f);
    }
};

template<int kmax, int dim, typename tvec>
__global__ void KnnLeaf2LeafNormalsKernelV1(
    ConstInteractionList ilist,
    const int*           splT,
    const Vec<dim,tvec>* xT,
    const int*           splQ,
    const Vec<dim,tvec>* xQ,
    float*               normals_out,
    int k, float boxsize,
    float*               stddev_out  = nullptr,
    const Vec<dim,tvec>* dirT        = nullptr, //!< beam dirs (tree order); null = off
    const Vec<dim,tvec>* dirQarr     = nullptr, //!< beam dirs (query order); == dirT self-mode
    float                cos_thresh  = -1.f     //!< keep neighbour iff dot(dirQ,dirN) >= this
) {
    int ileafQ  = blockIdx.x;
    int iqstart = splQ[ileafQ], iqend = splQ[ileafQ + 1];

    extern __shared__ char shared_mem[];
    PosId<dim, tvec>* particles = reinterpret_cast<PosId<dim, tvec>*>(shared_mem);

    for (int qoff = iqstart; qoff < iqend; qoff += blockDim.x) {
        int ipartQ = min(qoff + (int)threadIdx.x, iqend - 1);
        Vec<dim,tvec> posQ = xQ[ipartQ];
        Vec<dim,tvec> dQ; if (dirQarr) dQ = dirQarr[ipartQ];
        NearestKWithPos<kmax> nearestK;

        PrefetchList2<int,float> pf(ilist.isrc, ilist.rad2,
                                    ilist.spl[ileafQ], ilist.spl[ileafQ + 1]);
        while (!pf.finished()) {
            Pair<int,float> iv = pf.next();
            int   ileafT = iv.first;
            float r2T    = iv.second;
            bool any = syncthreads_or(r2T <= nearestK.max_r2() * (1.f + 1e-6f));
            if (!any) break;

            int is = splT[ileafT], ie = splT[ileafT + 1];
            for (int ioff = is; ioff < ie; ioff += blockDim.x) {
                int nload = min((int)blockDim.x, ie - ioff);
                for (int i = threadIdx.x; i < nload; i += blockDim.x)
                    particles[i] = {xT[ioff + i], ioff + i};
                __syncthreads();
                for (int j = 0; j < nload; j++) {
                    Vec<dim,tvec> p = particles[j].pos;
                    if (dirT) { // direction filter: skip dissimilar-beam neighbours
                        Vec<dim,tvec> dn = dirT[particles[j].id];
                        if ((float)dQ[0]*(float)dn[0]+(float)dQ[1]*(float)dn[1]+(float)dQ[2]*(float)dn[2] < cos_thresh) continue;
                    }
                    tvec r2 = distance_squared<dim,tvec>(p, posQ, boxsize);
                    nearestK.consider((float)r2, p[0], p[1], p[2]);
                }
                __syncthreads();
            }
        }

        if (qoff + (int)threadIdx.x < iqend) {
            float nx, ny, nz;
            if (stddev_out) {
                float sd;
                nearestK.get_normal_stddev(nx, ny, nz, sd, k);
                stddev_out[ipartQ] = sd;
            } else {
                nearestK.get_normal(nx, ny, nz, k);
            }
            if (dirQarr) { // orient against the beam (n.dir < 0)
                float nd = nx*(float)dQ[0]+ny*(float)dQ[1]+nz*(float)dQ[2];
                if (nd > 0.f) { nx=-nx; ny=-ny; nz=-nz; }
            }
            normals_out[ipartQ * 3 + 0] = nx;
            normals_out[ipartQ * 3 + 1] = ny;
            normals_out[ipartQ * 3 + 2] = nz;
        }
        __syncthreads();
    }
}

/* ===========================================================================
   V2: Standard heap (r2+id only) + post-search position re-read from L2.
   Pro: ~76 registers/thread → ~39% SM occupancy (vs 22% for V1).
        Eliminates 3 extra conditional moves/level in consider().
   Con: 30 extra global-memory reads per particle (typically L2-cached).
   =========================================================================== */

template<int kmax, int dim, typename tvec>
__global__ void KnnLeaf2LeafNormalsKernelV2(
    ConstInteractionList ilist,
    const int*           splT,
    const Vec<dim,tvec>* xT,     // sorted positions (indexed by neighbor IDs)
    const int*           splQ,
    const Vec<dim,tvec>* xQ,
    float*               normals_out,
    int k, float boxsize,
    float*               stddev_out  = nullptr,
    int32_t*             knn_ids_out = nullptr,  // debug: (N,k) Morton-sorted kNN IDs
    const Vec<dim,tvec>* dirT        = nullptr,  //!< beam dirs (tree order); null = off
    const Vec<dim,tvec>* dirQarr     = nullptr,  //!< beam dirs (query order); == dirT self-mode
    float                cos_thresh  = -1.f      //!< keep neighbour iff dot(dirQ,dirN) >= this
) {
    int ileafQ  = blockIdx.x;
    int iqstart = splQ[ileafQ], iqend = splQ[ileafQ + 1];

    extern __shared__ char shared_mem[];
    PosId<dim, tvec>* particles = reinterpret_cast<PosId<dim, tvec>*>(shared_mem);

    for (int qoff = iqstart; qoff < iqend; qoff += blockDim.x) {
        int ipartQ = min(qoff + (int)threadIdx.x, iqend - 1);
        Vec<dim,tvec> posQ = xQ[ipartQ];
        Vec<dim,tvec> dQ; if (dirQarr) dQ = dirQarr[ipartQ];

        // Standard heap: r2+id only, no positions stored
        SortedNearestK<kmax, tvec> nearestK(CUDART_INF_F, -1);

        PrefetchList2<int,float> pf(ilist.isrc, ilist.rad2,
                                    ilist.spl[ileafQ], ilist.spl[ileafQ + 1]);
        while (!pf.finished()) {
            Pair<int,float> iv = pf.next();
            int   ileafT = iv.first;
            float r2T    = iv.second;
            bool any = syncthreads_or(r2T <= nearestK.max_r2() * (1.f + 1e-6f));
            if (!any) break;

            int is = splT[ileafT], ie = splT[ileafT + 1];
            for (int ioff = is; ioff < ie; ioff += blockDim.x) {
                int nload = min((int)blockDim.x, ie - ioff);
                for (int i = threadIdx.x; i < nload; i += blockDim.x)
                    particles[i] = {xT[ioff + i], ioff + i};
                __syncthreads();
                for (int j = 0; j < nload; j++) {
                    // unfiltered gather; faces separated after the PCA (adaptive, below)
                    tvec r2 = distance_squared<dim,tvec>(particles[j].pos, posQ, boxsize);
                    nearestK.consider(r2, particles[j].id);
                }
                __syncthreads();
            }
        }

        // Optionally write kNN IDs for debugging.
        if (knn_ids_out && qoff + (int)threadIdx.x < iqend) {
            for (int j = 0; j < k; j++)
                knn_ids_out[(size_t)ipartQ * k + j] = nearestK.ids[j];
        }

        // Re-read positions of k nearest neighbors from global memory.
        // They were accessed moments ago → very high L2 hit rate.
        // Single-pass König formula: anchor = posQ (within kNN-radius of all neighbors).
        // C_mean = (M - S·Sᵀ/n) / n  where M = Σ(x-posQ)(x-posQ)ᵀ, S = Σ(x-posQ).
        if (qoff + (int)threadIdx.x < iqend) {
            float ax = (float)posQ[0], ay = (float)posQ[1], az = (float)posQ[2];
            float Sx=0, Sy=0, Sz=0;
            float C00=0,C01=0,C02=0,C11=0,C12=0,C22=0;
            int cnt = 0;
            for (int j = 0; j < k; j++) {
                int id = nearestK.ids[j];
                if (id < 0) break;
                Vec<dim,tvec> p = xT[id];
                float dx = (float)p[0]-ax, dy = (float)p[1]-ay, dz = (float)p[2]-az;
                Sx += dx; Sy += dy; Sz += dz;
                C00 += dx*dx; C01 += dx*dy; C02 += dx*dz;
                              C11 += dy*dy; C12 += dy*dz;
                                            C22 += dz*dz;
                cnt++;
            }
            float nx, ny, nz;
            if (cnt >= 3) {
                float inv = 1.f / (float)cnt;
                C00 = (C00 - Sx*Sx*inv) * inv;
                C01 = (C01 - Sx*Sy*inv) * inv;
                C02 = (C02 - Sx*Sz*inv) * inv;
                C11 = (C11 - Sy*Sy*inv) * inv;
                C12 = (C12 - Sy*Sz*inv) * inv;
                C22 = (C22 - Sz*Sz*inv) * inv;
                float l1, l2, l3;
                sym3_eigenvalues(C00, C01, C02, C11, C12, C22, l1, l2, l3);
                sym3_eigenvec   (C00, C01, C02, C11, C12, C22, l1, nx, ny, nz);
                if (dirT) {
                    float nd = nx*(float)dQ[0]+ny*(float)dQ[1]+nz*(float)dQ[2];
                    if (nd > 0.f) { nx=-nx; ny=-ny; nz=-nz; }   // orient against beam
                    // ADAPTIVE separation (see MixedNormalsKernel): re-PCA over the
                    // same-side subset only when the neighbourhood is mixed (front+back).
                    const float T = 0.1f;
                    bool mixed = false;
                    for (int j = 0; j < k; j++) {
                        int id = nearestK.ids[j]; if (id < 0) break;
                        Vec<dim,tvec> dn = dirT[id];
                        if (nx*(float)dn[0]+ny*(float)dn[1]+nz*(float)dn[2] > T) { mixed = true; break; }
                    }
                    if (mixed) {
                        float sx=0,sy=0,sz=0,m00=0,m01=0,m02=0,m11=0,m12=0,m22=0; int cnt2=0;
                        for (int j = 0; j < k; j++) {
                            int id = nearestK.ids[j]; if (id < 0) break;
                            Vec<dim,tvec> dn = dirT[id];
                            if (nx*(float)dn[0]+ny*(float)dn[1]+nz*(float)dn[2] > T) continue;
                            Vec<dim,tvec> p = xT[id];
                            float dx=(float)p[0]-ax, dy=(float)p[1]-ay, dz=(float)p[2]-az;
                            sx+=dx; sy+=dy; sz+=dz;
                            m00+=dx*dx; m01+=dx*dy; m02+=dx*dz; m11+=dy*dy; m12+=dy*dz; m22+=dz*dz;
                            cnt2++;
                        }
                        if (cnt2 >= 3) {
                            float i2=1.f/(float)cnt2;
                            float a00=(m00-sx*sx*i2)*i2, a01=(m01-sx*sy*i2)*i2, a02=(m02-sx*sz*i2)*i2;
                            float a11=(m11-sy*sy*i2)*i2, a12=(m12-sy*sz*i2)*i2, a22=(m22-sz*sz*i2)*i2;
                            sym3_eigenvalues(a00,a01,a02,a11,a12,a22, l1,l2,l3);
                            sym3_eigenvec(a00,a01,a02,a11,a12,a22, l1, nx,ny,nz);
                            float nd2 = nx*(float)dQ[0]+ny*(float)dQ[1]+nz*(float)dQ[2];
                            if (nd2 > 0.f) { nx=-nx; ny=-ny; nz=-nz; }
                        }
                    }
                }
                if (stddev_out) stddev_out[ipartQ] = sqrtf(l1 > 0.f ? l1 : 0.f);
            } else {
                nx = 0.f; ny = 0.f; nz = 1.f;
                if (stddev_out) stddev_out[ipartQ] = 0.f;
            }
            normals_out[ipartQ * 3 + 0] = nx;
            normals_out[ipartQ * 3 + 1] = ny;
            normals_out[ipartQ * 3 + 2] = nz;
        }
        __syncthreads();
    }
}

/* ===========================================================================
   Host wrappers
   =========================================================================== */

template<int dim, typename tvec>
std::string KnnLeaf2LeafNormalsV1(
    cudaStream_t stream,
    const int* ilist_spl, const int* ilist_isrc, const float* ilist_r2,
    const int* splT, const Vec<dim,tvec>* xT,
    const int* splQ, const Vec<dim,tvec>* xQ,
    float* normals_out, int k, float boxsize, size_t nleaves_query,
    float* stddev_out = nullptr,
    const Vec<dim,tvec>* dirT = nullptr, const Vec<dim,tvec>* dirQ = nullptr, float cos_thresh = -1.f)
{
    if (k > 32) return "KnnLeaf2LeafNormalsV1: k > 32 not supported";
    int bs = 32, smem = bs * (int)sizeof(PosId<dim,tvec>);
    ConstInteractionList il = {ilist_spl, ilist_isrc, ilist_r2};
    unsigned ng = (unsigned)nleaves_query;
    if      (k <= 8)  KnnLeaf2LeafNormalsKernelV1< 8,dim,tvec><<<ng,bs,smem,stream>>>(il,splT,xT,splQ,xQ,normals_out,k,boxsize,stddev_out,dirT,dirQ,cos_thresh);
    else if (k <= 16) KnnLeaf2LeafNormalsKernelV1<16,dim,tvec><<<ng,bs,smem,stream>>>(il,splT,xT,splQ,xQ,normals_out,k,boxsize,stddev_out,dirT,dirQ,cos_thresh);
    else              KnnLeaf2LeafNormalsKernelV1<32,dim,tvec><<<ng,bs,smem,stream>>>(il,splT,xT,splQ,xQ,normals_out,k,boxsize,stddev_out,dirT,dirQ,cos_thresh);
    return {};
}

template<int dim, typename tvec>
std::string KnnLeaf2LeafNormalsV2(
    cudaStream_t stream,
    const int* ilist_spl, const int* ilist_isrc, const float* ilist_r2,
    const int* splT, const Vec<dim,tvec>* xT,
    const int* splQ, const Vec<dim,tvec>* xQ,
    float* normals_out, int k, float boxsize, size_t nleaves_query,
    float* stddev_out = nullptr, int32_t* knn_ids_out = nullptr,
    const Vec<dim,tvec>* dirT = nullptr, const Vec<dim,tvec>* dirQ = nullptr, float cos_thresh = -1.f)
{
    if (k > 32) return "KnnLeaf2LeafNormalsV2: k > 32 not supported";
    int bs = 32, smem = bs * (int)sizeof(PosId<dim,tvec>);
    ConstInteractionList il = {ilist_spl, ilist_isrc, ilist_r2};
    unsigned ng = (unsigned)nleaves_query;
    if      (k <= 8)  KnnLeaf2LeafNormalsKernelV2< 8,dim,tvec><<<ng,bs,smem,stream>>>(il,splT,xT,splQ,xQ,normals_out,k,boxsize,stddev_out,knn_ids_out,dirT,dirQ,cos_thresh);
    else if (k <= 16) KnnLeaf2LeafNormalsKernelV2<16,dim,tvec><<<ng,bs,smem,stream>>>(il,splT,xT,splQ,xQ,normals_out,k,boxsize,stddev_out,knn_ids_out,dirT,dirQ,cos_thresh);
    else              KnnLeaf2LeafNormalsKernelV2<32,dim,tvec><<<ng,bs,smem,stream>>>(il,splT,xT,splQ,xQ,normals_out,k,boxsize,stddev_out,knn_ids_out,dirT,dirQ,cos_thresh);
    return {};
}

// Default: V2 (better occupancy)
template<int dim, typename tvec>
std::string KnnLeaf2LeafNormals(
    cudaStream_t stream,
    const int* ilist_spl, const int* ilist_isrc, const float* ilist_r2,
    const int* splT, const Vec<dim,tvec>* xT,
    const int* splQ, const Vec<dim,tvec>* xQ,
    float* normals_out, int k, float boxsize, size_t nleaves_query,
    float* stddev_out = nullptr,
    const Vec<dim,tvec>* dirT = nullptr, const Vec<dim,tvec>* dirQ = nullptr, float cos_thresh = -1.f)
{
    return KnnLeaf2LeafNormalsV2<dim,tvec>(
        stream, ilist_spl, ilist_isrc, ilist_r2,
        splT, xT, splQ, xQ, normals_out, k, boxsize, nleaves_query, stddev_out,
        /*knn_ids_out=*/nullptr, dirT, dirQ, cos_thresh);
}

/* ===========================================================================
   Radius-based normals: fixed-sphere neighbourhood, variable neighbour count.

   Single-pass König formula: anchor = posQ (always within r2_limit of all
   accepted neighbours → |dx| ≤ radius → no cancellation).
   C_mean = (M - S·Sᵀ/n) / n  where M = Σ(x-posQ)(x-posQ)ᵀ, S = Σ(x-posQ).

   All 32 threads traverse the interaction list together so that
   PrefetchList2::next() (__shfl_sync) and __syncthreads() are always called
   uniformly.  The early exit (r2T > r2_limit) is safe because r2T is
   warp-broadcast (identical across all threads).

   Points with fewer than 3 sphere neighbours receive the default normal (0,0,1).
   stddev = sqrt(min eigenvalue of C_mean) = RMS ⊥ distance (m).
   =========================================================================== */

template<int dim, typename tvec>
__global__ void RadiusNormalsKernel(
    ConstInteractionList ilist,
    const int*           splT,
    const Vec<dim,tvec>* xT,
    const int*           splQ,
    const Vec<dim,tvec>* xQ,
    float*               normals_out,
    float                r2_limit,   // radius² for sphere test
    float                boxsize,
    float*               stddev_out,
    const Vec<dim,tvec>* dirT       = nullptr, //!< beam dirs (tree order); null = off
    const Vec<dim,tvec>* dirQarr    = nullptr, //!< beam dirs (query order); == dirT self-mode
    float                cos_thresh = -1.f     //!< keep neighbour iff dot(dirQ,dirN) >= this
) {
    constexpr int k_min = 3;
    int ileafQ  = blockIdx.x;
    int iqstart = splQ[ileafQ], iqend = splQ[ileafQ + 1];

    extern __shared__ char shared_mem[];
    PosId<dim, tvec>* particles = reinterpret_cast<PosId<dim, tvec>*>(shared_mem);

    for (int qoff = iqstart; qoff < iqend; qoff += blockDim.x) {
        int ipartQ = min(qoff + (int)threadIdx.x, iqend - 1);
        Vec<dim,tvec> posQ = xQ[ipartQ];
        Vec<dim,tvec> dQ; if (dirQarr) dQ = dirQarr[ipartQ];
        bool valid = (qoff + (int)threadIdx.x < iqend);

        // Single-pass: accumulate M = Σ(x-posQ)(x-posQ)ᵀ and S = Σ(x-posQ)
        float Sx=0, Sy=0, Sz=0;
        float C00=0, C01=0, C02=0, C11=0, C12=0, C22=0;
        int cnt = 0;
        {
            PrefetchList2<int,float> pf(ilist.isrc, ilist.rad2,
                                        ilist.spl[ileafQ], ilist.spl[ileafQ + 1]);
            while (!pf.finished()) {
                Pair<int,float> iv = pf.next();
                int   ileafT = iv.first;
                float r2T    = iv.second;
                // r2T is warp-broadcast → uniform break, no syncthreads_or needed.
                if (r2T > r2_limit) break;
                int is = splT[ileafT], ie = splT[ileafT + 1];
                for (int ioff = is; ioff < ie; ioff += blockDim.x) {
                    int nload = min((int)blockDim.x, ie - ioff);
                    for (int i = threadIdx.x; i < nload; i += blockDim.x)
                        particles[i] = {xT[ioff + i], ioff + i};
                    __syncthreads();
                    for (int j = 0; j < nload; j++) {
                        if (dirT) { // direction filter
                            Vec<dim,tvec> dn = dirT[particles[j].id];
                            if ((float)dQ[0]*(float)dn[0]+(float)dQ[1]*(float)dn[1]+(float)dQ[2]*(float)dn[2] < cos_thresh) continue;
                        }
                        tvec r2 = distance_squared<dim,tvec>(particles[j].pos, posQ, boxsize);
                        if ((float)r2 <= r2_limit) {
                            float dx = (float)particles[j].pos[0] - (float)posQ[0];
                            float dy = (float)particles[j].pos[1] - (float)posQ[1];
                            float dz = (float)particles[j].pos[2] - (float)posQ[2];
                            Sx += dx; Sy += dy; Sz += dz;
                            C00 += dx*dx; C01 += dx*dy; C02 += dx*dz;
                                          C11 += dy*dy; C12 += dy*dz;
                                                        C22 += dz*dz;
                            cnt++;
                        }
                    }
                    __syncthreads();
                }
            }
        }

        if (valid) {
            float nx, ny, nz;
            if (cnt >= k_min) {
                // König correction: C_mean = (M - S·Sᵀ/n) / n
                float inv = 1.f / (float)cnt;
                C00 = (C00 - Sx*Sx*inv) * inv;
                C01 = (C01 - Sx*Sy*inv) * inv;
                C02 = (C02 - Sx*Sz*inv) * inv;
                C11 = (C11 - Sy*Sy*inv) * inv;
                C12 = (C12 - Sy*Sz*inv) * inv;
                C22 = (C22 - Sz*Sz*inv) * inv;
                float l1, l2, l3;
                sym3_eigenvalues(C00, C01, C02, C11, C12, C22, l1, l2, l3);
                sym3_eigenvec   (C00, C01, C02, C11, C12, C22, l1, nx, ny, nz);
                if (stddev_out) stddev_out[ipartQ] = sqrtf(l1 > 0.f ? l1 : 0.f);
                if (dirQarr) { // orient against the beam (n.dir < 0)
                    float nd = nx*(float)dQ[0]+ny*(float)dQ[1]+nz*(float)dQ[2];
                    if (nd > 0.f) { nx=-nx; ny=-ny; nz=-nz; }
                }
            } else {
                nx = 0.f; ny = 0.f; nz = 1.f;
                if (stddev_out) stddev_out[ipartQ] = 0.f;
            }
            normals_out[ipartQ * 3 + 0] = nx;
            normals_out[ipartQ * 3 + 1] = ny;
            normals_out[ipartQ * 3 + 2] = nz;
        }
        __syncthreads();
    }
}

template<int dim, typename tvec>
std::string KnnLeaf2LeafNormalsRadius(
    cudaStream_t stream,
    const int* ilist_spl, const int* ilist_isrc, const float* ilist_r2,
    const int* splT, const Vec<dim,tvec>* xT,
    const int* splQ, const Vec<dim,tvec>* xQ,
    float* normals_out, float radius, float boxsize, size_t nleaves_query,
    float* stddev_out = nullptr,
    const Vec<dim,tvec>* dirT = nullptr, const Vec<dim,tvec>* dirQ = nullptr, float cos_thresh = -1.f)
{
    int bs = 32, smem = bs * (int)sizeof(PosId<dim,tvec>);
    ConstInteractionList il = {ilist_spl, ilist_isrc, ilist_r2};
    RadiusNormalsKernel<dim,tvec><<<(unsigned)nleaves_query, bs, smem, stream>>>(
        il, splT, xT, splQ, xQ, normals_out, radius * radius, boxsize, stddev_out, dirT, dirQ, cos_thresh);
    return {};
}

/* ===========================================================================
   Mixed mode: combine radius and kNN.

   For each query point:
     • Collect every neighbour inside the sphere of the given radius.
     • If that set has >= k points  → PCA over the full sphere set
       (variable, possibly large neighbourhood — like radius mode).
     • If it has  < k points        → expand to the exact k nearest neighbours
       (search reaches beyond the radius — like kNN mode).

   Single pass: a kNN heap (k nearest ids) and the sphere covariance are
   accumulated together.  The interaction-list traversal must continue while a
   leaf may contain *either* a sphere neighbour *or* a closer-than-kth kNN
   neighbour, hence the early-exit cutoff is max(r2_limit, kNN max_r2).  The
   block-wide OR is required because the kNN cutoff differs per thread while the
   radius cutoff is uniform.

   Anchor for the König formula = posQ:
     • sphere branch  → |dx| <= radius (no cancellation),
     • kNN branch     → |dx| <= kNN radius (no cancellation).

   Points with fewer than 3 usable neighbours receive the default normal (0,0,1).
   stddev = sqrt(min eigenvalue) = RMS ⊥ distance from the fitted plane (m).
   =========================================================================== */

// Optional per-point PCA shape descriptors, packed as PCA_STATS_STRIDE floats per
// point (only written when the STATS template flag is set; zero cost otherwise):
//   0: eigenvalue_norm_min  = l1/(l1+l2+l3)
//   1: eigenvalue_norm_max  = l3/(l1+l2+l3)
//   2: pca_diameter         = sqrt(12*(l1+l2+l3))
//   3: point_count          = neighbours used in the PCA
//   4: shape_id             = 0 invalid / 1 planar / 2 linear / 3 volumetric
//   5: angle_of_incidence   = acos(|n.beam|) in deg (0 if no beam direction)
static constexpr int PCA_STATS_STRIDE   = 6;

template<int kmax, int dim, typename tvec, bool STATS>
__global__ void MixedNormalsKernel(
    ConstInteractionList ilist,
    const int*           splT,
    const Vec<dim,tvec>* xT,
    const int*           splQ,
    const Vec<dim,tvec>* xQ,
    float*               normals_out,
    int k, float r2_limit, float boxsize,
    float*               stddev_out,
    const Vec<dim,tvec>* dirT,       //!< beam directions (tree order), null = no direction handling
    const Vec<dim,tvec>* dirQarr,    //!< beam directions (query order); == dirT for self-mode
    float                cos_thresh, //!< neighbour kept only if dot(dirQ,dirN) >= this
    float*               stats_out = nullptr  //!< PCA_STATS_STRIDE floats/point, used iff STATS
) {
    int ileafQ  = blockIdx.x;
    int iqstart = splQ[ileafQ], iqend = splQ[ileafQ + 1];

    extern __shared__ char shared_mem[];
    PosId<dim, tvec>* particles = reinterpret_cast<PosId<dim, tvec>*>(shared_mem);

    for (int qoff = iqstart; qoff < iqend; qoff += blockDim.x) {
        int ipartQ = min(qoff + (int)threadIdx.x, iqend - 1);
        Vec<dim,tvec> posQ = xQ[ipartQ];
        Vec<dim,tvec> dQ;                       // query beam direction (only used if dirQarr)
        if (dirQarr) dQ = dirQarr[ipartQ];
        bool valid = (qoff + (int)threadIdx.x < iqend);

        // kNN heap (used only when sphere has < k points) ...
        SortedNearestK<kmax, tvec> nearestK(CUDART_INF_F, -1);
        // ... and sphere covariance (König, anchor = posQ), accumulated together.
        float Sx=0, Sy=0, Sz=0;
        float C00=0, C01=0, C02=0, C11=0, C12=0, C22=0;
        int cnt_r = 0;

        PrefetchList2<int,float> pf(ilist.isrc, ilist.rad2,
                                    ilist.spl[ileafQ], ilist.spl[ileafQ + 1]);
        while (!pf.finished()) {
            Pair<int,float> iv = pf.next();
            int   ileafT = iv.first;
            float r2T    = iv.second;
            // Continue while a leaf may hold a sphere neighbour OR a closer-than-kth
            // kNN neighbour. Block-wide OR: kNN cutoff is per-thread, radius is uniform.
            float cutoff = fmaxf(r2_limit, nearestK.max_r2());
            bool any = syncthreads_or(r2T <= cutoff * (1.f + 1e-6f));
            if (!any) break;

            int is = splT[ileafT], ie = splT[ileafT + 1];
            for (int ioff = is; ioff < ie; ioff += blockDim.x) {
                int nload = min((int)blockDim.x, ie - ioff);
                for (int i = threadIdx.x; i < nload; i += blockDim.x)
                    particles[i] = {xT[ioff + i], ioff + i};
                __syncthreads();
                for (int j = 0; j < nload; j++) {
                    Vec<dim,tvec> p = particles[j].pos;
                    int id = particles[j].id;
                    // direction-aware normals gather UNFILTERED here; front/back faces
                    // are separated AFTER the PCA via the sign of n.dir (adaptive
                    // single-pass, see below) — cheaper than always running two passes.
                    tvec r2 = distance_squared<dim,tvec>(p, posQ, boxsize);
                    nearestK.consider(r2, id);
                    if ((float)r2 <= r2_limit) {
                        float dx = (float)p[0] - (float)posQ[0];
                        float dy = (float)p[1] - (float)posQ[1];
                        float dz = (float)p[2] - (float)posQ[2];
                        Sx += dx; Sy += dy; Sz += dz;
                        C00 += dx*dx; C01 += dx*dy; C02 += dx*dz;
                                      C11 += dy*dy; C12 += dy*dz;
                                                    C22 += dz*dz;
                        cnt_r++;
                    }
                }
                __syncthreads();
            }
        }

        if (valid) {
            float nx, ny, nz, l1 = 0.f, l2 = 0.f, l3 = 0.f;
            bool ok = false;
            int nUsed = 0;
            if (cnt_r >= k && cnt_r >= 3) {
                // Sphere has >= k points → PCA over the full sphere neighbourhood.
                float inv = 1.f / (float)cnt_r;
                float a00=(C00-Sx*Sx*inv)*inv, a01=(C01-Sx*Sy*inv)*inv, a02=(C02-Sx*Sz*inv)*inv;
                float a11=(C11-Sy*Sy*inv)*inv, a12=(C12-Sy*Sz*inv)*inv, a22=(C22-Sz*Sz*inv)*inv;
                sym3_eigenvalues(a00,a01,a02,a11,a12,a22, l1,l2,l3);
                sym3_eigenvec   (a00,a01,a02,a11,a12,a22, l1, nx,ny,nz);
                ok = true; nUsed = cnt_r;
            } else {
                // Fewer than k inside the sphere → expand to the k nearest neighbours.
                float ax=(float)posQ[0], ay=(float)posQ[1], az=(float)posQ[2];
                float kSx=0,kSy=0,kSz=0;
                float k00=0,k01=0,k02=0,k11=0,k12=0,k22=0;
                int cnt = 0;
                for (int j = 0; j < k; j++) {
                    int id = nearestK.ids[j];
                    if (id < 0) break;
                    Vec<dim,tvec> p = xT[id];
                    float dx=(float)p[0]-ax, dy=(float)p[1]-ay, dz=(float)p[2]-az;
                    kSx+=dx; kSy+=dy; kSz+=dz;
                    k00+=dx*dx; k01+=dx*dy; k02+=dx*dz;
                                k11+=dy*dy; k12+=dy*dz;
                                            k22+=dz*dz;
                    cnt++;
                }
                if (cnt >= 3) {
                    float inv = 1.f / (float)cnt;
                    float a00=(k00-kSx*kSx*inv)*inv, a01=(k01-kSx*kSy*inv)*inv, a02=(k02-kSx*kSz*inv)*inv;
                    float a11=(k11-kSy*kSy*inv)*inv, a12=(k12-kSy*kSz*inv)*inv, a22=(k22-kSz*kSz*inv)*inv;
                    sym3_eigenvalues(a00,a01,a02,a11,a12,a22, l1,l2,l3);
                    sym3_eigenvec   (a00,a01,a02,a11,a12,a22, l1, nx,ny,nz);
                    ok = true; nUsed = cnt;
                }
            }
            if (!ok) { nx = 0.f; ny = 0.f; nz = 1.f; l1 = 0.f; }

            // Snapshot the consistent primary eigenvalue triple for the PCA statistics
            // (the direction re-fit below overwrites l1 but not l2,l3; using the primary
            // triple keeps shape/eigenvalue_norm/diameter consistent).
            float sl1 = l1, sl2 = l2, sl3 = l3;

            // orient the normal against the beam (n.dir < 0, i.e. toward the
            // scanner) so front/back faces get OPPOSITE normals. Pure sign flip,
            // valid even at grazing incidence (up to ~85 deg) where |n.dir| is small.
            if (dirT && ok) {
                float nd = nx*(float)dQ[0] + ny*(float)dQ[1] + nz*(float)dQ[2];
                if (nd > 0.f) { nx = -nx; ny = -ny; nz = -nz; }   // orient against beam

                // ADAPTIVE separation: with n oriented against the query's beam, a
                // SAME-face neighbour has n.dir < 0, an OPPOSITE-face one n.dir > 0
                // (their beams hit opposite sides of the plane — true at any incidence).
                // 99% of neighbourhoods are single-face (all same sign) -> done. Only a
                // mixed one re-runs the PCA over the same-side subset (the k heap
                // neighbours already in hand -> no second tree traversal).
                const float T = 0.1f;   // opposite-face margin (covers incidence up to ~84 deg)
                bool mixed = false;
                for (int j = 0; j < k; j++) {
                    int id = nearestK.ids[j]; if (id < 0) break;
                    Vec<dim,tvec> dn = dirT[id];
                    if (nx*(float)dn[0]+ny*(float)dn[1]+nz*(float)dn[2] > T) { mixed = true; break; }
                }
                if (mixed) {
                    float ax=(float)posQ[0], ay=(float)posQ[1], az=(float)posQ[2];
                    float sx=0,sy=0,sz=0,m00=0,m01=0,m02=0,m11=0,m12=0,m22=0; int cnt2=0;
                    for (int j = 0; j < k; j++) {
                        int id = nearestK.ids[j]; if (id < 0) break;
                        Vec<dim,tvec> dn = dirT[id];
                        if (nx*(float)dn[0]+ny*(float)dn[1]+nz*(float)dn[2] > T) continue; // drop opposite face
                        Vec<dim,tvec> p = xT[id];
                        float dx=(float)p[0]-ax, dy=(float)p[1]-ay, dz=(float)p[2]-az;
                        sx+=dx; sy+=dy; sz+=dz;
                        m00+=dx*dx; m01+=dx*dy; m02+=dx*dz; m11+=dy*dy; m12+=dy*dz; m22+=dz*dz;
                        cnt2++;
                    }
                    if (cnt2 >= 3) {
                        float inv=1.f/(float)cnt2;
                        float a00=(m00-sx*sx*inv)*inv, a01=(m01-sx*sy*inv)*inv, a02=(m02-sx*sz*inv)*inv;
                        float a11=(m11-sy*sy*inv)*inv, a12=(m12-sy*sz*inv)*inv, a22=(m22-sz*sz*inv)*inv;
                        float e2,e3; sym3_eigenvalues(a00,a01,a02,a11,a12,a22, l1,e2,e3);
                        sym3_eigenvec(a00,a01,a02,a11,a12,a22, l1, nx,ny,nz);
                        float nd2 = nx*(float)dQ[0]+ny*(float)dQ[1]+nz*(float)dQ[2];
                        if (nd2 > 0.f) { nx=-nx; ny=-ny; nz=-nz; }
                    }
                }
            }
            normals_out[ipartQ * 3 + 0] = nx;
            normals_out[ipartQ * 3 + 1] = ny;
            normals_out[ipartQ * 3 + 2] = nz;
            if (stddev_out) stddev_out[ipartQ] = sqrtf(l1 > 0.f ? l1 : 0.f);
            if constexpr (STATS) {
                float* s = stats_out + (size_t)ipartQ * PCA_STATS_STRIDE;
                if (ok) {
                    const float sum = sl1 + sl2 + sl3;
                    const float inv = sum > 0.f ? 1.f / sum : 0.f;
                    float emin = sl1 * inv; emin = emin < 0.f ? 0.f : (emin > 1.f ? 1.f : emin);
                    float emax = sl3 * inv; emax = emax < 0.f ? 0.f : (emax > 1.f ? 1.f : emax);
                    float diam = sqrtf(12.f * (sum > 0.f ? sum : 0.f)); if (diam > 1000.f) diam = 1000.f;
                    const float c = 0.0625f;  // 0.25^2 shape threshold (matches rdbnormals)
                    float shape = (sl1 <= sl2 * c) ? 1.f : (sl2 <= sl3 * c ? 2.f : 3.f);
                    float aoi = 0.f;
                    if (dirT) {
                        float nd = nx*(float)dQ[0] + ny*(float)dQ[1] + nz*(float)dQ[2];
                        nd = fabsf(nd); if (nd > 1.f) nd = 1.f;
                        aoi = acosf(nd) * (180.f / 3.14159265f); if (aoi > 90.f) aoi = 90.f;
                    }
                    s[0]=emin; s[1]=emax; s[2]=diam; s[3]=(float)nUsed; s[4]=shape; s[5]=aoi;
                } else {
                    s[0]=0.f; s[1]=0.f; s[2]=0.f; s[3]=0.f; s[4]=0.f; s[5]=0.f;
                }
            }
        }
        __syncthreads();
    }
}

template<int dim, typename tvec>
std::string KnnLeaf2LeafNormalsMixed(
    cudaStream_t stream,
    const int* ilist_spl, const int* ilist_isrc, const float* ilist_r2,
    const int* splT, const Vec<dim,tvec>* xT,
    const int* splQ, const Vec<dim,tvec>* xQ,
    float* normals_out, int k, float radius, float boxsize, size_t nleaves_query,
    float* stddev_out = nullptr,
    const Vec<dim,tvec>* dirT = nullptr,   // beam directions (tree order); null = disabled
    const Vec<dim,tvec>* dirQ = nullptr,   // beam directions (query order); == dirT for self-mode
    float cos_thresh = -1.f,
    float* stats_out = nullptr)            // PCA_STATS_STRIDE floats/point; null = no statistics
{
    if (k > 32) return "KnnLeaf2LeafNormalsMixed: k > 32 not supported";
    int bs = 32, smem = bs * (int)sizeof(PosId<dim,tvec>);
    ConstInteractionList il = {ilist_spl, ilist_isrc, ilist_r2};
    unsigned ng = (unsigned)nleaves_query;
    float r2_limit = radius * radius;
    #define MIXED_LAUNCH(KM, ST) MixedNormalsKernel<KM,dim,tvec,ST><<<ng,bs,smem,stream>>>( \
        il,splT,xT,splQ,xQ,normals_out,k,r2_limit,boxsize,stddev_out,dirT,dirQ,cos_thresh,stats_out)
    #define MIXED_DISPATCH_K(ST) do { \
        if      (k <= 8)  MIXED_LAUNCH( 8, ST); \
        else if (k <= 16) MIXED_LAUNCH(16, ST); \
        else              MIXED_LAUNCH(32, ST); } while (0)
    if (stats_out != nullptr) MIXED_DISPATCH_K(true);
    else                      MIXED_DISPATCH_K(false);
    #undef MIXED_DISPATCH_K
    #undef MIXED_LAUNCH
    return {};
}

/* ===========================================================================
   Cross-cloud normals: tree ≠ query cloud.
   kNN search in T (tree cloud), PCA over k tree neighbours.
   Always outputs stddev and max_dist (distance to k-th nearest neighbour).
   include_query: if true, query point itself is added to PCA (dx=0 → cnt++).
   =========================================================================== */

template<int kmax, int dim, typename tvec>
__global__ void KnnLeaf2LeafNormalsKernelCross(
    ConstInteractionList ilist,
    const int*           splT,
    const Vec<dim,tvec>* xT,
    const int*           splQ,
    const Vec<dim,tvec>* xQ,
    float*               normals_out,
    float*               stddev_out,
    float*               maxdist_out,
    int k, float boxsize,
    bool include_query
) {
    int ileafQ  = blockIdx.x;
    int iqstart = splQ[ileafQ], iqend = splQ[ileafQ + 1];

    extern __shared__ char shared_mem[];
    PosId<dim, tvec>* particles = reinterpret_cast<PosId<dim, tvec>*>(shared_mem);

    for (int qoff = iqstart; qoff < iqend; qoff += blockDim.x) {
        int ipartQ = min(qoff + (int)threadIdx.x, iqend - 1);
        Vec<dim,tvec> posQ = xQ[ipartQ];

        SortedNearestK<kmax, tvec> nearestK(CUDART_INF_F, -1);

        PrefetchList2<int,float> pf(ilist.isrc, ilist.rad2,
                                    ilist.spl[ileafQ], ilist.spl[ileafQ + 1]);
        while (!pf.finished()) {
            Pair<int,float> iv = pf.next();
            int   ileafT = iv.first;
            float r2T    = iv.second;
            bool any = syncthreads_or(r2T <= nearestK.max_r2() * (1.f + 1e-6f));
            if (!any) break;

            int is = splT[ileafT], ie = splT[ileafT + 1];
            for (int ioff = is; ioff < ie; ioff += blockDim.x) {
                int nload = min((int)blockDim.x, ie - ioff);
                for (int i = threadIdx.x; i < nload; i += blockDim.x)
                    particles[i] = {xT[ioff + i], ioff + i};
                __syncthreads();
                for (int j = 0; j < nload; j++) {
                    tvec r2 = distance_squared<dim,tvec>(particles[j].pos, posQ, boxsize);
                    nearestK.consider(r2, particles[j].id);
                }
                __syncthreads();
            }
        }

        // Re-read T neighbours + single-pass König PCA + max_dist.
        // Anchor = posQ: |dx| ≤ kNN-radius, no catastrophic cancellation.
        if (qoff + (int)threadIdx.x < iqend) {
            float ax = (float)posQ[0], ay = (float)posQ[1], az = (float)posQ[2];
            float Sx=0, Sy=0, Sz=0;
            float C00=0,C01=0,C02=0,C11=0,C12=0,C22=0;
            float max_r2 = 0.f;
            // If include_query: count posQ itself (contributes dx=0, shifts centroid by -S/cnt)
            int cnt = include_query ? 1 : 0;
            for (int j = 0; j < k; j++) {
                int id = nearestK.ids[j];
                if (id < 0) break;
                Vec<dim,tvec> p = xT[id];
                float dx = (float)p[0]-ax, dy = (float)p[1]-ay, dz = (float)p[2]-az;
                float r2j = dx*dx + dy*dy + dz*dz;
                if (r2j > max_r2) max_r2 = r2j;
                Sx += dx; Sy += dy; Sz += dz;
                C00 += dx*dx; C01 += dx*dy; C02 += dx*dz;
                              C11 += dy*dy; C12 += dy*dz;
                                            C22 += dz*dz;
                cnt++;
            }
            float nx, ny, nz;
            if (cnt >= 3) {
                float inv = 1.f / (float)cnt;
                C00 = (C00 - Sx*Sx*inv) * inv;
                C01 = (C01 - Sx*Sy*inv) * inv;
                C02 = (C02 - Sx*Sz*inv) * inv;
                C11 = (C11 - Sy*Sy*inv) * inv;
                C12 = (C12 - Sy*Sz*inv) * inv;
                C22 = (C22 - Sz*Sz*inv) * inv;
                float l1, l2, l3;
                sym3_eigenvalues(C00, C01, C02, C11, C12, C22, l1, l2, l3);
                sym3_eigenvec   (C00, C01, C02, C11, C12, C22, l1, nx, ny, nz);
                stddev_out[ipartQ] = sqrtf(l1 > 0.f ? l1 : 0.f);
            } else {
                nx = 0.f; ny = 0.f; nz = 1.f;
                stddev_out[ipartQ] = 0.f;
            }
            normals_out[ipartQ * 3 + 0] = nx;
            normals_out[ipartQ * 3 + 1] = ny;
            normals_out[ipartQ * 3 + 2] = nz;
            maxdist_out[ipartQ] = sqrtf(max_r2);
        }
        __syncthreads();
    }
}

template<int dim, typename tvec>
std::string KnnLeaf2LeafNormalsCross(
    cudaStream_t stream,
    const int* ilist_spl, const int* ilist_isrc, const float* ilist_r2,
    const int* splT, const Vec<dim,tvec>* xT,
    const int* splQ, const Vec<dim,tvec>* xQ,
    float* normals_out, float* stddev_out, float* maxdist_out,
    int k, float boxsize, size_t nleaves_query,
    bool include_query)
{
    if (k > 32) return "KnnLeaf2LeafNormalsCross: k > 32 not supported";
    int bs = 32, smem = bs * (int)sizeof(PosId<dim,tvec>);
    ConstInteractionList il = {ilist_spl, ilist_isrc, ilist_r2};
    unsigned ng = (unsigned)nleaves_query;
    if      (k <= 8)  KnnLeaf2LeafNormalsKernelCross< 8,dim,tvec><<<ng,bs,smem,stream>>>(il,splT,xT,splQ,xQ,normals_out,stddev_out,maxdist_out,k,boxsize,include_query);
    else if (k <= 16) KnnLeaf2LeafNormalsKernelCross<16,dim,tvec><<<ng,bs,smem,stream>>>(il,splT,xT,splQ,xQ,normals_out,stddev_out,maxdist_out,k,boxsize,include_query);
    else              KnnLeaf2LeafNormalsKernelCross<32,dim,tvec><<<ng,bs,smem,stream>>>(il,splT,xT,splQ,xQ,normals_out,stddev_out,maxdist_out,k,boxsize,include_query);
    return {};
}
