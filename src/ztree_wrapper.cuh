#pragma once

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <stdexcept>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <cfloat>
#include <algorithm>

// Per-build diagnostics ("[ZTreeGPU] ...") are printed only when the environment
// variable ZTREE_VERBOSE is set. Keeps the default output clean for callers.
static inline bool ztree_verbose() {
    static const bool v = (std::getenv("ZTREE_VERBOSE") != nullptr);
    return v;
}

#include "ztree_cuda/common/data.cuh"
#include "ztree_cuda/common/math.cuh"
#include "ztree_cuda/sort.cuh"
#include "ztree_cuda/tree.cuh"
// Windows SDK dlgs.h defines rad2 as 0x0421 (radio-button-2 dialog control ID),
// which collides with the InteractionList::rad2 field in knn.cuh.
#ifdef rad2
#  undef rad2
#endif
#include "ztree_cuda/knn.cuh"
#include "pca_normals.cuh"
#include "pca_normals_fused.cuh"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            throw std::runtime_error(std::string("CUDA error at " __FILE__ ":") \
                + std::to_string(__LINE__) + " - "                              \
                + cudaGetErrorString(_e));                                       \
        }                                                                       \
    } while (0)

/* --------------------------------------------------------------------------- */
/*  Small helper kernels                                                        */
/* --------------------------------------------------------------------------- */

__global__ void FillArange(int32_t* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = i;
}

__global__ void FillZeroFloat(float* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = 0.f;
}

__global__ void FillFloat(float* out, int N, float val) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = val;
}

// Sample S pairs of adjacent Morton-sorted points and output their distances.
// Pairs are spread across the full array via stride = N/S.
// Adjacent Morton points are almost always within the same leaf → true local spacing.
__global__ void SampleSpacingsKernel(
    const Vec<3,float>* pos, int N, int stride, float* dists_out, int S)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S) return;
    int idx = (long long)i * stride;
    if (idx + 1 >= N) { dists_out[i] = 0.f; return; }
    float dx = pos[idx][0] - pos[idx+1][0];
    float dy = pos[idx][1] - pos[idx+1][1];
    float dz = pos[idx][2] - pos[idx+1][2];
    dists_out[i] = sqrtf(dx*dx + dy*dy + dz*dz);
}

// Pack group center+half_ext into Node<3,float> using a conservative level so that
// LvlToHalfExt(level) >= actual half_ext in all dimensions.
// LvlToHalfExt<3,float>(olvl*3)[i] = 2^(olvl-1)  (symmetric, omod=0)
// => olvl = ceil(log2(emax) + 1),  level = olvl * 3
__global__ void BuildGroupNodes(
    const Vec<3,float>* centers,
    const Vec<3,float>* half_exts,
    Node<3,float>*      nodes_out,
    int n
) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n) return;
    nodes_out[g].center = centers[g];
    float emax = fmaxf(fmaxf(half_exts[g][0], half_exts[g][1]), half_exts[g][2]);
    if (emax <= 0.f) emax = 1e-30f;
    int olvl = (int)ceilf(log2f(emax) + 1.0f);
    nodes_out[g].level = olvl * 3;
}

// Scatter knn indices from Morton order back to original input order
__global__ void ScatterKnnIds(
    const int32_t* knn_sorted,   // (N, k) in Morton order, indices are Morton-space
    const int32_t* morton_order, // morton_order[i] = original index of sorted particle i
    int32_t* knn_out,            // (N, k) in original order, indices are original space
    int N, int k
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int orig_i = morton_order[i];
    for (int j = 0; j < k; ++j) {
        int morton_nb = knn_sorted[i * k + j];
        knn_out[orig_i * k + j] = (morton_nb >= 0) ? morton_order[morton_nb] : -1;
    }
}

// Build a dense all-to-all interaction list for nnodes nodes
__global__ void BuildDenseIlist(
    int32_t* ispl,   // nnodes+1
    int32_t* isrc,   // nnodes*nnodes
    float*   r2,     // nnodes*nnodes
    int nnodes
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= nnodes) ispl[i] = i * nnodes;
    int total = nnodes * nnodes;
    if (i < total) {
        isrc[i] = i % nnodes;
        r2[i]   = 0.f;
    }
}

// Dense cross-cloud interaction list: for each Q leaf, all n_t T leaves.
__global__ void BuildCrossDenseIlist(
    int32_t* ispl, int32_t* isrc, float* r2,
    int n_q, int n_t
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n_q) ispl[i] = i * n_t;
    int total = n_q * n_t;
    if (i < total) {
        isrc[i] = i % n_t;
        r2[i]   = 0.f;
    }
}

// Compute bounding box for each group of consecutive leaf nodes.
// One thread per group; iterates over G leaves serially.
__global__ void ComputeGroupBBoxes(
    const Node<3,float>* leaf_nodes,
    const int32_t*       parent_spl,
    Vec<3,float>*        group_centers,
    Vec<3,float>*        group_half_exts,
    int ngroups
) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= ngroups) return;

    int ls = parent_spl[g], le = parent_spl[g + 1];

    float lo0 =  FLT_MAX, lo1 =  FLT_MAX, lo2 =  FLT_MAX;
    float hi0 = -FLT_MAX, hi1 = -FLT_MAX, hi2 = -FLT_MAX;

    for (int i = ls; i < le; i++) {
        Vec<3,float> c   = leaf_nodes[i].center;
        Vec<3,float> ext = LvlToHalfExt<3,float>((int)leaf_nodes[i].level);
        float l0 = c[0] - ext[0], h0 = c[0] + ext[0];
        float l1 = c[1] - ext[1], h1 = c[1] + ext[1];
        float l2 = c[2] - ext[2], h2 = c[2] + ext[2];
        lo0 = fminf(lo0, l0); hi0 = fmaxf(hi0, h0);
        lo1 = fminf(lo1, l1); hi1 = fmaxf(hi1, h1);
        lo2 = fminf(lo2, l2); hi2 = fmaxf(hi2, h2);
    }

    group_centers[g][0]   = 0.5f * (lo0 + hi0);
    group_centers[g][1]   = 0.5f * (lo1 + hi1);
    group_centers[g][2]   = 0.5f * (lo2 + hi2);
    group_half_exts[g][0] = 0.5f * (hi0 - lo0);
    group_half_exts[g][1] = 0.5f * (hi1 - lo1);
    group_half_exts[g][2] = 0.5f * (hi2 - lo2);
}

// Build group interaction list with mindist2 values (replaces BuildDenseIlist for groups).
// isrc[i*ngroups + j] = j,  r2[i*ngroups + j] = mindist2(bbox_i, bbox_j).
__global__ void BuildGroupIlistWithDists(
    const Vec<3,float>* group_centers,
    const Vec<3,float>* group_half_exts,
    int32_t* ispl,
    int32_t* isrc,
    float*   r2,
    int ngroups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    int total = ngroups * ngroups;
    if (idx <= ngroups) ispl[idx] = idx * ngroups;
    if (idx < total) {
        int gi = idx / ngroups;
        int gj = idx % ngroups;
        isrc[idx] = gj;

        Vec<3,float> ci = group_centers[gi], cj = group_centers[gj];
        Vec<3,float> ei = group_half_exts[gi], ej = group_half_exts[gj];
        Vec<3,float> ext_sum;
        ext_sum[0] = ei[0] + ej[0];
        ext_sum[1] = ei[1] + ej[1];
        ext_sum[2] = ei[2] + ej[2];

        r2[idx] = mindist2<3,float>(ci, cj, ext_sum, 0.f);
    }
}

// Cross-cloud group interaction list: for each Q group qi, all T groups with mindist2.
// isrc[qi*n_t + tj] = tj,  r2[qi*n_t + tj] = mindist2(Q_bbox_qi, T_bbox_tj).
__global__ void BuildCrossGroupIlistWithDists(
    const Vec<3,float>* q_centers,
    const Vec<3,float>* q_half_exts,
    const Vec<3,float>* t_centers,
    const Vec<3,float>* t_half_exts,
    int32_t* ispl,
    int32_t* isrc,
    float*   r2,
    int n_q, int n_t
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_q * n_t;
    if (idx <= n_q) ispl[idx] = idx * n_t;
    if (idx < total) {
        int qi = idx / n_t;
        int tj = idx % n_t;
        isrc[idx] = tj;
        Vec<3,float> cq = q_centers[qi], ct = t_centers[tj];
        Vec<3,float> eq = q_half_exts[qi], et = t_half_exts[tj];
        Vec<3,float> ext_sum;
        ext_sum[0] = eq[0] + et[0];
        ext_sum[1] = eq[1] + et[1];
        ext_sum[2] = eq[2] + et[2];
        r2[idx] = mindist2<3,float>(cq, ct, ext_sum, 0.f);
    }
}

// Cross-cloud CountInsert: builds Q_fine → T_fine interaction list.
// Uses separate Q and T parent splitters (unlike the same-cloud KnnNode2NodeCountInsert).
// par_ilist: for each Q parent group, which T parent groups interact.
// q_parent_spl: Q parent → Q fine node range.
// t_parent_spl: T parent → T fine node range.
// q_nodes: Q fine node geometry (for bbox of destination nodes).
// t_nodes: T fine node geometry (the source nodes to test against).
// node_rmax2: per-Q-fine-node rmax² (indexed by Q fine node index).
// Output: for each Q fine node, list of T fine node indices within rmax.
template<int pass, int dim, typename tvec>
__global__ void KnnNode2NodeCountInsertCross(
    ConstInteractionList par_ilist,
    const int* q_parent_spl,
    const int* t_parent_spl,
    const Node<dim,tvec>* q_nodes,
    const Node<dim,tvec>* t_nodes,
    const float* node_rmax2,
    int* node_icount,
    InteractionList node_ilist,
    int nmax,
    float boxsize
) {
    extern __shared__ unsigned char smem[];

    int parentQ = blockIdx.x;
    int inodeQ_start = q_parent_spl[parentQ], inodeQ_end = q_parent_spl[parentQ + 1];

    for (int iqoff = inodeQ_start; iqoff < inodeQ_end; iqoff += blockDim.x) {
        int inodeQ = min(iqoff + threadIdx.x, inodeQ_end - 1);
        Node<dim,tvec> nodeQ    = q_nodes[inodeQ];
        Vec<dim,tvec>  xQ       = nodeQ.center;
        Vec<dim,tvec>  extQ     = LvlToHalfExt<dim,tvec>((int)nodeQ.level);
        float          rmaxQ2   = node_rmax2[inodeQ];
        int            out_offset = node_ilist.spl[inodeQ];
        int            ncount   = 0;

        PrefetchList2<int,float> pf_ilist(
            par_ilist.isrc, par_ilist.rad2,
            par_ilist.spl[parentQ], par_ilist.spl[parentQ + 1]
        );
        while (!pf_ilist.finished()) {
            Pair<int,float> interaction = pf_ilist.next();
            int   parentT = interaction.first;
            float r2T     = interaction.second;

            bool any_accept = syncthreads_or(r2T <= rmaxQ2);
            if (!any_accept) break;

            int inodeT_start = t_parent_spl[parentT], inodeT_end = t_parent_spl[parentT + 1];

            Vec<dim,tvec>* xT   = reinterpret_cast<Vec<dim,tvec>*>(smem);
            Vec<dim,tvec>* extT = reinterpret_cast<Vec<dim,tvec>*>(xT + blockDim.x);

            for (int itoff = inodeT_start; itoff < inodeT_end; itoff += blockDim.x) {
                int ilT = itoff + threadIdx.x;
                if (ilT < inodeT_end) {
                    Node<dim,tvec> nodeT = t_nodes[ilT];
                    xT[threadIdx.x]   = nodeT.center;
                    extT[threadIdx.x] = LvlToHalfExt<dim,tvec>((int)nodeT.level);
                }
                __syncthreads();
                int nT = min(inodeT_end - itoff, (int)blockDim.x);
                for (int j = 0; j < nT; j++) {
                    float r2 = (float)mindist2<dim,tvec>(xT[j], xQ, extQ + extT[j], boxsize);
                    if ((iqoff + (int)threadIdx.x < inodeQ_end) && (r2 <= rmaxQ2)) {
                        if (pass == 1) {
                            int offset = out_offset + ncount;
                            if (offset >= nmax) break;
                            if (r2 == 0.f)
                                r2 = 1e-10f * (float)maxdist2<dim,tvec>(
                                    xT[j], xQ, extQ + extT[j], boxsize);
                            node_ilist.rad2[offset] = r2;
                            node_ilist.isrc[offset] = itoff + j;  // T fine node index
                        }
                        ncount++;
                    }
                }
                __syncthreads();
            }
        }
        if ((pass == 0) && (iqoff + (int)threadIdx.x < inodeQ_end))
            node_icount[inodeQ] = ncount;
    }
}

// Compute npart[i] = ispl[i+1] - ispl[i]
__global__ void ComputeNpart(const int32_t* ispl, int32_t* npart, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) npart[i] = ispl[i + 1] - ispl[i];
}

// Build Node<3,float> array from separate center+level arrays
__global__ void BuildNodes(
    const Vec<3,float>* centers,
    const int32_t*      levels,
    Node<3,float>*      nodes,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        nodes[i].center = centers[i];
        nodes[i].level  = levels[i];
    }
}

__global__ void GatherLeafPos(const Vec<3,float>* pos, const int32_t* idx,
                               Vec<3,float>* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = pos[idx[i]];
}

__global__ void GatherFromIspl(const int32_t* ispl, const int32_t* idx,
                                int32_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = ispl[idx[i]];
}

__global__ void ScatterNormals(
    const float*   normals_sorted,
    const int32_t* morton_order,
    float*         normals_out,
    int            N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int orig = morton_order[i];
    normals_out[orig*3+0] = normals_sorted[i*3+0];
    normals_out[orig*3+1] = normals_sorted[i*3+1];
    normals_out[orig*3+2] = normals_sorted[i*3+2];
}

// Scatter S floats/point from Morton order back to original input order.
__global__ void ScatterFloatsK(
    const float*   in_sorted,
    const int32_t* morton_order,
    float*         out_orig,
    int            N,
    int            S
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int orig = morton_order[i];
    for (int c = 0; c < S; ++c) out_orig[(size_t)orig*S + c] = in_sorted[(size_t)i*S + c];
}

__global__ void ScatterStddev(
    const float*   stddev_sorted,
    const int32_t* morton_order,
    float*         stddev_out,
    int            N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    stddev_out[morton_order[i]] = stddev_sorted[i];
}

// Orient each normal against the beam direction (n·dir < 0, i.e. toward the
// scanner). Used as the final step of the two-pass direction-aware path, where the
// pass-2 kernel oriented by the tentative normal instead. Both arrays in the same
// (morton) order. Pure sign flip — valid even at grazing incidence.
__global__ void OrientNormalsAgainst(float* normals, const Vec<3,float>* dir, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float d = normals[3*i+0]*(float)dir[i][0]
            + normals[3*i+1]*(float)dir[i][1]
            + normals[3*i+2]*(float)dir[i][2];
    if (d > 0.f) { normals[3*i+0]=-normals[3*i+0]; normals[3*i+1]=-normals[3*i+1]; normals[3*i+2]=-normals[3*i+2]; }
}

/* --------------------------------------------------------------------------- */
/*  ZTreeGPU                                                                    */
/* --------------------------------------------------------------------------- */

class ZTreeGPU {
public:
    static constexpr int LEAF_SIZE = 32;

    ZTreeGPU()  = default;
    ~ZTreeGPU() { free_all(); }

    // Build the Z-tree from N points given as flat float array (x0,y0,z0,...).
    void build(const float* pos_xyz, int N);

    // k-NN on GPU, results stay on device (Morton-sorted space).
    // knn_morton_d: (N, k) int32 — caller must allocate.
    void knn_search_morton(int k, int32_t* knn_morton_d, float* knn_rad_d = nullptr);

    // k-NN with results back on host, remapped to original input order.
    void knn_search(int k, int32_t* knn_idx_out, float* knn_rad_out = nullptr);

    // Fused kNN + PCA normals (no kNN index storage).
    // normals_d: (N, 3) float on GPU, Morton order.  k must be <= 32.
    // use_v2=true: standard heap + position re-read (lower register pressure).
    // use_v2=false: position-heap (single pass, higher register pressure).
    // Optional timing outputs: ilist_ms = interaction list build time, leaf_ms = leaf kernel time.
    // Optional stddev_d: (N,) float on GPU, Morton order — sqrt(min eigenvalue) per point.
    // Optional knn_ids_dbg_d: (N, k) int32 on GPU, Morton order — debug kNN IDs from fused kernel.
    void compute_normals_morton(int k, float* normals_d, bool use_v2 = true,
                                float* ilist_ms_out = nullptr, float* leaf_ms_out = nullptr,
                                float* stddev_d = nullptr,
                                int32_t* knn_ids_dbg_d = nullptr,
                                const Vec<3,float>* dir_sorted = nullptr,
                                float cos_thresh = -1.f);

    // Fused kNN + PCA normals, result on host in original input order.
    // use_v2=true: standard heap + position re-read (default, lower register pressure).
    // use_v2=false: position-heap (single pass, higher register pressure).
    // Optional stddev_host: (N,) float — sqrt(min eigenvalue) = planarity std-dev.
    void compute_normals(int k, float* normals_host, bool use_v2 = true,
                         float* stddev_host = nullptr,
                         const float* dir_host = nullptr, float cos_thresh = -1.f);

    // Cross-cloud k-NN + PCA: tree = *this (search tree), query = q.
    // For each query point: finds k nearest tree neighbours, computes normal/stddev/max_dist.
    // include_query = true: query point itself is included in PCA (dx=0 → shifts centroid slightly).
    // normals_d / stddev_d / maxdist_d: (N_q,3) / (N_q,) / (N_q,) on GPU, query Morton order.
    void compute_normals_cross_morton(const ZTreeGPU& q, int k,
                                      float* normals_d, float* stddev_d, float* maxdist_d,
                                      bool include_query = false);
    // Same, results on host in original query input order.
    // Output: normals (N_q×3), stddev (N_q), maxdist (N_q) — always all three.
    void compute_normals_cross(const ZTreeGPU& q, int k,
                               float* normals_host, float* stddev_host, float* maxdist_host,
                               bool include_query = false);

    // Fixed-radius sphere neighbourhood normals (no kNN, variable neighbour count).
    // Points with fewer than 3 sphere neighbours receive default normal (0, 0, 1).
    // stddev = sqrt(min eigenvalue of mean covariance) = RMS ⊥ distance from plane (m).
    void compute_normals_radius_morton(float radius, float* normals_d,
                                       float* stddev_d = nullptr,
                                       const Vec<3,float>* dir_sorted = nullptr,
                                       float cos_thresh = -1.f);
    void compute_normals_radius(float radius, float* normals_host,
                                float* stddev_host = nullptr,
                                const float* dir_host = nullptr, float cos_thresh = -1.f);

    // Mixed mode: combine radius and kNN per point.
    //   • >= k points within radius → PCA over the full sphere neighbourhood.
    //   • <  k points within radius → expand to exactly the k nearest neighbours.
    // Points with fewer than 3 usable neighbours receive the default normal (0,0,1).
    void compute_normals_mixed_morton(int k, float radius, float* normals_d,
                                      float* stddev_d = nullptr,
                                      const Vec<3,float>* dir_sorted = nullptr,
                                      float cos_thresh = -1.f,
                                      float* stats_d = nullptr);
    // stats_host (optional): PCA_STATS_STRIDE floats/point in ORIGINAL order
    // (evnorm_min, evnorm_max, pca_diameter, point_count, shape_id, angle_of_incidence).
    void compute_normals_mixed(int k, float radius, float* normals_host,
                               float* stddev_host = nullptr,
                               const float* dir_host = nullptr,
                               float cos_thresh = -1.f,
                               float* stats_host = nullptr);

    //! Upload per-point beam directions (3*N floats in ORIGINAL input order) and
    //! reorder them into the tree's morton order (-> dir_sorted_), so the
    //! direction-aware mixed-normals path can use them. Call after build().
    void upload_directions(const float* dir_host);

    const Vec<3,float>* pos_sorted_d()  const { return pos_sorted_; }
    const Vec<3,float>* dir_sorted_d()  const { return dir_sorted_; } // beam dirs in morton order (null until upload_directions)
    const int32_t*      morton_order_d()const { return morton_order_; }
    int                 num_points()    const { return N_; }
    int                 num_leaves()    const { return nleaves_; }

private:
    int N_       = 0;
    int nleaves_ = 0;

    Vec<3,float>*  pos_sorted_   = nullptr;
    Vec<3,float>*  dir_sorted_   = nullptr; // beam directions in morton order (optional)
    int32_t*       morton_order_ = nullptr;
    int32_t*       ispl_l2p_     = nullptr;
    Node<3,float>* leaf_nodes_   = nullptr;
    int32_t*       leaf_npart_   = nullptr;
    float          dscale_ = 1.f;  // median_spacing × cbrt(3/4π): rmax = safety × dscale_ × cbrt(k)

    void free_all();
    // rmax_override > 0: use this radius directly (radius mode); otherwise estimate from k.
    void build_interaction_list(cudaStream_t stream, int k,
                                int32_t** spl, int32_t** isrc, float** r2,
                                size_t* alloc_size, float rmax_override = 0.f);
    // Cross-cloud 3-level interaction list: for each Q leaf, lists close T leaves.
    // Uses tree's dscale_ for rmax estimation. q = query cloud (Q side).
    void build_cross_interaction_list(const ZTreeGPU& q, cudaStream_t stream, int k,
                                      int32_t** spl, int32_t** isrc, float** r2,
                                      size_t* alloc_size);

    // Two-pass direction-aware driver (see compute_normals* host wrappers).
    //   pass 1: tentative normal per point from a TIGHT beam-direction subset
    //           (cos_thresh_seed) -> guaranteed same face, oriented against the beam.
    //   pass 2: final normals, neighbours filtered by tentative-normal agreement
    //           (cos 0 = same hemisphere) -> opposite faces split even when their
    //           beams differ by far less than 180 deg (oblique double-sided scans).
    //   then orient the final normals against the beam.
    // `pass(normals_morton_d, stddev_morton_d, affinity_sorted, cos)` runs one morton
    // pass with the given per-point affinity array + threshold (requires dir_sorted_).
    template<typename PassFn>
    void two_pass_directional(PassFn pass, float* normals_morton_d,
                              float* stddev_morton_d, float cos_thresh_seed) {
        float* seed_d;
        CUDA_CHECK(cudaMalloc(&seed_d, (size_t)N_ * 3 * sizeof(float)));
        pass(seed_d, nullptr, dir_sorted_, cos_thresh_seed);   // pass 1 (beam, tight)
        // pass 2: the tentative normals (seed_d, 3 floats/pt) ARE the affinity array.
        pass(normals_morton_d, stddev_morton_d,
             reinterpret_cast<const Vec<3,float>*>(seed_d), 0.f);
        OrientNormalsAgainst<<<div_ceil(N_, 256), 256>>>(normals_morton_d, dir_sorted_, N_);
        CUDA_CHECK(cudaFree(seed_d));
    }
};

/* --------------------------------------------------------------------------- */
/*  Implementation                                                              */
/* --------------------------------------------------------------------------- */

inline void ZTreeGPU::free_all() {
    auto safe_free = [](void*& p) { if (p) { cudaFree(p); p = nullptr; } };
    safe_free(reinterpret_cast<void*&>(pos_sorted_));
    safe_free(reinterpret_cast<void*&>(dir_sorted_));
    safe_free(reinterpret_cast<void*&>(morton_order_));
    safe_free(reinterpret_cast<void*&>(ispl_l2p_));
    safe_free(reinterpret_cast<void*&>(leaf_nodes_));
    safe_free(reinterpret_cast<void*&>(leaf_npart_));
    N_ = nleaves_ = 0;
}

inline void ZTreeGPU::build(const float* pos_xyz, int N) {
    free_all();
    N_ = N;

    cudaStream_t stream = nullptr; // default stream

    /* ---- 1. Copy input to GPU as Vec<3,float> ---- */
    Vec<3,float>* pos_in_d;
    CUDA_CHECK(cudaMalloc(&pos_in_d, (size_t)N * sizeof(Vec<3,float>)));
    CUDA_CHECK(cudaMemcpy(pos_in_d, pos_xyz, (size_t)N * sizeof(float) * 3,
                          cudaMemcpyHostToDevice));

    /* ---- 2. Z-sort ---- */
    CUDA_CHECK(cudaMalloc(&pos_sorted_,   (size_t)N * sizeof(Vec<3,float>)));
    CUDA_CHECK(cudaMalloc(&morton_order_, (size_t)N * sizeof(int32_t)));

    // PosZorderSort now allocates its CUB scratch buffer internally (exactly the
    // size CUB reports), so no guessed buffer is needed here. Passing nullptr/0
    // makes it self-allocate; this removes the former artificial point-count limit.
    {
        std::string err = PosZorderSort<3, float>(
            stream, pos_in_d, pos_sorted_, morton_order_,
            /*tmp_buffer=*/nullptr, (size_t)N, /*tmp_bytes=*/0, /*block_size=*/64
        );
        if (!err.empty()) throw std::runtime_error("PosZorderSort: " + err);
    }
    CUDA_CHECK(cudaFree(pos_in_d));
    CUDA_CHECK(cudaDeviceSynchronize());

    /* ---- 2b. Estimate median local point spacing for rmax scaling ---- */
    // Sample S pairs of adjacent Morton-sorted points (adjacent → within same leaf → local).
    // Works for both 3D-uniform and 2D-surface data; robust to arbitrary coordinate scale.
    {
        const int S      = std::min(N - 1, 8192);
        const int stride = std::max(1, (N - 1) / S);
        float* dists_d;
        CUDA_CHECK(cudaMalloc(&dists_d, S * sizeof(float)));
        SampleSpacingsKernel<<<div_ceil(S, 256), 256, 0, stream>>>(
            pos_sorted_, N, stride, dists_d, S);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> dists(S);
        CUDA_CHECK(cudaMemcpy(dists.data(), dists_d, S * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(dists_d));

        std::vector<float> valid;
        valid.reserve(S);
        for (float d : dists) if (d > 0.f) valid.push_back(d);
        std::sort(valid.begin(), valid.end());
        float d_median = valid.empty() ? 1.f : valid[valid.size() / 2];
        float d_p90    = valid.empty() ? 1.f : valid[std::min((size_t)(valid.size() * 9 / 10), valid.size()-1)];
        float d_p99    = valid.empty() ? 1.f : valid[std::min((size_t)(valid.size() * 99 / 100), valid.size()-1)];

        // rmax = safety × dscale_ × cbrt(k)
        // Derivation: k-NN radius ≈ d_s × cbrt(3k/4π), so dscale_ = d_s × cbrt(3/4π).
        // For 3D-uniform data in [0,1]³: d_s ≈ (1/N)^(1/3) → recovers unit-cube formula.
        // For 2D-surface data: d_s = surface spacing → correct 2D kNN radius.
        dscale_ = d_median * cbrtf(3.f / (4.f * 3.14159265f));
        // Diagnostic: print spacing distribution and rmax for k=30 (verbose only)
        if (ztree_verbose())
            fprintf(stderr, "[ZTreeGPU] N=%d  d_median=%.4f m  d_P90=%.4f m  d_P99=%.4f m  rmax_leaf(k=30)=%.4f m\n",
                    N, d_median, d_p90, d_p99,
                    1.5f * dscale_ * cbrtf(30.f));
    }

    /* ---- 3. Detect leaf boundaries ---- */
    constexpr int leaf_size   = LEAF_SIZE;
    constexpr int scan_size   = leaf_size + 1;
    constexpr int num_types   = 1;
    constexpr int lvl_max     = 388;   // max level for float 3D
    constexpr int lvl_invalid = -2000; // sentinel for GetNodeGeometry

    int32_t lvl_bound_h[2] = {lvl_max, lvl_max};
    int32_t* lvl_bound_d;
    CUDA_CHECK(cudaMalloc(&lvl_bound_d, 2 * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(lvl_bound_d, lvl_bound_h, 2*sizeof(int32_t),
                          cudaMemcpyHostToDevice));

    int32_t* npart_d;
    CUDA_CHECK(cudaMalloc(&npart_d, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(npart_d, &N, sizeof(int32_t), cudaMemcpyHostToDevice));

    int8_t*  split_flags_d;
    int32_t* lvl_flags_d;
    CUDA_CHECK(cudaMalloc(&split_flags_d, (size_t)(N + 1) * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&lvl_flags_d,   (size_t)(N + 1) * sizeof(int32_t)));

    {
        int block = 64;
        int grid  = div_ceil(N + 1, block);
        size_t smem = (size_t)(block + 2 * scan_size + 1) * (sizeof(int32_t) + sizeof(uint8_t));
        // FlagLeafBoundaries takes ptype as uint8_t* (empty for single type)
        uint8_t* ptype_d;
        CUDA_CHECK(cudaMalloc(&ptype_d, 1)); // empty, not used
        void* args[] = {
            &pos_sorted_, &ptype_d, &lvl_bound_d, &npart_d,
            &split_flags_d, &lvl_flags_d,
            const_cast<int*>(&leaf_size),
            &N,
            const_cast<int*>(&scan_size),
            const_cast<int*>(&num_types)
        };
        CUDA_CHECK(cudaLaunchKernel(
            reinterpret_cast<const void*>(&FlagLeafBoundaries<3, float>),
            dim3(grid), dim3(block), args, smem, stream
        ));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(ptype_d));
    }
    CUDA_CHECK(cudaFree(lvl_bound_d));
    CUDA_CHECK(cudaFree(npart_d));
    CUDA_CHECK(cudaFree(lvl_flags_d));

    /* ---- 4. Compact split flags → ispl_l2p ---- */
    // Use CUB DeviceSelect::Flagged to extract indices where split_flags_d[i]==1
    // First build arange [0..N]
    int32_t* indices_d;
    CUDA_CHECK(cudaMalloc(&indices_d, (size_t)(N + 1) * sizeof(int32_t)));
    FillArange<<<div_ceil(N + 1, 256), 256>>>(indices_d, N + 1);

    // Over-allocate ispl_l2p; actual count written to nleaves_d.
    int32_t* nleaves_d;
    CUDA_CHECK(cudaMalloc(&nleaves_d, sizeof(int32_t)));
    // NOTE: a density-based estimate (e.g. N/(leaf_size/2)) is NOT a safe upper
    // bound: for very sparse / degenerate point distributions the Z-tree can
    // create almost one leaf per point, so DeviceSelect::Flagged below selects
    // up to N+1 split indices. Under-sizing this buffer caused out-of-bounds
    // writes (observed with compute-sanitizer) that corrupted device memory and
    // later crashed unrelated kernels. Size to the guaranteed upper bound N+1.
    CUDA_CHECK(cudaMalloc(&ispl_l2p_, (size_t)(N + 1) * sizeof(int32_t)));

    // CUB temporary storage
    size_t cub_tmp_bytes = 0;
    cub::DeviceSelect::Flagged(
        nullptr, cub_tmp_bytes,
        indices_d, split_flags_d, ispl_l2p_, nleaves_d, N + 1, stream
    );
    void* cub_tmp;
    CUDA_CHECK(cudaMalloc(&cub_tmp, cub_tmp_bytes));
    cub::DeviceSelect::Flagged(
        cub_tmp, cub_tmp_bytes,
        indices_d, split_flags_d, ispl_l2p_, nleaves_d, N + 1, stream
    );
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(cub_tmp));
    CUDA_CHECK(cudaFree(indices_d));
    CUDA_CHECK(cudaFree(split_flags_d));

    CUDA_CHECK(cudaMemcpy(&nleaves_, nleaves_d, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(nleaves_d));
    // nleaves_ counts the number of splits (including the final sentinel = N)
    // actual number of leaves = nleaves_ - 1
    nleaves_ = nleaves_ - 1;

    /* ---- 5. Compute leaf node geometry directly ---- */
    // For leaf i, lbound = ispl_l2p_[i] (first particle), rbound = ispl_l2p_[i+1].
    // GetNodeGeometry computes center+level from pos_sorted_[lbound..rbound-1].
    // No FindNodeBoundaries needed — we already have the exact particle ranges.

    Vec<3,float>*  node_center_d;
    int32_t*       node_level_geom_d;
    Vec<3,float>*  node_extent_d;  // unused dummy
    CUDA_CHECK(cudaMalloc(&node_center_d,    (size_t)nleaves_ * sizeof(Vec<3,float>)));
    CUDA_CHECK(cudaMalloc(&node_level_geom_d,(size_t)nleaves_ * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&node_extent_d,    sizeof(Vec<3,float>)));

    {
        int size_nodes  = nleaves_;
        int size_part   = N;
        uint32_t mode_flags = 3u; // bits: 1=lvl, 2=center
        bool upper_extent = false;
        int block = 64, grid = div_ceil(size_nodes, block);

        // lbound[i] = ispl_l2p_[i],  rbound[i] = ispl_l2p_[i+1]
        int32_t* rbound_ptr = ispl_l2p_ + 1;

        int32_t* nnodes_geom_d;
        int32_t  nnodes_geom_h = nleaves_;
        CUDA_CHECK(cudaMalloc(&nnodes_geom_d, sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(nnodes_geom_d, &nnodes_geom_h, sizeof(int32_t),
                              cudaMemcpyHostToDevice));

        void* args[] = {
            &pos_sorted_, &ispl_l2p_, &rbound_ptr, &nnodes_geom_d,
            &node_level_geom_d, &node_center_d, &node_extent_d,
            &size_nodes, &size_part,
            const_cast<int*>(&lvl_invalid),
            &mode_flags, &upper_extent
        };
        CUDA_CHECK(cudaLaunchKernel(
            reinterpret_cast<const void*>(&GetNodeGeometry<3, float>),
            dim3(grid), dim3(block), args, 0, stream
        ));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(nnodes_geom_d));
    }
    CUDA_CHECK(cudaFree(node_extent_d));

    /* ---- 7. Pack into Node<3,float> array ---- */
    CUDA_CHECK(cudaMalloc(&leaf_nodes_, (size_t)nleaves_ * sizeof(Node<3,float>)));
    BuildNodes<<<div_ceil(nleaves_, 256), 256>>>(
        node_center_d, node_level_geom_d, leaf_nodes_, nleaves_
    );
    CUDA_CHECK(cudaFree(node_center_d));
    CUDA_CHECK(cudaFree(node_level_geom_d));

    /* ---- 8. Leaf particle counts ---- */
    CUDA_CHECK(cudaMalloc(&leaf_npart_, (size_t)nleaves_ * sizeof(int32_t)));
    ComputeNpart<<<div_ceil(nleaves_, 256), 256>>>(ispl_l2p_, leaf_npart_, nleaves_);

    CUDA_CHECK(cudaDeviceSynchronize());
}

// Helper: runs CountInsert (2 passes) + CUB scan to build a sparse interaction list
// at the parent→node level.  Allocates/reallocates *isrc_out and *r2_out dynamically.
static void run_count_insert(
    cudaStream_t stream,
    ConstInteractionList par_ilist,
    const int32_t* parent_spl, int n_parents,
    const Node<3,float>* nodes,
    const float* node_rmax2,
    int n_nodes,
    int32_t** spl_out, int32_t** isrc_out, float** r2_out, size_t* alloc_out)
{
    constexpr int dim = 3; using tvec = float;
    const size_t bs = 64;
    const float  bx = 0.f;
    const size_t smem = bs * 2 * sizeof(Vec<dim,tvec>);

    cudaMemsetAsync(*spl_out, 0, (size_t)(n_nodes + 1) * sizeof(int32_t), stream);

    KnnNode2NodeCountInsert<0,dim,tvec><<<n_parents, bs, smem, stream>>>(
        par_ilist, parent_spl, nodes, node_rmax2,
        *spl_out + 1, {*spl_out, *isrc_out, *r2_out}, (int)*alloc_out, bx
    );
    CUDA_CHECK(cudaDeviceSynchronize());

    {
        size_t tmp = 0;
        cub::DeviceScan::InclusiveSum(nullptr, tmp, *spl_out+1, *spl_out+1, n_nodes, stream);
        void* ctmp; CUDA_CHECK(cudaMalloc(&ctmp, std::max(tmp,(size_t)256)));
        cub::DeviceScan::InclusiveSum(ctmp, tmp, *spl_out+1, *spl_out+1, n_nodes, stream);
        CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaFree(ctmp));
    }

    int32_t total;
    CUDA_CHECK(cudaMemcpy(&total, *spl_out + n_nodes, sizeof(int32_t), cudaMemcpyDeviceToHost));
    if ((size_t)total > *alloc_out) {
        *alloc_out = (size_t)(total * 1.2) + 1024;
        CUDA_CHECK(cudaFree(*isrc_out)); CUDA_CHECK(cudaFree(*r2_out));
        CUDA_CHECK(cudaMalloc(isrc_out, *alloc_out * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(r2_out,   *alloc_out * sizeof(float)));
    }

    KnnNode2NodeCountInsert<1,dim,tvec><<<n_parents, bs, smem, stream>>>(
        par_ilist, parent_spl, nodes, node_rmax2,
        nullptr, {*spl_out, *isrc_out, *r2_out}, (int)*alloc_out, bx
    );
    CUDA_CHECK(cudaDeviceSynchronize());
}

// Cross-cloud version of run_count_insert.
// Builds output spl: for each Q fine node, which T fine nodes are within rmax.
// Separate Q and T parent splitters allow asymmetric cloud structures.
static void run_count_insert_cross(
    cudaStream_t stream,
    ConstInteractionList par_ilist,
    const int32_t* q_parent_spl, int n_q_parents,
    const int32_t* t_parent_spl,
    const Node<3,float>* q_nodes,
    const Node<3,float>* t_nodes,
    const float* q_node_rmax2,
    int n_q_nodes,
    int32_t** spl_out, int32_t** isrc_out, float** r2_out, size_t* alloc_out)
{
    constexpr int dim = 3; using tvec = float;
    const size_t bs   = 64;
    const float  bx   = 0.f;
    const size_t smem = bs * 2 * sizeof(Vec<dim,tvec>);

    cudaMemsetAsync(*spl_out, 0, (size_t)(n_q_nodes + 1) * sizeof(int32_t), stream);

    KnnNode2NodeCountInsertCross<0,dim,tvec><<<n_q_parents, bs, smem, stream>>>(
        par_ilist, q_parent_spl, t_parent_spl, q_nodes, t_nodes, q_node_rmax2,
        *spl_out + 1, {*spl_out, *isrc_out, *r2_out}, (int)*alloc_out, bx
    );
    CUDA_CHECK(cudaDeviceSynchronize());

    {
        size_t tmp = 0;
        cub::DeviceScan::InclusiveSum(nullptr, tmp, *spl_out+1, *spl_out+1, n_q_nodes, stream);
        void* ctmp; CUDA_CHECK(cudaMalloc(&ctmp, std::max(tmp, (size_t)256)));
        cub::DeviceScan::InclusiveSum(ctmp, tmp, *spl_out+1, *spl_out+1, n_q_nodes, stream);
        CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaFree(ctmp));
    }

    int32_t total;
    CUDA_CHECK(cudaMemcpy(&total, *spl_out + n_q_nodes, sizeof(int32_t), cudaMemcpyDeviceToHost));
    if ((size_t)total > *alloc_out) {
        *alloc_out = (size_t)(total * 1.2) + 1024;
        CUDA_CHECK(cudaFree(*isrc_out)); CUDA_CHECK(cudaFree(*r2_out));
        CUDA_CHECK(cudaMalloc(isrc_out, *alloc_out * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(r2_out,   *alloc_out * sizeof(float)));
    }

    KnnNode2NodeCountInsertCross<1,dim,tvec><<<n_q_parents, bs, smem, stream>>>(
        par_ilist, q_parent_spl, t_parent_spl, q_nodes, t_nodes, q_node_rmax2,
        nullptr, {*spl_out, *isrc_out, *r2_out}, (int)*alloc_out, bx
    );
    CUDA_CHECK(cudaDeviceSynchronize());
}

// Builds the leaf-level interaction list.
//   small N: dense all-to-all at leaf level
//   large N: 3-level hierarchy (super-group → group → leaf)
//            G = 64 (= blockDim → 100% thread utilisation), keeps O(N) total work
//            Previous 2-level code had G=O(sqrt(N)) → O(N²) build time
//            FindRmax skipped: per-leaf rmax set from density estimate (sf=1.5)
inline void ZTreeGPU::build_interaction_list(
    cudaStream_t stream, int k,
    int32_t** spl_out, int32_t** isrc_out, float** r2_out,
    size_t* alloc_size_out, float rmax_override)
{

    const int64_t DENSE_LIMIT = 20000000LL;
    int64_t dense_size = (int64_t)nleaves_ * nleaves_;

    if (dense_size <= DENSE_LIMIT) {
        /* ---- Dense all-to-all at leaf level (small N) ---- */
        CUDA_CHECK(cudaMalloc(spl_out,  (size_t)(nleaves_ + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(isrc_out, (size_t)dense_size * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(r2_out,   (size_t)dense_size * sizeof(float)));
        *alloc_size_out = (size_t)dense_size;
        int total = (int)(dense_size + nleaves_ + 1);
        BuildDenseIlist<<<div_ceil(total, 256), 256>>>(
            *spl_out, *isrc_out, *r2_out, nleaves_);
        CUDA_CHECK(cudaDeviceSynchronize());
        return;
    }

    /* ---- 3-level hierarchy: super-groups → groups → leaves ---- */
    // G = 64 = blockDim: 100% thread utilisation; keeps O(N) total work.
    // No FindRmax: per-leaf rmax set from density estimate (sf=1.5).
    // Sorting via CUB DeviceSegmentedSort (faster than per-block bitonic).

    constexpr int G_FIXED = 64;   // matches blockDim → 100% thread utilisation
    const int G       = std::min(nleaves_, G_FIXED);
    const int ngroups = div_ceil(nleaves_, G);

    // Super-group level: target n_super ≈ 2000 for a dense 4M interaction list.
    const int G_super  = std::max(1, div_ceil(ngroups, 2000));
    const int n_super  = div_ceil(ngroups, G_super);

    /* ---- Group splitters ---- */
    std::vector<int32_t> grp_spl_h((size_t)(ngroups + 1));
    for (int i = 0; i <= ngroups; ++i) grp_spl_h[i] = std::min(i * G, nleaves_);
    int32_t* grp_spl_d;
    CUDA_CHECK(cudaMalloc(&grp_spl_d, (size_t)(ngroups + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(grp_spl_d, grp_spl_h.data(),
                          (size_t)(ngroups + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));

    /* ---- Super-group splitters ---- */
    std::vector<int32_t> sup_spl_h((size_t)(n_super + 1));
    for (int i = 0; i <= n_super; ++i) sup_spl_h[i] = std::min(i * G_super, ngroups);
    int32_t* sup_spl_d;
    CUDA_CHECK(cudaMalloc(&sup_spl_d, (size_t)(n_super + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(sup_spl_d, sup_spl_h.data(),
                          (size_t)(n_super + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));

    /* ---- Group bboxes and Node<> packing ---- */
    Vec<3,float>* grp_ctr_d;   Vec<3,float>* grp_ext_d;   Node<3,float>* grp_nodes_d;
    CUDA_CHECK(cudaMalloc(&grp_ctr_d,   (size_t)ngroups * sizeof(Vec<3,float>)));
    CUDA_CHECK(cudaMalloc(&grp_ext_d,   (size_t)ngroups * sizeof(Vec<3,float>)));
    CUDA_CHECK(cudaMalloc(&grp_nodes_d, (size_t)ngroups * sizeof(Node<3,float>)));
    ComputeGroupBBoxes<<<div_ceil(ngroups,256),256,0,stream>>>(
        leaf_nodes_, grp_spl_d, grp_ctr_d, grp_ext_d, ngroups);
    BuildGroupNodes<<<div_ceil(ngroups,256),256,0,stream>>>(
        grp_ctr_d, grp_ext_d, grp_nodes_d, ngroups);

    /* ---- Super-group bboxes and Node<> packing ---- */
    Vec<3,float>* sup_ctr_d;   Vec<3,float>* sup_ext_d;
    CUDA_CHECK(cudaMalloc(&sup_ctr_d, (size_t)n_super * sizeof(Vec<3,float>)));
    CUDA_CHECK(cudaMalloc(&sup_ext_d, (size_t)n_super * sizeof(Vec<3,float>)));
    // Reuse ComputeGroupBBoxes: treat group nodes as "leaves", super-groups as "groups"
    ComputeGroupBBoxes<<<div_ceil(n_super,256),256,0,stream>>>(
        grp_nodes_d, sup_spl_d, sup_ctr_d, sup_ext_d, n_super);
    CUDA_CHECK(cudaDeviceSynchronize());

    /* ---- Dense super-group × super-group interaction list (~4M, constant) ---- */
    int64_t sup_size = (int64_t)n_super * n_super;
    int32_t *sup_ispl, *sup_isrc;  float* sup_r2;
    CUDA_CHECK(cudaMalloc(&sup_ispl, (size_t)(n_super + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&sup_isrc, (size_t)sup_size * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&sup_r2,   (size_t)sup_size * sizeof(float)));
    BuildGroupIlistWithDists<<<div_ceil((int)(sup_size+n_super+1),256),256,0,stream>>>(
        sup_ctr_d, sup_ext_d, sup_ispl, sup_isrc, sup_r2, n_super);
    {
        float*   sup_r2_s;   CUDA_CHECK(cudaMalloc(&sup_r2_s,   (size_t)sup_size * sizeof(float)));
        int32_t* sup_isrc_s; CUDA_CHECK(cudaMalloc(&sup_isrc_s, (size_t)sup_size * sizeof(int32_t)));
        size_t tmp_bytes = 0;
        cub::DeviceSegmentedSort::SortPairs(
            nullptr, tmp_bytes,
            sup_r2, sup_r2_s, sup_isrc, sup_isrc_s,
            (int)sup_size, n_super, sup_ispl, sup_ispl + 1, stream);
        void* tmp_buf; CUDA_CHECK(cudaMalloc(&tmp_buf, std::max(tmp_bytes, (size_t)256)));
        cub::DeviceSegmentedSort::SortPairs(
            tmp_buf, tmp_bytes,
            sup_r2, sup_r2_s, sup_isrc, sup_isrc_s,
            (int)sup_size, n_super, sup_ispl, sup_ispl + 1, stream);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(tmp_buf));
        CUDA_CHECK(cudaFree(sup_r2));   sup_r2   = sup_r2_s;
        CUDA_CHECK(cudaFree(sup_isrc)); sup_isrc = sup_isrc_s;
    }
    CUDA_CHECK(cudaFree(sup_ctr_d)); CUDA_CHECK(cudaFree(sup_ext_d));

    /* ---- rmax estimates ---- */
    // k-NN mode (k>0, rmax_override==0): rmax = safety × dscale_ × cbrt(k).
    //   group-level safety=3.0 (wide net), leaf-level safety=1.5 (3.4× density variation)
    // Radius mode (k==0, rmax_override>0): rmax = user radius (exact). Group-level 2×.
    // Mixed mode  (k>0,  rmax_override>0): cover BOTH — the kNN reach (for sparse
    //   regions that must expand to k) AND the user radius (for dense regions).
    float rmax_leaf, rmax_est;
    if (rmax_override > 0.f && k <= 0) {
        rmax_leaf = rmax_override;
        rmax_est  = 2.0f * rmax_override;
        if (ztree_verbose())
            printf("[ZTreeGPU] radius=%.4fm  rmax_leaf=%.4fm  rmax_est=%.4fm\n",
                   rmax_override, rmax_leaf, rmax_est);
    } else {
        const float rmax_base = dscale_ * cbrtf((float)k);
        rmax_leaf = 1.5f * rmax_base;
        rmax_est  = 3.0f * rmax_base;
        if (rmax_override > 0.f) {   // mixed: also reach out to the user radius
            rmax_leaf = std::max(rmax_leaf, rmax_override);
            rmax_est  = std::max(rmax_est,  2.0f * rmax_override);
            if (ztree_verbose())
                printf("[ZTreeGPU] mixed k=%d radius=%.4fm  rmax_leaf=%.4fm  rmax_est=%.4fm\n",
                       k, rmax_override, rmax_leaf, rmax_est);
        }
    }
    float rmax_est2  = rmax_est  * rmax_est;
    float rmax_leaf2 = rmax_leaf * rmax_leaf;
    float* grp_rmax2_d;
    CUDA_CHECK(cudaMalloc(&grp_rmax2_d, (size_t)ngroups * sizeof(float)));
    FillFloat<<<div_ceil(ngroups,256),256,0,stream>>>(grp_rmax2_d, ngroups, rmax_est2);

    /* ---- Sparse group interaction list (super→group CountInsert) ---- */
    size_t grp_alloc = (size_t)ngroups * 60;   // ~60 interactions/group initial guess
    int32_t *grp_ispl, *grp_isrc;  float* grp_r2;
    CUDA_CHECK(cudaMalloc(&grp_ispl, (size_t)(ngroups + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&grp_isrc, grp_alloc * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&grp_r2,   grp_alloc * sizeof(float)));

    ConstInteractionList sup_il = {sup_ispl, sup_isrc, sup_r2};
    run_count_insert(stream, sup_il, sup_spl_d, n_super,
                     grp_nodes_d, grp_rmax2_d, ngroups,
                     &grp_ispl, &grp_isrc, &grp_r2, &grp_alloc);

    // Sort group interaction list by r2 using CUB DeviceSegmentedSort
    {
        int32_t total_grp_entries;
        CUDA_CHECK(cudaMemcpy(&total_grp_entries, grp_ispl + ngroups,
                              sizeof(int32_t), cudaMemcpyDeviceToHost));
        float*   grp_r2_s;   CUDA_CHECK(cudaMalloc(&grp_r2_s,   (size_t)total_grp_entries * sizeof(float)));
        int32_t* grp_isrc_s; CUDA_CHECK(cudaMalloc(&grp_isrc_s, (size_t)total_grp_entries * sizeof(int32_t)));
        size_t tmp_bytes = 0;
        cub::DeviceSegmentedSort::SortPairs(
            nullptr, tmp_bytes,
            grp_r2, grp_r2_s, grp_isrc, grp_isrc_s,
            total_grp_entries, ngroups, grp_ispl, grp_ispl + 1, stream);
        void* tmp_buf; CUDA_CHECK(cudaMalloc(&tmp_buf, std::max(tmp_bytes, (size_t)256)));
        cub::DeviceSegmentedSort::SortPairs(
            tmp_buf, tmp_bytes,
            grp_r2, grp_r2_s, grp_isrc, grp_isrc_s,
            total_grp_entries, ngroups, grp_ispl, grp_ispl + 1, stream);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(tmp_buf));
        CUDA_CHECK(cudaFree(grp_r2));   grp_r2   = grp_r2_s;
        CUDA_CHECK(cudaFree(grp_isrc)); grp_isrc = grp_isrc_s;
    }
    CUDA_CHECK(cudaFree(sup_ispl)); CUDA_CHECK(cudaFree(sup_isrc)); CUDA_CHECK(cudaFree(sup_r2));
    CUDA_CHECK(cudaFree(sup_spl_d));
    CUDA_CHECK(cudaFree(grp_ctr_d)); CUDA_CHECK(cudaFree(grp_ext_d));
    CUDA_CHECK(cudaFree(grp_rmax2_d));

    /* ---- Leaf interaction list (CountInsert only, no FindRmax) ---- */
    // rmax_leaf2 replaces per-leaf FindRmax output; saves one full kernel pass.
    // Initial leaf_alloc sized for ~25 entries/leaf (sf=1.5 estimate).
    size_t leaf_alloc = (size_t)nleaves_ * 30;  // ~25 actual + margin
    CUDA_CHECK(cudaMalloc(spl_out,  (size_t)(nleaves_ + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(isrc_out, leaf_alloc * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(r2_out,   leaf_alloc * sizeof(float)));
    *alloc_size_out = leaf_alloc;

    float* leaf_rmax2_d;
    CUDA_CHECK(cudaMalloc(&leaf_rmax2_d, (size_t)nleaves_ * sizeof(float)));
    FillFloat<<<div_ceil(nleaves_,256),256,0,stream>>>(leaf_rmax2_d, nleaves_, rmax_leaf2);

    ConstInteractionList grp_il = {grp_ispl, grp_isrc, grp_r2};

    run_count_insert(stream, grp_il, grp_spl_d, ngroups,
                     leaf_nodes_, leaf_rmax2_d, nleaves_,
                     spl_out, isrc_out, r2_out, &leaf_alloc);
    *alloc_size_out = leaf_alloc;

    // Sort leaf interaction list by r2 using CUB DeviceSegmentedSort (faster than bitonic)
    {
        int32_t total_leaf_entries;
        CUDA_CHECK(cudaMemcpy(&total_leaf_entries, *spl_out + nleaves_,
                              sizeof(int32_t), cudaMemcpyDeviceToHost));

        float*   r2_sorted;   CUDA_CHECK(cudaMalloc(&r2_sorted,   (size_t)total_leaf_entries * sizeof(float)));
        int32_t* isrc_sorted; CUDA_CHECK(cudaMalloc(&isrc_sorted, (size_t)total_leaf_entries * sizeof(int32_t)));

        size_t tmp_bytes = 0;
        cub::DeviceSegmentedSort::SortPairs(
            nullptr, tmp_bytes,
            *r2_out, r2_sorted, *isrc_out, isrc_sorted,
            total_leaf_entries, nleaves_,
            *spl_out, *spl_out + 1, stream);
        void* tmp_buf; CUDA_CHECK(cudaMalloc(&tmp_buf, std::max(tmp_bytes, (size_t)256)));
        cub::DeviceSegmentedSort::SortPairs(
            tmp_buf, tmp_bytes,
            *r2_out, r2_sorted, *isrc_out, isrc_sorted,
            total_leaf_entries, nleaves_,
            *spl_out, *spl_out + 1, stream);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(tmp_buf));

        CUDA_CHECK(cudaFree(*r2_out));   *r2_out   = r2_sorted;
        CUDA_CHECK(cudaFree(*isrc_out)); *isrc_out = isrc_sorted;
        *alloc_size_out = (size_t)total_leaf_entries;
    }

    CUDA_CHECK(cudaFree(leaf_rmax2_d));
    CUDA_CHECK(cudaFree(grp_ispl)); CUDA_CHECK(cudaFree(grp_isrc)); CUDA_CHECK(cudaFree(grp_r2));
    CUDA_CHECK(cudaFree(grp_nodes_d));
    CUDA_CHECK(cudaFree(grp_spl_d));
}

// GPU-side kNN: results stay on device in Morton-sorted space.
inline void ZTreeGPU::knn_search_morton(int k, int32_t* knn_morton_d, float* knn_rad_d) {
    if (N_ == 0) throw std::runtime_error("ZTreeGPU: call build() first");
    cudaStream_t stream = nullptr;

    int32_t *ilist_spl, *ilist_isrc;
    float   *ilist_r2;
    size_t   ilist_alloc;
    build_interaction_list(stream, k, &ilist_spl, &ilist_isrc, &ilist_r2, &ilist_alloc);

    float*   rad_d = knn_rad_d;
    bool     own_rad = false;
    if (!rad_d) {
        CUDA_CHECK(cudaMalloc(&rad_d, (size_t)N_ * k * sizeof(float)));
        own_rad = true;
    }

    void* rinfo_buf = nullptr;
    if (k > 32) {
        CUDA_CHECK(cudaMalloc(&rinfo_buf, (size_t)N_ * (sizeof(float) + sizeof(int32_t))));
    }

    {
        std::string err = KnnLeaf2Leaf<3, float>(
            stream,
            ilist_spl, ilist_isrc, ilist_r2,
            ispl_l2p_, pos_sorted_,
            ispl_l2p_, pos_sorted_,
            rad_d, knn_morton_d,
            rinfo_buf,
            k, /*boxsize=*/0.f,
            (size_t)nleaves_, (size_t)N_
        );
        if (!err.empty()) throw std::runtime_error("KnnLeaf2Leaf: " + err);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    if (rinfo_buf) CUDA_CHECK(cudaFree(rinfo_buf));
    if (own_rad)   CUDA_CHECK(cudaFree(rad_d));
    CUDA_CHECK(cudaFree(ilist_spl));
    CUDA_CHECK(cudaFree(ilist_isrc));
    CUDA_CHECK(cudaFree(ilist_r2));
}

// Host-side kNN: scatter results to original input order.
inline void ZTreeGPU::knn_search(int k, int32_t* knn_idx_out, float* knn_rad_out) {
    cudaStream_t stream = nullptr;

    int32_t* knn_morton_d;
    CUDA_CHECK(cudaMalloc(&knn_morton_d, (size_t)N_ * k * sizeof(int32_t)));

    knn_search_morton(k, knn_morton_d, nullptr);

    int32_t* knn_orig_d;
    CUDA_CHECK(cudaMalloc(&knn_orig_d, (size_t)N_ * k * sizeof(int32_t)));
    ScatterKnnIds<<<div_ceil(N_, 256), 256>>>(
        knn_morton_d, morton_order_, knn_orig_d, N_, k
    );
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(knn_idx_out, knn_orig_d,
                          (size_t)N_ * k * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(knn_morton_d));
    CUDA_CHECK(cudaFree(knn_orig_d));

    (void)knn_rad_out; // radii not used by callers currently
    (void)stream;
}

// Fused kNN + PCA normals without storing kNN indices.
inline void ZTreeGPU::compute_normals_morton(int k, float* normals_d, bool use_v2,
                                              float* ilist_ms_out, float* leaf_ms_out,
                                              float* stddev_d, int32_t* knn_ids_dbg_d,
                                              const Vec<3,float>* dir_sorted, float cos_thresh) {
    if (N_ == 0) throw std::runtime_error("ZTreeGPU: call build() first");
    if (k > 32)  throw std::runtime_error("compute_normals_morton: k > 32 not supported");
    cudaStream_t stream = nullptr;

    cudaEvent_t ev0, ev1, ev2;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);

    int32_t *ilist_spl, *ilist_isrc;
    float   *ilist_r2;
    size_t   ilist_alloc;
    cudaEventRecord(ev0);
    build_interaction_list(stream, k, &ilist_spl, &ilist_isrc, &ilist_r2, &ilist_alloc);
    cudaEventRecord(ev1);

    std::string err;
    if (use_v2)
        err = KnnLeaf2LeafNormalsV2<3, float>(stream,
            ilist_spl, ilist_isrc, ilist_r2,
            ispl_l2p_, pos_sorted_, ispl_l2p_, pos_sorted_,
            normals_d, k, 0.f, (size_t)nleaves_, stddev_d, knn_ids_dbg_d,
            dir_sorted, dir_sorted, cos_thresh);
    else
        err = KnnLeaf2LeafNormalsV1<3, float>(stream,
            ilist_spl, ilist_isrc, ilist_r2,
            ispl_l2p_, pos_sorted_, ispl_l2p_, pos_sorted_,
            normals_d, k, 0.f, (size_t)nleaves_, stddev_d,
            dir_sorted, dir_sorted, cos_thresh);
    if (!err.empty()) throw std::runtime_error("KnnLeaf2LeafNormals: " + err);
    cudaEventRecord(ev2);

    CUDA_CHECK(cudaDeviceSynchronize());

    if (ilist_ms_out) cudaEventElapsedTime(ilist_ms_out, ev0, ev1);
    if (leaf_ms_out)  cudaEventElapsedTime(leaf_ms_out,  ev1, ev2);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);

    CUDA_CHECK(cudaFree(ilist_spl));
    CUDA_CHECK(cudaFree(ilist_isrc));
    CUDA_CHECK(cudaFree(ilist_r2));
}

// Fused normals, result on host in original input order.
inline void ZTreeGPU::compute_normals(int k, float* normals_host, bool use_v2,
                                      float* stddev_host,
                                      const float* dir_host, float cos_thresh) {
    const bool directional = (dir_host != nullptr);
    if (directional) upload_directions(dir_host);

    float* normals_morton_d;
    CUDA_CHECK(cudaMalloc(&normals_morton_d, (size_t)N_ * 3 * sizeof(float)));

    float* stddev_morton_d = nullptr;
    if (stddev_host) {
        CUDA_CHECK(cudaMalloc(&stddev_morton_d, (size_t)N_ * sizeof(float)));
    }

    if (directional && use_v2) {
        // V2 kernel separates front/back adaptively in a SINGLE pass (cheap).
        compute_normals_morton(k, normals_morton_d, true,
                               nullptr, nullptr, stddev_morton_d, nullptr, dir_sorted_, cos_thresh);
    } else if (directional) {
        // V1 keeps no per-neighbour ids for the adaptive check -> two-pass fallback.
        two_pass_directional(
            [&](float* nrm, float* sd, const Vec<3,float>* aff, float ct) {
                compute_normals_morton(k, nrm, false, nullptr, nullptr, sd, nullptr, aff, ct);
            },
            normals_morton_d, stddev_morton_d, cos_thresh);
    } else {
        compute_normals_morton(k, normals_morton_d, use_v2,
                               nullptr, nullptr, stddev_morton_d, nullptr, nullptr, -1.f);
    }

    float* normals_orig_d;
    CUDA_CHECK(cudaMalloc(&normals_orig_d, (size_t)N_ * 3 * sizeof(float)));
    ScatterNormals<<<div_ceil(N_, 256), 256>>>(
        normals_morton_d, morton_order_, normals_orig_d, N_
    );
    CUDA_CHECK(cudaFree(normals_morton_d));

    if (stddev_host) {
        float* stddev_orig_d;
        CUDA_CHECK(cudaMalloc(&stddev_orig_d, (size_t)N_ * sizeof(float)));
        ScatterStddev<<<div_ceil(N_, 256), 256>>>(
            stddev_morton_d, morton_order_, stddev_orig_d, N_
        );
        CUDA_CHECK(cudaFree(stddev_morton_d));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(stddev_host, stddev_orig_d,
                              (size_t)N_ * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(stddev_orig_d));
    } else {
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    CUDA_CHECK(cudaMemcpy(normals_host, normals_orig_d,
                          (size_t)N_ * 3 * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(normals_orig_d));
}

// Fixed-radius sphere normals, result on device in Morton order.
inline void ZTreeGPU::compute_normals_radius_morton(float radius, float* normals_d,
                                                    float* stddev_d,
                                                    const Vec<3,float>* dir_sorted,
                                                    float cos_thresh) {
    if (N_ == 0) throw std::runtime_error("ZTreeGPU: call build() first");
    if (radius <= 0.f) throw std::runtime_error("compute_normals_radius: radius must be > 0");
    cudaStream_t stream = nullptr;

    int32_t *ilist_spl, *ilist_isrc;
    float   *ilist_r2;
    size_t   ilist_alloc;
    build_interaction_list(stream, /*k=*/0, &ilist_spl, &ilist_isrc, &ilist_r2, &ilist_alloc,
                           radius);

    std::string err = KnnLeaf2LeafNormalsRadius<3, float>(stream,
        ilist_spl, ilist_isrc, ilist_r2,
        ispl_l2p_, pos_sorted_, ispl_l2p_, pos_sorted_,
        normals_d, radius, 0.f, (size_t)nleaves_, stddev_d,
        dir_sorted, dir_sorted, cos_thresh);
    if (!err.empty()) throw std::runtime_error("KnnLeaf2LeafNormalsRadius: " + err);

    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(ilist_spl));
    CUDA_CHECK(cudaFree(ilist_isrc));
    CUDA_CHECK(cudaFree(ilist_r2));
}

// Fixed-radius sphere normals, result on host in original input order.
inline void ZTreeGPU::compute_normals_radius(float radius, float* normals_host,
                                             float* stddev_host,
                                             const float* dir_host, float cos_thresh) {
    const bool directional = (dir_host != nullptr);
    if (directional) upload_directions(dir_host);

    float* normals_morton_d;
    CUDA_CHECK(cudaMalloc(&normals_morton_d, (size_t)N_ * 3 * sizeof(float)));

    float* stddev_morton_d = nullptr;
    if (stddev_host)
        CUDA_CHECK(cudaMalloc(&stddev_morton_d, (size_t)N_ * sizeof(float)));

    if (directional) {
        two_pass_directional(
            [&](float* nrm, float* sd, const Vec<3,float>* aff, float ct) {
                compute_normals_radius_morton(radius, nrm, sd, aff, ct);
            },
            normals_morton_d, stddev_morton_d, cos_thresh);
    } else {
        compute_normals_radius_morton(radius, normals_morton_d, stddev_morton_d, nullptr, -1.f);
    }

    float* normals_orig_d;
    CUDA_CHECK(cudaMalloc(&normals_orig_d, (size_t)N_ * 3 * sizeof(float)));
    ScatterNormals<<<div_ceil(N_, 256), 256>>>(
        normals_morton_d, morton_order_, normals_orig_d, N_
    );
    CUDA_CHECK(cudaFree(normals_morton_d));

    if (stddev_host) {
        float* stddev_orig_d;
        CUDA_CHECK(cudaMalloc(&stddev_orig_d, (size_t)N_ * sizeof(float)));
        ScatterStddev<<<div_ceil(N_, 256), 256>>>(
            stddev_morton_d, morton_order_, stddev_orig_d, N_
        );
        CUDA_CHECK(cudaFree(stddev_morton_d));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(stddev_host, stddev_orig_d,
                              (size_t)N_ * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(stddev_orig_d));
    } else {
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    CUDA_CHECK(cudaMemcpy(normals_host, normals_orig_d,
                          (size_t)N_ * 3 * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(normals_orig_d));
}

// Mixed (radius + kNN) sphere normals, result on device in Morton order.
inline void ZTreeGPU::upload_directions(const float* dir_host) {
    if (N_ == 0) throw std::runtime_error("ZTreeGPU: call build() before upload_directions()");
    Vec<3,float>* dir_in_d = nullptr;
    CUDA_CHECK(cudaMalloc(&dir_in_d, (size_t)N_ * sizeof(Vec<3,float>)));
    CUDA_CHECK(cudaMemcpy(dir_in_d, dir_host, (size_t)N_ * 3 * sizeof(float),
                          cudaMemcpyHostToDevice));
    if (!dir_sorted_)
        CUDA_CHECK(cudaMalloc(&dir_sorted_, (size_t)N_ * sizeof(Vec<3,float>)));
    // dir_sorted_[i] = dir_in[morton_order_[i]] (same reorder as the positions).
    GatherLeafPos<<<div_ceil(N_, 256), 256>>>(dir_in_d, morton_order_, dir_sorted_, N_);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(dir_in_d));
}

inline void ZTreeGPU::compute_normals_mixed_morton(int k, float radius, float* normals_d,
                                                   float* stddev_d,
                                                   const Vec<3,float>* dir_sorted,
                                                   float cos_thresh,
                                                   float* stats_d) {
    if (N_ == 0) throw std::runtime_error("ZTreeGPU: call build() first");
    if (radius <= 0.f) throw std::runtime_error("compute_normals_mixed: radius must be > 0");
    if (k < 3 || k > 32) throw std::runtime_error("compute_normals_mixed: k must be in [3, 32]");
    cudaStream_t stream = nullptr;

    int32_t *ilist_spl, *ilist_isrc;
    float   *ilist_r2;
    size_t   ilist_alloc;
    // k>0 and rmax_override>0 → build_interaction_list selects the mixed rmax path.
    build_interaction_list(stream, k, &ilist_spl, &ilist_isrc, &ilist_r2, &ilist_alloc,
                           radius);

    // self-mode: tree == query, so dir_sorted is both T and Q.
    std::string err = KnnLeaf2LeafNormalsMixed<3, float>(stream,
        ilist_spl, ilist_isrc, ilist_r2,
        ispl_l2p_, pos_sorted_, ispl_l2p_, pos_sorted_,
        normals_d, k, radius, 0.f, (size_t)nleaves_, stddev_d,
        dir_sorted, dir_sorted, cos_thresh, stats_d);
    if (!err.empty()) throw std::runtime_error("KnnLeaf2LeafNormalsMixed: " + err);

    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(ilist_spl));
    CUDA_CHECK(cudaFree(ilist_isrc));
    CUDA_CHECK(cudaFree(ilist_r2));
}

// Mixed (radius + kNN) sphere normals, result on host in original input order.
// If dir_host != null and cos_thresh in [-1,1], only neighbours whose beam
// direction satisfies dot(dirQ,dirN) >= cos_thresh enter the PCA and the normal
// is oriented against the beam (front/back faces of thin objects stay apart).
inline void ZTreeGPU::compute_normals_mixed(int k, float radius, float* normals_host,
                                            float* stddev_host,
                                            const float* dir_host, float cos_thresh,
                                            float* stats_host) {
    const bool directional = (dir_host != nullptr);
    const bool wantStats   = (stats_host != nullptr);
    if (directional) upload_directions(dir_host);

    float* normals_morton_d;
    CUDA_CHECK(cudaMalloc(&normals_morton_d, (size_t)N_ * 3 * sizeof(float)));

    float* stddev_morton_d = nullptr;
    if (stddev_host)
        CUDA_CHECK(cudaMalloc(&stddev_morton_d, (size_t)N_ * sizeof(float)));

    float* stats_morton_d = nullptr;
    if (wantStats)
        CUDA_CHECK(cudaMalloc(&stats_morton_d, (size_t)N_ * PCA_STATS_STRIDE * sizeof(float)));

    // mixed kernel separates front/back (beam) adaptively in a single pass.
    compute_normals_mixed_morton(k, radius, normals_morton_d, stddev_morton_d,
                                 directional ? dir_sorted_ : nullptr, cos_thresh,
                                 stats_morton_d);

    float* normals_orig_d;
    CUDA_CHECK(cudaMalloc(&normals_orig_d, (size_t)N_ * 3 * sizeof(float)));
    ScatterNormals<<<div_ceil(N_, 256), 256>>>(
        normals_morton_d, morton_order_, normals_orig_d, N_
    );
    CUDA_CHECK(cudaFree(normals_morton_d));

    if (stddev_host) {
        float* stddev_orig_d;
        CUDA_CHECK(cudaMalloc(&stddev_orig_d, (size_t)N_ * sizeof(float)));
        ScatterStddev<<<div_ceil(N_, 256), 256>>>(
            stddev_morton_d, morton_order_, stddev_orig_d, N_
        );
        CUDA_CHECK(cudaFree(stddev_morton_d));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(stddev_host, stddev_orig_d,
                              (size_t)N_ * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(stddev_orig_d));
    } else {
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    if (wantStats) {
        float* stats_orig_d;
        CUDA_CHECK(cudaMalloc(&stats_orig_d, (size_t)N_ * PCA_STATS_STRIDE * sizeof(float)));
        ScatterFloatsK<<<div_ceil(N_, 256), 256>>>(
            stats_morton_d, morton_order_, stats_orig_d, N_, PCA_STATS_STRIDE
        );
        CUDA_CHECK(cudaFree(stats_morton_d));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(stats_host, stats_orig_d,
                              (size_t)N_ * PCA_STATS_STRIDE * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(stats_orig_d));
    }

    CUDA_CHECK(cudaMemcpy(normals_host, normals_orig_d,
                          (size_t)N_ * 3 * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(normals_orig_d));
}

// Cross-cloud 3-level interaction list.
// For each Q leaf (from query cloud q), builds the list of close T leaves (from *this tree).
// Uses tree's dscale_ for rmax. Output spl is indexed 0..q.nleaves_,
// isrc entries are T leaf indices (0..nleaves_-1).
inline void ZTreeGPU::build_cross_interaction_list(
    const ZTreeGPU& q, cudaStream_t stream, int k,
    int32_t** spl_out, int32_t** isrc_out, float** r2_out,
    size_t* alloc_size_out)
{
    const int n_q_leaves = q.nleaves_;
    const int n_t_leaves = nleaves_;

    const int64_t DENSE_LIMIT = 20000000LL;
    int64_t dense_size = (int64_t)n_q_leaves * n_t_leaves;

    if (dense_size <= DENSE_LIMIT) {
        CUDA_CHECK(cudaMalloc(spl_out,  (size_t)(n_q_leaves + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(isrc_out, (size_t)dense_size * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(r2_out,   (size_t)dense_size * sizeof(float)));
        *alloc_size_out = (size_t)dense_size;
        int total = (int)(dense_size + n_q_leaves + 1);
        BuildCrossDenseIlist<<<div_ceil(total, 256), 256>>>(
            *spl_out, *isrc_out, *r2_out, n_q_leaves, n_t_leaves);
        CUDA_CHECK(cudaDeviceSynchronize());
        return;
    }

    /* ---- 3-level hierarchy ---- */
    constexpr int G_FIXED = 64;
    const int G_q      = std::min(n_q_leaves, G_FIXED);
    const int G_t      = std::min(n_t_leaves, G_FIXED);
    const int n_q_grp  = div_ceil(n_q_leaves, G_q);
    const int n_t_grp  = div_ceil(n_t_leaves, G_t);
    const int G_q_sup  = std::max(1, div_ceil(n_q_grp, 2000));
    const int n_q_sup  = div_ceil(n_q_grp, G_q_sup);
    const int G_t_sup  = std::max(1, div_ceil(n_t_grp, 2000));
    const int n_t_sup  = div_ceil(n_t_grp, G_t_sup);

    /* ---- Q and T group/super splitters ---- */
    auto make_spl = [&](int n_groups, int G, int n_leaves) {
        std::vector<int32_t> h((size_t)(n_groups + 1));
        for (int i = 0; i <= n_groups; ++i) h[i] = std::min(i * G, n_leaves);
        int32_t* d;
        CUDA_CHECK(cudaMalloc(&d, (size_t)(n_groups + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d, h.data(), (size_t)(n_groups + 1) * sizeof(int32_t),
                              cudaMemcpyHostToDevice));
        return d;
    };
    int32_t* q_grp_spl_d = make_spl(n_q_grp, G_q,     n_q_leaves);
    int32_t* t_grp_spl_d = make_spl(n_t_grp, G_t,     n_t_leaves);
    int32_t* q_sup_spl_d = make_spl(n_q_sup, G_q_sup, n_q_grp);
    int32_t* t_sup_spl_d = make_spl(n_t_sup, G_t_sup, n_t_grp);

    /* ---- Q group bboxes ---- */
    Vec<3,float>* q_grp_ctr_d;  Vec<3,float>* q_grp_ext_d;  Node<3,float>* q_grp_nodes_d;
    CUDA_CHECK(cudaMalloc(&q_grp_ctr_d,   (size_t)n_q_grp * sizeof(Vec<3,float>)));
    CUDA_CHECK(cudaMalloc(&q_grp_ext_d,   (size_t)n_q_grp * sizeof(Vec<3,float>)));
    CUDA_CHECK(cudaMalloc(&q_grp_nodes_d, (size_t)n_q_grp * sizeof(Node<3,float>)));
    ComputeGroupBBoxes<<<div_ceil(n_q_grp,256),256,0,stream>>>(
        q.leaf_nodes_, q_grp_spl_d, q_grp_ctr_d, q_grp_ext_d, n_q_grp);
    BuildGroupNodes<<<div_ceil(n_q_grp,256),256,0,stream>>>(
        q_grp_ctr_d, q_grp_ext_d, q_grp_nodes_d, n_q_grp);

    /* ---- T group bboxes ---- */
    Vec<3,float>* t_grp_ctr_d;  Vec<3,float>* t_grp_ext_d;  Node<3,float>* t_grp_nodes_d;
    CUDA_CHECK(cudaMalloc(&t_grp_ctr_d,   (size_t)n_t_grp * sizeof(Vec<3,float>)));
    CUDA_CHECK(cudaMalloc(&t_grp_ext_d,   (size_t)n_t_grp * sizeof(Vec<3,float>)));
    CUDA_CHECK(cudaMalloc(&t_grp_nodes_d, (size_t)n_t_grp * sizeof(Node<3,float>)));
    ComputeGroupBBoxes<<<div_ceil(n_t_grp,256),256,0,stream>>>(
        leaf_nodes_, t_grp_spl_d, t_grp_ctr_d, t_grp_ext_d, n_t_grp);
    BuildGroupNodes<<<div_ceil(n_t_grp,256),256,0,stream>>>(
        t_grp_ctr_d, t_grp_ext_d, t_grp_nodes_d, n_t_grp);

    /* ---- Q and T super-group bboxes ---- */
    Vec<3,float>* q_sup_ctr_d;  Vec<3,float>* q_sup_ext_d;
    Vec<3,float>* t_sup_ctr_d;  Vec<3,float>* t_sup_ext_d;
    CUDA_CHECK(cudaMalloc(&q_sup_ctr_d, (size_t)n_q_sup * sizeof(Vec<3,float>)));
    CUDA_CHECK(cudaMalloc(&q_sup_ext_d, (size_t)n_q_sup * sizeof(Vec<3,float>)));
    CUDA_CHECK(cudaMalloc(&t_sup_ctr_d, (size_t)n_t_sup * sizeof(Vec<3,float>)));
    CUDA_CHECK(cudaMalloc(&t_sup_ext_d, (size_t)n_t_sup * sizeof(Vec<3,float>)));
    ComputeGroupBBoxes<<<div_ceil(n_q_sup,256),256,0,stream>>>(
        q_grp_nodes_d, q_sup_spl_d, q_sup_ctr_d, q_sup_ext_d, n_q_sup);
    ComputeGroupBBoxes<<<div_ceil(n_t_sup,256),256,0,stream>>>(
        t_grp_nodes_d, t_sup_spl_d, t_sup_ctr_d, t_sup_ext_d, n_t_sup);
    CUDA_CHECK(cudaDeviceSynchronize());

    /* ---- Dense Q_super × T_super ilist with distances ---- */
    int64_t sup_size = (int64_t)n_q_sup * n_t_sup;
    int32_t *sup_ispl, *sup_isrc;  float* sup_r2;
    CUDA_CHECK(cudaMalloc(&sup_ispl, (size_t)(n_q_sup + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&sup_isrc, (size_t)sup_size * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&sup_r2,   (size_t)sup_size * sizeof(float)));
    BuildCrossGroupIlistWithDists<<<div_ceil((int)(sup_size + n_q_sup + 1), 256), 256, 0, stream>>>(
        q_sup_ctr_d, q_sup_ext_d, t_sup_ctr_d, t_sup_ext_d,
        sup_ispl, sup_isrc, sup_r2, n_q_sup, n_t_sup);
    {
        float*   sup_r2_s;   CUDA_CHECK(cudaMalloc(&sup_r2_s,   (size_t)sup_size * sizeof(float)));
        int32_t* sup_isrc_s; CUDA_CHECK(cudaMalloc(&sup_isrc_s, (size_t)sup_size * sizeof(int32_t)));
        size_t tmp_bytes = 0;
        cub::DeviceSegmentedSort::SortPairs(nullptr, tmp_bytes,
            sup_r2, sup_r2_s, sup_isrc, sup_isrc_s,
            (int)sup_size, n_q_sup, sup_ispl, sup_ispl+1, stream);
        void* tmp_buf; CUDA_CHECK(cudaMalloc(&tmp_buf, std::max(tmp_bytes, (size_t)256)));
        cub::DeviceSegmentedSort::SortPairs(tmp_buf, tmp_bytes,
            sup_r2, sup_r2_s, sup_isrc, sup_isrc_s,
            (int)sup_size, n_q_sup, sup_ispl, sup_ispl+1, stream);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(tmp_buf));
        CUDA_CHECK(cudaFree(sup_r2));   sup_r2   = sup_r2_s;
        CUDA_CHECK(cudaFree(sup_isrc)); sup_isrc = sup_isrc_s;
    }
    CUDA_CHECK(cudaFree(q_sup_ctr_d)); CUDA_CHECK(cudaFree(q_sup_ext_d));
    CUDA_CHECK(cudaFree(t_sup_ctr_d)); CUDA_CHECK(cudaFree(t_sup_ext_d));

    /* ---- rmax from tree cloud density ---- */
    const float rmax_base = dscale_ * cbrtf((float)k);
    const float rmax_est  = 3.0f * rmax_base;
    const float rmax_leaf = 1.5f * rmax_base;

    /* ---- Sparse Q_group × T_group ilist (super→group, cross) ---- */
    float* q_grp_rmax2_d;
    CUDA_CHECK(cudaMalloc(&q_grp_rmax2_d, (size_t)n_q_grp * sizeof(float)));
    FillFloat<<<div_ceil(n_q_grp,256),256,0,stream>>>(q_grp_rmax2_d, n_q_grp, rmax_est*rmax_est);

    size_t grp_alloc = (size_t)n_q_grp * 60;
    int32_t *q_grp_ispl, *q_grp_isrc;  float* q_grp_r2;
    CUDA_CHECK(cudaMalloc(&q_grp_ispl, (size_t)(n_q_grp + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&q_grp_isrc, grp_alloc * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&q_grp_r2,   grp_alloc * sizeof(float)));

    ConstInteractionList sup_il = {sup_ispl, sup_isrc, sup_r2};
    run_count_insert_cross(stream, sup_il,
        q_sup_spl_d, n_q_sup,
        t_sup_spl_d,
        q_grp_nodes_d, t_grp_nodes_d,
        q_grp_rmax2_d, n_q_grp,
        &q_grp_ispl, &q_grp_isrc, &q_grp_r2, &grp_alloc);

    {
        int32_t total_grp;
        CUDA_CHECK(cudaMemcpy(&total_grp, q_grp_ispl + n_q_grp,
                              sizeof(int32_t), cudaMemcpyDeviceToHost));
        float*   grp_r2_s;   CUDA_CHECK(cudaMalloc(&grp_r2_s,   (size_t)total_grp * sizeof(float)));
        int32_t* grp_isrc_s; CUDA_CHECK(cudaMalloc(&grp_isrc_s, (size_t)total_grp * sizeof(int32_t)));
        size_t tmp_bytes = 0;
        cub::DeviceSegmentedSort::SortPairs(nullptr, tmp_bytes,
            q_grp_r2, grp_r2_s, q_grp_isrc, grp_isrc_s,
            total_grp, n_q_grp, q_grp_ispl, q_grp_ispl+1, stream);
        void* tmp_buf; CUDA_CHECK(cudaMalloc(&tmp_buf, std::max(tmp_bytes, (size_t)256)));
        cub::DeviceSegmentedSort::SortPairs(tmp_buf, tmp_bytes,
            q_grp_r2, grp_r2_s, q_grp_isrc, grp_isrc_s,
            total_grp, n_q_grp, q_grp_ispl, q_grp_ispl+1, stream);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(tmp_buf));
        CUDA_CHECK(cudaFree(q_grp_r2));   q_grp_r2   = grp_r2_s;
        CUDA_CHECK(cudaFree(q_grp_isrc)); q_grp_isrc = grp_isrc_s;
    }
    CUDA_CHECK(cudaFree(sup_ispl)); CUDA_CHECK(cudaFree(sup_isrc)); CUDA_CHECK(cudaFree(sup_r2));
    CUDA_CHECK(cudaFree(q_sup_spl_d)); CUDA_CHECK(cudaFree(t_sup_spl_d));
    CUDA_CHECK(cudaFree(q_grp_ctr_d)); CUDA_CHECK(cudaFree(q_grp_ext_d));
    CUDA_CHECK(cudaFree(t_grp_ctr_d)); CUDA_CHECK(cudaFree(t_grp_ext_d));
    CUDA_CHECK(cudaFree(q_grp_rmax2_d));

    /* ---- Leaf ilist (group→leaf, cross) ---- */
    float* q_leaf_rmax2_d;
    CUDA_CHECK(cudaMalloc(&q_leaf_rmax2_d, (size_t)n_q_leaves * sizeof(float)));
    FillFloat<<<div_ceil(n_q_leaves,256),256,0,stream>>>(
        q_leaf_rmax2_d, n_q_leaves, rmax_leaf*rmax_leaf);

    size_t leaf_alloc = (size_t)n_q_leaves * 30;
    CUDA_CHECK(cudaMalloc(spl_out,  (size_t)(n_q_leaves + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(isrc_out, leaf_alloc * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(r2_out,   leaf_alloc * sizeof(float)));
    *alloc_size_out = leaf_alloc;

    ConstInteractionList q_grp_il = {q_grp_ispl, q_grp_isrc, q_grp_r2};
    run_count_insert_cross(stream, q_grp_il,
        q_grp_spl_d, n_q_grp,
        t_grp_spl_d,
        q.leaf_nodes_, leaf_nodes_,
        q_leaf_rmax2_d, n_q_leaves,
        spl_out, isrc_out, r2_out, &leaf_alloc);
    *alloc_size_out = leaf_alloc;

    {
        int32_t total_leaf;
        CUDA_CHECK(cudaMemcpy(&total_leaf, *spl_out + n_q_leaves,
                              sizeof(int32_t), cudaMemcpyDeviceToHost));
        float*   r2_sorted;   CUDA_CHECK(cudaMalloc(&r2_sorted,   (size_t)total_leaf * sizeof(float)));
        int32_t* isrc_sorted; CUDA_CHECK(cudaMalloc(&isrc_sorted, (size_t)total_leaf * sizeof(int32_t)));
        size_t tmp_bytes = 0;
        cub::DeviceSegmentedSort::SortPairs(nullptr, tmp_bytes,
            *r2_out, r2_sorted, *isrc_out, isrc_sorted,
            total_leaf, n_q_leaves, *spl_out, *spl_out+1, stream);
        void* tmp_buf; CUDA_CHECK(cudaMalloc(&tmp_buf, std::max(tmp_bytes, (size_t)256)));
        cub::DeviceSegmentedSort::SortPairs(tmp_buf, tmp_bytes,
            *r2_out, r2_sorted, *isrc_out, isrc_sorted,
            total_leaf, n_q_leaves, *spl_out, *spl_out+1, stream);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(tmp_buf));
        CUDA_CHECK(cudaFree(*r2_out));   *r2_out   = r2_sorted;
        CUDA_CHECK(cudaFree(*isrc_out)); *isrc_out = isrc_sorted;
        *alloc_size_out = (size_t)total_leaf;
    }

    CUDA_CHECK(cudaFree(q_leaf_rmax2_d));
    CUDA_CHECK(cudaFree(q_grp_ispl)); CUDA_CHECK(cudaFree(q_grp_isrc)); CUDA_CHECK(cudaFree(q_grp_r2));
    CUDA_CHECK(cudaFree(q_grp_nodes_d)); CUDA_CHECK(cudaFree(t_grp_nodes_d));
    CUDA_CHECK(cudaFree(q_grp_spl_d)); CUDA_CHECK(cudaFree(t_grp_spl_d));
}

// Cross-cloud normals on device in query Morton order.
inline void ZTreeGPU::compute_normals_cross_morton(
    const ZTreeGPU& q, int k,
    float* normals_d, float* stddev_d, float* maxdist_d,
    bool include_query)
{
    if (N_  == 0) throw std::runtime_error("ZTreeGPU: call build() on tree first");
    if (q.N_ == 0) throw std::runtime_error("ZTreeGPU cross: query tree not built");
    if (k > 32)   throw std::runtime_error("compute_normals_cross: k > 32 not supported");

    cudaStream_t stream = nullptr;

    int32_t *ilist_spl, *ilist_isrc;
    float   *ilist_r2;
    size_t   ilist_alloc;
    build_cross_interaction_list(q, stream, k,
                                 &ilist_spl, &ilist_isrc, &ilist_r2, &ilist_alloc);

    std::string err = KnnLeaf2LeafNormalsCross<3, float>(stream,
        ilist_spl, ilist_isrc, ilist_r2,
        ispl_l2p_,   pos_sorted_,    // tree:  splT, xT
        q.ispl_l2p_, q.pos_sorted_,  // query: splQ, xQ
        normals_d, stddev_d, maxdist_d,
        k, 0.f, (size_t)q.nleaves_, include_query);
    if (!err.empty()) throw std::runtime_error("KnnLeaf2LeafNormalsCross: " + err);

    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(ilist_spl));
    CUDA_CHECK(cudaFree(ilist_isrc));
    CUDA_CHECK(cudaFree(ilist_r2));
}

// Cross-cloud normals on host in original query input order.
inline void ZTreeGPU::compute_normals_cross(
    const ZTreeGPU& q, int k,
    float* normals_host, float* stddev_host, float* maxdist_host,
    bool include_query)
{
    const int N_q = q.N_;

    float* normals_m_d; float* stddev_m_d; float* maxdist_m_d;
    CUDA_CHECK(cudaMalloc(&normals_m_d, (size_t)N_q * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&stddev_m_d,  (size_t)N_q *     sizeof(float)));
    CUDA_CHECK(cudaMalloc(&maxdist_m_d, (size_t)N_q *     sizeof(float)));

    compute_normals_cross_morton(q, k, normals_m_d, stddev_m_d, maxdist_m_d, include_query);

    float* normals_o_d; float* stddev_o_d; float* maxdist_o_d;
    CUDA_CHECK(cudaMalloc(&normals_o_d, (size_t)N_q * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&stddev_o_d,  (size_t)N_q *     sizeof(float)));
    CUDA_CHECK(cudaMalloc(&maxdist_o_d, (size_t)N_q *     sizeof(float)));

    ScatterNormals<<<div_ceil(N_q,256),256>>>(normals_m_d, q.morton_order_, normals_o_d, N_q);
    ScatterStddev <<<div_ceil(N_q,256),256>>>(stddev_m_d,  q.morton_order_, stddev_o_d,  N_q);
    ScatterStddev <<<div_ceil(N_q,256),256>>>(maxdist_m_d, q.morton_order_, maxdist_o_d, N_q);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(normals_host, normals_o_d,
                          (size_t)N_q * 3 * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(stddev_host,  stddev_o_d,
                          (size_t)N_q * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(maxdist_host, maxdist_o_d,
                          (size_t)N_q * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(normals_m_d)); CUDA_CHECK(cudaFree(normals_o_d));
    CUDA_CHECK(cudaFree(stddev_m_d));  CUDA_CHECK(cudaFree(stddev_o_d));
    CUDA_CHECK(cudaFree(maxdist_m_d)); CUDA_CHECK(cudaFree(maxdist_o_d));
}
