#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <fstream>
#include <vector>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

#include "ztree_wrapper.cuh"
#include "pca_normals.cuh"

/* --------------------------------------------------------------------------- */
/*  Binary file I/O                                                             */
/* --------------------------------------------------------------------------- */

static std::vector<float> load_xyz_bin(const char* path, int& N) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(std::string("Cannot open: ") + path);
    f.seekg(0, std::ios::end);
    size_t bytes = f.tellg();
    f.seekg(0);
    if (bytes % (3 * sizeof(float)) != 0)
        throw std::runtime_error("File size not divisible by 12 (3 floats per point)");
    N = (int)(bytes / (3 * sizeof(float)));
    std::vector<float> data(N * 3);
    f.read(reinterpret_cast<char*>(data.data()), bytes);
    return data;
}

static void save_xyz_normals_bin(const char* path, const float* pts,
                                  const float* nrm, int N,
                                  const float* stddev = nullptr) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(std::string("Cannot write: ") + path);
    for (int i = 0; i < N; ++i) {
        f.write(reinterpret_cast<const char*>(&pts[i*3]), 3 * sizeof(float));
        f.write(reinterpret_cast<const char*>(&nrm[i*3]), 3 * sizeof(float));
        if (stddev)
            f.write(reinterpret_cast<const char*>(&stddev[i]), sizeof(float));
    }
}

// Raw float dump: `count` float32, no header (index-aligned with input order).
static void save_floats_bin(const char* path, const float* data, size_t count) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(std::string("Cannot write: ") + path);
    f.write(reinterpret_cast<const char*>(data), (std::streamsize)(count * sizeof(float)));
}

// Cross-cloud output: 8 floats per point (x,y,z,nx,ny,nz,stddev,max_dist)
static void save_xyz_normals_cross_bin(const char* path, const float* pts,
                                        const float* nrm, const float* stddev,
                                        const float* maxdist, int N) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(std::string("Cannot write: ") + path);
    for (int i = 0; i < N; ++i) {
        f.write(reinterpret_cast<const char*>(&pts[i*3]),   3 * sizeof(float));
        f.write(reinterpret_cast<const char*>(&nrm[i*3]),   3 * sizeof(float));
        f.write(reinterpret_cast<const char*>(&stddev[i]),      sizeof(float));
        f.write(reinterpret_cast<const char*>(&maxdist[i]),     sizeof(float));
    }
}

/* --------------------------------------------------------------------------- */
/*  Main                                                                        */
/* --------------------------------------------------------------------------- */

static void print_usage(const char* prog) {
    printf("Usage: %s <input.bin> <output.bin> [k=30] [--radius R] [--mixed] [--stddev] [--classic] [--v1]\n", prog);
    printf("       %s <query.bin> <output.bin> [k=30] --tree <tree.bin> [--include-query]\n", prog);
    printf("  input.bin  : raw float binary, 3 floats per point (x,y,z)\n");
    printf("  output.bin : 6 floats/point (x,y,z,nx,ny,nz); 7 with --stddev\n");
    printf("  k          : k-NN neighbours for PCA (default 30, max 32)\n");
    printf("  --radius R : fixed sphere of radius R metres (mutually exclusive with k)\n");
    printf("  --mixed    : combine --radius R and k: use all points in radius if >= k,\n");
    printf("               otherwise expand the search until k neighbours are found\n");
    printf("  --stddev   : also output per-point planarity std-dev\n");
    printf("  --tree F   : cross-cloud mode: F = tree cloud (search space), input.bin = query cloud\n");
    printf("               output: 8 floats/point (x,y,z,nx,ny,nz,stddev,max_dist)\n");
    printf("  --include-query: include query point in PCA (cross-cloud mode only)\n");
    printf("  --direction F : per-point beam/sensor directions, 3*N float .bin in the\n");
    printf("                  SAME order as input.bin. Keeps front/back faces of thin objects\n");
    printf("                  apart and orients each normal against the beam. Works with k-NN,\n");
    printf("                  --radius and --mixed (single-cloud only).\n");
    printf("  --direction-angle DEG : optional. k-NN/mixed separate faces adaptively (no angle\n");
    printf("                  needed); only the radius-mode fallback uses it (tight seed, ~15-25).\n");
    printf("  --stats F  : (--mixed only) also write per-point PCA shape descriptors to F:\n");
    printf("               PCA_STATS_STRIDE floats/point in input order (eigenvalue_norm_min/max,\n");
    printf("               pca_diameter, point_count, shape_id, angle_of_incidence).\n");
}

int main(int argc, char** argv) {
    if (argc < 3) { print_usage(argv[0]); return 1; }

    const char* in_path   = argv[1];
    const char* out_path  = argv[2];
    int   k           = 30;
    float radius      = -1.f;   // < 0 means k-NN mode
    bool  do_stddev   = false;
    bool  do_classic  = false;
    bool  do_mixed    = false;   // --mixed: combine radius + k
    bool  fused_v2    = true;
    bool  debug_knn   = false;
    const char* tree_path    = nullptr;  // --tree: cross-cloud mode
    bool  include_query      = false;    // --include-query: add query point to PCA
    const char* dir_path     = nullptr;  // --direction: per-point beam/sensor directions
    float dir_angle          = -1.f;     // --direction-angle [deg]; <=0 = off
    const char* stats_path   = nullptr;  // --stats: per-point PCA shape descriptors (mixed mode), PCA_STATS_STRIDE floats

    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--stddev") == 0) {
            do_stddev = true;
        } else if (strcmp(argv[i], "--classic") == 0) {
            do_classic = true;
        } else if (strcmp(argv[i], "--mixed") == 0) {
            do_mixed = true;
        } else if (strcmp(argv[i], "--v1") == 0) {
            fused_v2 = false;
        } else if (strcmp(argv[i], "--debug-knn") == 0) {
            debug_knn = true;
        } else if (strcmp(argv[i], "--radius") == 0 && i + 1 < argc) {
            radius = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--tree") == 0 && i + 1 < argc) {
            tree_path = argv[++i];
        } else if (strcmp(argv[i], "--include-query") == 0) {
            include_query = true;
        } else if (strcmp(argv[i], "--direction") == 0 && i + 1 < argc) {
            dir_path = argv[++i];
        } else if (strcmp(argv[i], "--direction-angle") == 0 && i + 1 < argc) {
            dir_angle = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--stats") == 0 && i + 1 < argc) {
            stats_path = argv[++i];
        } else {
            k = atoi(argv[i]);
        }
    }

    if (dir_path && tree_path) {
        fprintf(stderr, "Error: --direction is not supported in cross-cloud (--tree) mode\n");
        return 1;
    }
    if (dir_path && do_classic) {
        fprintf(stderr, "Error: --direction is not supported with --classic (use k-NN/--radius/--mixed)\n");
        return 1;
    }
    if (dir_angle > 0.f && !dir_path) {
        fprintf(stderr, "Error: --direction-angle requires --direction\n");
        return 1;
    }

    if (tree_path && radius > 0.f) {
        fprintf(stderr, "Error: --tree and --radius are mutually exclusive\n");
        return 1;
    }
    if (tree_path && do_classic) {
        fprintf(stderr, "Error: --tree and --classic are mutually exclusive\n");
        return 1;
    }
    if (tree_path && do_mixed) {
        fprintf(stderr, "Error: --tree and --mixed are mutually exclusive\n");
        return 1;
    }
    if (!tree_path && include_query) {
        fprintf(stderr, "Error: --include-query requires --tree\n");
        return 1;
    }
    if (do_mixed && radius <= 0.f) {
        fprintf(stderr, "Error: --mixed requires --radius R\n");
        return 1;
    }
    if (do_mixed && do_classic) {
        fprintf(stderr, "Error: --mixed and --classic are mutually exclusive\n");
        return 1;
    }
    // --radius without --mixed is pure radius mode and cannot take an explicit k.
    if (radius > 0.f && !do_mixed && k != 30) {
        fprintf(stderr, "Error: --radius and explicit k are mutually exclusive (use --mixed to combine)\n");
        return 1;
    }
    if (radius > 0.f && do_classic) {
        fprintf(stderr, "Error: --radius and --classic are mutually exclusive\n");
        return 1;
    }
    if (radius <= 0.f && radius != -1.f) {
        fprintf(stderr, "Error: --radius must be positive\n");
        return 1;
    }
    // k range is required for k-NN and mixed modes (pure radius mode ignores k).
    if ((radius < 0.f || do_mixed) && (k < 3 || k > 32)) {
        fprintf(stderr, "k must be in [3, 32]\n");
        return 1;
    }
    if (stats_path && !do_mixed) {
        fprintf(stderr, "Error: --stats requires --mixed (statistics are produced by the mixed kernel)\n");
        return 1;
    }
    if (stats_path && tree_path) {
        fprintf(stderr, "Error: --stats is not supported in cross-cloud (--tree) mode\n");
        return 1;
    }

    /* ------------------------------------------------------------------ */
    /*  Cross-cloud mode: --tree specifies the tree cloud                 */
    /* ------------------------------------------------------------------ */
    if (tree_path) {
        printf("Cross-cloud mode: tree=%s  query=%s  k=%d%s\n",
               tree_path, in_path, k, include_query ? "  [include-query]" : "");

        int N_t = 0, N_q = 0;
        std::vector<float> tree_pts, query_pts;
        try {
            tree_pts  = load_xyz_bin(tree_path, N_t);
            query_pts = load_xyz_bin(in_path,   N_q);
        } catch (const std::exception& e) {
            fprintf(stderr, "Error loading: %s\n", e.what());
            return 1;
        }
        printf("Tree: N_t=%d   Query: N_q=%d\n", N_t, N_q);

        // Subtract first-point offset to keep coordinates near origin (float32 precision).
        // Both clouds use the same offset so relative positions are preserved.
        float cx = tree_pts[0], cy = tree_pts[1], cz = tree_pts[2];
        printf("Coordinate offset: (%.3f, %.3f, %.3f)\n", cx, cy, cz);
        for (int i = 0; i < N_t; i++) {
            tree_pts[i*3+0] -= cx; tree_pts[i*3+1] -= cy; tree_pts[i*3+2] -= cz;
        }
        for (int i = 0; i < N_q; i++) {
            query_pts[i*3+0] -= cx; query_pts[i*3+1] -= cy; query_pts[i*3+2] -= cz;
        }

        cudaEvent_t t0, t1, t2, t3;
        cudaEventCreate(&t0); cudaEventCreate(&t1);
        cudaEventCreate(&t2); cudaEventCreate(&t3);

        ZTreeGPU tree_cloud, query_cloud;
        try {
            cudaEventRecord(t0);
            tree_cloud.build(tree_pts.data(), N_t);
            cudaEventRecord(t1);
            query_cloud.build(query_pts.data(), N_q);
            cudaEventRecord(t2);
            cudaEventSynchronize(t2);
            float tree_ms = 0.f, query_ms = 0.f;
            cudaEventElapsedTime(&tree_ms,  t0, t1);
            cudaEventElapsedTime(&query_ms, t1, t2);
            printf("Tree built:  %.1f ms (%d leaves)\n", tree_ms,  tree_cloud.num_leaves());
            printf("Query built: %.1f ms (%d leaves)\n", query_ms, query_cloud.num_leaves());
        } catch (const std::exception& e) {
            fprintf(stderr, "build() error: %s\n", e.what());
            return 1;
        }

        std::vector<float> normals(N_q * 3), stddev(N_q), maxdist(N_q);
        try {
            cudaEventRecord(t2);
            tree_cloud.compute_normals_cross(query_cloud, k,
                                             normals.data(), stddev.data(), maxdist.data(),
                                             include_query);
            cudaEventRecord(t3);
            cudaEventSynchronize(t3);
            float normals_ms = 0.f;
            cudaEventElapsedTime(&normals_ms, t2, t3);
            printf("Normals computed: %.1f ms  (%.1f M pts/s)  [cross-cloud]\n",
                   normals_ms, (float)N_q / normals_ms * 1e-3f);
        } catch (const std::exception& e) {
            fprintf(stderr, "compute_normals_cross() error: %s\n", e.what());
            return 1;
        }

        cudaEventDestroy(t0); cudaEventDestroy(t1);
        cudaEventDestroy(t2); cudaEventDestroy(t3);

        // Restore original coordinates before saving
        for (int i = 0; i < N_q; i++) {
            query_pts[i*3+0] += cx; query_pts[i*3+1] += cy; query_pts[i*3+2] += cz;
        }

        try {
            save_xyz_normals_cross_bin(out_path, query_pts.data(),
                                       normals.data(), stddev.data(), maxdist.data(), N_q);
            printf("Saved %s  (8 floats/point: x,y,z,nx,ny,nz,stddev,max_dist)\n", out_path);
        } catch (const std::exception& e) {
            fprintf(stderr, "Save error: %s\n", e.what());
            return 1;
        }
        return 0;
    }

    /* ------------------------------------------------------------------ */
    /*  Single-cloud mode (original)                                       */
    /* ------------------------------------------------------------------ */
    printf("Loading %s ...\n", in_path);
    int N = 0;
    std::vector<float> pts;
    try {
        pts = load_xyz_bin(in_path, N);
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
    if (do_mixed)
        printf("N = %d  mode = mixed(radius=%.4fm, k=%d)\n", N, radius, k);
    else if (radius > 0.f)
        printf("N = %d  mode = radius(%.4fm)\n", N, radius);
    else
        printf("N = %d  k = %d\n", N, k);

    // Subtract first-point offset to keep coordinates near origin (float32 precision).
    float cx = pts[0], cy = pts[1], cz = pts[2];
    printf("Coordinate offset: (%.3f, %.3f, %.3f)\n", cx, cy, cz);
    for (int i = 0; i < N; i++) {
        pts[i*3+0] -= cx; pts[i*3+1] -= cy; pts[i*3+2] -= cz;
    }

    // Optional per-point beam/sensor directions. NOT centered — they
    // are directions, not positions. cos_thresh = cos(angle); <=0 angle => off.
    std::vector<float> dir;
    const float* dirp = nullptr;
    float cos_thresh = -1.f;
    if (dir_path) {
        int N_dir = 0;
        try { dir = load_xyz_bin(dir_path, N_dir); }
        catch (const std::exception& e) { fprintf(stderr, "Error loading --direction: %s\n", e.what()); return 1; }
        if (N_dir != N) { fprintf(stderr, "Error: --direction has %d points but input has %d\n", N_dir, N); return 1; }
        dirp = dir.data();
        cos_thresh = (dir_angle > 0.f) ? cosf(dir_angle * 3.14159265358979f / 180.f) : -1.f;
        printf("Direction-aware: %d beam dirs, angle = %.1f deg (cos_thresh = %.3f)\n",
               N_dir, dir_angle, cos_thresh);
    }

    cudaEvent_t t0, t1, t2;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaEventCreate(&t2);

    ZTreeGPU tree;
    try {
        cudaEventRecord(t0);
        tree.build(pts.data(), N);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        float build_ms = 0.f;
        cudaEventElapsedTime(&build_ms, t0, t1);
        printf("Z-tree built: %.1f ms  (%d leaves)\n", build_ms, tree.num_leaves());
    } catch (const std::exception& e) {
        fprintf(stderr, "build() error: %s\n", e.what());
        return 1;
    }

    // --debug-knn: compare fused V2 kNN IDs with classic kNN IDs (both Morton-sorted)
    if (debug_knn) {
        printf("--- debug-knn: comparing fused V2 vs classic kNN (Morton space) ---\n");
        // Fused: get kNN IDs in Morton order
        float* normals_morton_d;
        int32_t* knn_fused_d;
        cudaMalloc(&normals_morton_d, (size_t)N * 3 * sizeof(float));
        cudaMalloc(&knn_fused_d,      (size_t)N * k * sizeof(int32_t));
        tree.compute_normals_morton(k, normals_morton_d, /*use_v2=*/true,
                                    nullptr, nullptr, nullptr, knn_fused_d);
        std::vector<int32_t> knn_fused(N * k);
        cudaMemcpy(knn_fused.data(), knn_fused_d, (size_t)N*k*sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaFree(normals_morton_d); cudaFree(knn_fused_d);

        // Classic: kNN in Morton order (knn_search_morton stores Morton-sorted indices)
        int32_t* knn_classic_d;
        cudaMalloc(&knn_classic_d, (size_t)N * k * sizeof(int32_t));
        tree.knn_search_morton(k, knn_classic_d, nullptr);
        std::vector<int32_t> knn_classic(N * k);
        cudaMemcpy(knn_classic.data(), knn_classic_d, (size_t)N*k*sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaFree(knn_classic_d);

        // Compare: for each point, check if same SET of neighbors (ignoring order)
        int n_differ = 0, n_cnt_diff = 0;
        int n_missing_total = 0;
        for (int i = 0; i < N; i++) {
            // Count valid neighbors in fused vs classic
            int cnt_f = 0, cnt_c = 0;
            for (int j = 0; j < k; j++) {
                if (knn_fused[i*k+j]   >= 0) cnt_f++;
                if (knn_classic[i*k+j] >= 0) cnt_c++;
            }
            if (cnt_f != cnt_c) n_cnt_diff++;

            // Check how many classic neighbors are missing from fused (set difference)
            // Sort both for intersection check
            int setF[32], setC[32];
            int nf = 0, nc = 0;
            for (int j = 0; j < k; j++) { if (knn_fused[i*k+j]  >=0) setF[nf++]=knn_fused[i*k+j];  }
            for (int j = 0; j < k; j++) { if (knn_classic[i*k+j]>=0) setC[nc++]=knn_classic[i*k+j]; }
            // Sort
            std::sort(setF, setF+nf); std::sort(setC, setC+nc);
            // Count missing from fused
            int missing = 0;
            for (int j = 0; j < nc; j++) {
                if (!std::binary_search(setF, setF+nf, setC[j])) missing++;
            }
            if (missing > 0) { n_differ++; n_missing_total += missing; }
        }
        printf("Points with different kNN neighbor SETS: %d / %d  (%.1f%%)\n",
               n_differ, N, 100.f * n_differ / N);
        printf("Points with different valid neighbor COUNT: %d\n", n_cnt_diff);
        printf("Total missing neighbors (classic not in fused): %d  (avg %.2f per differing point)\n",
               n_missing_total, n_differ > 0 ? (float)n_missing_total / n_differ : 0.f);

        // Print a few examples of differing points
        int shown = 0;
        for (int i = 0; i < N && shown < 3; i++) {
            int nf = 0, nc = 0;
            int setF[32], setC[32];
            for (int j = 0; j < k; j++) { if (knn_fused[i*k+j]  >=0) setF[nf++]=knn_fused[i*k+j];  }
            for (int j = 0; j < k; j++) { if (knn_classic[i*k+j]>=0) setC[nc++]=knn_classic[i*k+j]; }
            std::sort(setF, setF+nf); std::sort(setC, setC+nc);
            int missing = 0;
            for (int j = 0; j < nc; j++)
                if (!std::binary_search(setF, setF+nf, setC[j])) missing++;
            if (missing == 0) continue;
            printf("  point[%d] (Morton):  fused=%d  classic=%d  missing=%d\n",
                   i, nf, nc, missing);
            printf("    classic kNN[0..4]: %d %d %d %d %d\n",
                   setC[0], setC[1], setC[2], setC[3], setC[4]);
            printf("    fused   kNN[0..4]: %d %d %d %d %d\n",
                   setF[0], setF[1], setF[2], setF[3], setF[4]);
            shown++;
        }
        return 0;
    }

    std::vector<float> normals(N * 3);
    std::vector<float> stddev(do_stddev ? N : 0);
    std::vector<float> stats_buf(stats_path ? (size_t)N * PCA_STATS_STRIDE : 0);
    try {
        cudaEventRecord(t1);
        if (do_mixed) {
            tree.compute_normals_mixed(k, radius, normals.data(),
                                       do_stddev ? stddev.data() : nullptr,
                                       dirp, cos_thresh,
                                       stats_path ? stats_buf.data() : nullptr);
        } else if (radius > 0.f) {
            tree.compute_normals_radius(radius, normals.data(),
                                        do_stddev ? stddev.data() : nullptr,
                                        dirp, cos_thresh);
        } else if (do_classic) {
            // Classic path: explicit kNN index array + separate PCA kernel
            std::vector<int32_t> knn_idx(N * k);
            tree.knn_search(k, knn_idx.data());
            int32_t* knn_d; float* pos_d; float* norm_d;
            cudaMalloc(&knn_d, (size_t)N * k * sizeof(int32_t));
            cudaMalloc(&pos_d, (size_t)N * 3 * sizeof(float));
            cudaMalloc(&norm_d,(size_t)N * 3 * sizeof(float));
            cudaMemcpy(pos_d, pts.data(),     (size_t)N*3*sizeof(float),  cudaMemcpyHostToDevice);
            cudaMemcpy(knn_d, knn_idx.data(), (size_t)N*k*sizeof(int32_t),cudaMemcpyHostToDevice);
            int block = 256, grid = (N + 255) / 256;
            ComputeNormals<<<grid, block>>>(pos_d, knn_d, k, N, norm_d);
            cudaDeviceSynchronize();
            cudaMemcpy(normals.data(), norm_d, (size_t)N*3*sizeof(float), cudaMemcpyDeviceToHost);
            cudaFree(knn_d); cudaFree(pos_d); cudaFree(norm_d);
        } else {
            tree.compute_normals(k, normals.data(), fused_v2,
                                 do_stddev ? stddev.data() : nullptr,
                                 dirp, cos_thresh);
        }
        cudaEventRecord(t2);
        cudaEventSynchronize(t2);
        float normals_ms = 0.f;
        cudaEventElapsedTime(&normals_ms, t1, t2);
        const char* mode_tag = do_mixed         ? "  [mixed]"
                             : (radius > 0.f)   ? "  [radius]"
                             : do_classic       ? "  [classic]"
                             : !fused_v2        ? "  [v1]"
                             :                    "";
        printf("Normals computed: %.1f ms  (%.1f M pts/s)%s%s\n",
               normals_ms, (float)N / normals_ms * 1e-3f,
               do_stddev ? "  [+stddev]" : "",
               mode_tag);
    } catch (const std::exception& e) {
        fprintf(stderr, "compute_normals() error: %s\n", e.what());
        return 1;
    }

    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaEventDestroy(t2);

    // --stats: PCA statistics were filled by the mixed call above (input order).
    if (stats_path) {
        try {
            save_floats_bin(stats_path, stats_buf.data(), (size_t)N * PCA_STATS_STRIDE);
            printf("Saved %s  (%d floats/point: PCA statistics)\n", stats_path, PCA_STATS_STRIDE);
        } catch (const std::exception& e) { fprintf(stderr, "Save error: %s\n", e.what()); return 1; }
    }

    // Restore original coordinates before saving
    for (int i = 0; i < N; i++) {
        pts[i*3+0] += cx; pts[i*3+1] += cy; pts[i*3+2] += cz;
    }

    try {
        save_xyz_normals_bin(out_path, pts.data(), normals.data(), N,
                             do_stddev ? stddev.data() : nullptr);
        printf("Saved %s  (%d floats/point)\n", out_path, 6 + (do_stddev ? 1 : 0));
    } catch (const std::exception& e) {
        fprintf(stderr, "Save error: %s\n", e.what());
        return 1;
    }

    return 0;
}
