#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <stdexcept>
#include <string>
#include <numeric>
#include <algorithm>

#include <cuda_runtime.h>
#include "../src/ztree_wrapper.cuh"
#include "../src/pca_normals.cuh"

/* --------------------------------------------------------------------------- */
/*  GPU timer                                                                   */
/* --------------------------------------------------------------------------- */

struct GpuTimer {
    cudaEvent_t start_, stop_;
    GpuTimer()  { cudaEventCreate(&start_); cudaEventCreate(&stop_); }
    ~GpuTimer() { cudaEventDestroy(start_);  cudaEventDestroy(stop_); }
    void start() { cudaEventRecord(start_); }
    float stop_ms() {
        cudaEventRecord(stop_);
        cudaEventSynchronize(stop_);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, start_, stop_);
        return ms;
    }
};

/* --------------------------------------------------------------------------- */
/*  Random point cloud                                                           */
/* --------------------------------------------------------------------------- */

static void generate_uniform(float* pts, int N, float lo = 0.f, float hi = 1.f,
                              uint32_t seed = 42) {
    uint32_t rng = seed;
    for (int i = 0; i < N * 3; ++i) {
        rng = rng * 1664525u + 1013904223u;
        pts[i] = lo + (hi - lo) * ((rng >> 8) / (float)(1 << 24));
    }
}

/* --------------------------------------------------------------------------- */
/*  Angle between two normals in degrees (unsigned, 0–90°)                     */
/* --------------------------------------------------------------------------- */

static float angle_deg(const float* a, const float* b) {
    float dot = a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
    dot = fabsf(dot);  // unsigned angle
    if (dot > 1.f) dot = 1.f;
    return acosf(dot) * (180.f / 3.14159265358979f);
}

/* --------------------------------------------------------------------------- */
/*  Benchmark structs                                                            */
/* --------------------------------------------------------------------------- */

struct BenchResult {
    float build_ms       = 0.f;
    float knn_ms         = 0.f;
    float normals_ms     = 0.f;
    float total_ms       = 0.f;
    float ilist_ms       = 0.f;
    float leaf_ms        = 0.f;
    size_t peak_extra_bytes = 0;
    bool  oom            = false;   // true if run failed due to OOM
};

/* --------------------------------------------------------------------------- */
/*  Classic two-step: kNN search, then ComputeNormals                          */
/* --------------------------------------------------------------------------- */

static BenchResult run_classic(const float* pts_h, int N, int k) {
    GpuTimer timer;
    BenchResult r{};

    ZTreeGPU tree;

    timer.start();
    tree.build(pts_h, N);
    r.build_ms = timer.stop_ms();

    int32_t* knn_d;
    float*   knn_rad_d;
    float*   normals_d;
    CUDA_CHECK(cudaMalloc(&knn_d,     (size_t)N * k * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&knn_rad_d, (size_t)N * k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&normals_d, (size_t)N * 3 * sizeof(float)));
    // knn_d + knn_rad_d + normals_d = N*(2k+3)*4 bytes extra
    r.peak_extra_bytes = (size_t)N * (2 * k + 3) * sizeof(float);

    timer.start();
    tree.knn_search_morton(k, knn_d, knn_rad_d);
    r.knn_ms = timer.stop_ms();

    int block = 256, grid = (N + block - 1) / block;
    timer.start();
    ComputeNormals<<<grid, block>>>(
        reinterpret_cast<const float*>(tree.pos_sorted_d()),
        knn_d, k, N, normals_d
    );
    cudaDeviceSynchronize();
    r.normals_ms = timer.stop_ms();

    r.total_ms = r.build_ms + r.knn_ms + r.normals_ms;

    CUDA_CHECK(cudaFree(knn_d));
    CUDA_CHECK(cudaFree(knn_rad_d));
    CUDA_CHECK(cudaFree(normals_d));
    return r;
}

/* --------------------------------------------------------------------------- */
/*  Radius: fixed-sphere neighbourhood + normals (two-pass, no heap)           */
/* --------------------------------------------------------------------------- */

static BenchResult run_radius(const float* pts_h, int N, float radius,
                               bool with_stddev = false) {
    GpuTimer timer;
    BenchResult r{};

    ZTreeGPU tree;
    timer.start();
    tree.build(pts_h, N);
    r.build_ms = timer.stop_ms();

    float* normals_d;
    CUDA_CHECK(cudaMalloc(&normals_d, (size_t)N * 3 * sizeof(float)));
    float* stddev_d = nullptr;
    if (with_stddev)
        CUDA_CHECK(cudaMalloc(&stddev_d, (size_t)N * sizeof(float)));
    r.peak_extra_bytes = (size_t)N * (with_stddev ? 4 : 3) * sizeof(float);

    timer.start();
    tree.compute_normals_radius_morton(radius, normals_d, stddev_d);
    r.normals_ms = timer.stop_ms();

    r.total_ms = r.build_ms + r.normals_ms;

    CUDA_CHECK(cudaFree(normals_d));
    if (stddev_d) CUDA_CHECK(cudaFree(stddev_d));
    return r;
}

/* --------------------------------------------------------------------------- */
/*  Fused: kNN + normals in one pass, no kNN index storage                     */
/* --------------------------------------------------------------------------- */

static BenchResult run_fused(const float* pts_h, int N, int k, bool use_v2 = true,
                              bool with_stddev = false) {
    GpuTimer timer;
    BenchResult r{};

    ZTreeGPU tree;

    timer.start();
    tree.build(pts_h, N);
    r.build_ms = timer.stop_ms();

    float* normals_d;
    CUDA_CHECK(cudaMalloc(&normals_d, (size_t)N * 3 * sizeof(float)));
    float* stddev_d = nullptr;
    if (with_stddev) {
        CUDA_CHECK(cudaMalloc(&stddev_d, (size_t)N * sizeof(float)));
    }
    r.peak_extra_bytes = (size_t)N * (with_stddev ? 4 : 3) * sizeof(float);
    r.knn_ms = 0.f;

    timer.start();
    tree.compute_normals_morton(k, normals_d, use_v2, &r.ilist_ms, &r.leaf_ms, stddev_d);
    r.normals_ms = timer.stop_ms();

    r.total_ms = r.build_ms + r.knn_ms + r.normals_ms;

    CUDA_CHECK(cudaFree(normals_d));
    if (stddev_d) CUDA_CHECK(cudaFree(stddev_d));
    return r;
}

/* --------------------------------------------------------------------------- */
/*  Verify fused normals match classic normals (angle < threshold)             */
/* --------------------------------------------------------------------------- */

static float verify_agreement(const float* pts_h, int N, int k) {
    ZTreeGPU tree;
    tree.build(pts_h, N);

    // Classic normals
    int32_t* knn_d;
    float*   normals_classic_d;
    CUDA_CHECK(cudaMalloc(&knn_d,            (size_t)N * k * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&normals_classic_d,(size_t)N * 3 * sizeof(float)));
    tree.knn_search_morton(k, knn_d);
    {
        int block = 256, grid = (N + block - 1) / block;
        ComputeNormals<<<grid, block>>>(
            reinterpret_cast<const float*>(tree.pos_sorted_d()),
            knn_d, k, N, normals_classic_d
        );
        cudaDeviceSynchronize();
    }

    // Fused normals
    float* normals_fused_d;
    CUDA_CHECK(cudaMalloc(&normals_fused_d, (size_t)N * 3 * sizeof(float)));
    tree.compute_normals_morton(k, normals_fused_d);

    // Download both
    std::vector<float> nc(N * 3), nf(N * 3);
    CUDA_CHECK(cudaMemcpy(nc.data(), normals_classic_d, N*3*sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(nf.data(), normals_fused_d,   N*3*sizeof(float), cudaMemcpyDeviceToHost));

    float max_angle = 0.f;
    for (int i = 0; i < N; ++i)
        max_angle = std::max(max_angle, angle_deg(nc.data() + i*3, nf.data() + i*3));

    CUDA_CHECK(cudaFree(knn_d));
    CUDA_CHECK(cudaFree(normals_classic_d));
    CUDA_CHECK(cudaFree(normals_fused_d));
    return max_angle;
}

/* --------------------------------------------------------------------------- */
/*  Statistics helper                                                            */
/* --------------------------------------------------------------------------- */

static std::pair<float,float> stats(const std::vector<BenchResult>& v,
                                    float BenchResult::*field) {
    float sum = 0.f, sq = 0.f;
    for (auto& r : v) { float x = r.*field; sum += x; sq += x*x; }
    float n = (float)v.size();
    float mean = sum / n;
    float var  = sq / n - mean * mean;
    return {mean, sqrtf(var > 0.f ? var : 0.f)};
}

/* --------------------------------------------------------------------------- */
/*  Direction-aware overhead: same kernels with the direction filter +    */
/*  beam orientation on. Uniform beam direction (all (0,0,1)) at angle 110 deg   */
/*  keeps EVERY neighbour (nothing filtered) -> isolates the pure added cost     */
/*  (one dot product per candidate + the morton-ordered direction array reads).  */
/* --------------------------------------------------------------------------- */

static void bench_direction_overhead(const float* pts_h, int N, int k, float radius, int iters) {
    printf("=== Direction-aware cost: off vs on (k-NN/mixed = adaptive single-pass; radius = two-pass) ===\n");
    GpuTimer timer;
    ZTreeGPU tree;
    tree.build(pts_h, N);

    std::vector<float> dir(N * 3);
    for (int i = 0; i < N; ++i) { dir[i*3+0] = 0.f; dir[i*3+1] = 0.f; dir[i*3+2] = 1.f; }
    tree.upload_directions(dir.data());
    const Vec<3,float>* dirs = tree.dir_sorted_d();
    const float cos_t = cosf(20.f * 3.14159265f / 180.f);  // tight seed tolerance (two-pass)

    float* nd;   CUDA_CHECK(cudaMalloc(&nd,   (size_t)N * 3 * sizeof(float)));
    float* seed; CUDA_CHECK(cudaMalloc(&seed, (size_t)N * 3 * sizeof(float)));
    const Vec<3,float>* seedv = reinterpret_cast<const Vec<3,float>*>(seed);
    auto orient = [&]{ OrientNormalsAgainst<<<div_ceil(N,256),256>>>(nd, dirs, N); };

    auto med = [&](std::function<void()> fn) -> float {
        std::vector<float> t;
        for (int it = 0; it < iters; ++it) { timer.start(); fn(); t.push_back(timer.stop_ms()); }
        std::sort(t.begin(), t.end());
        return t[t.size() / 2];
    };

    (void)seedv;
    // "on" = the real host path per mode: k-NN (V2) and mixed do the ADAPTIVE single
    // pass (check + re-PCA only where mixed; with uniform dirs nothing is mixed ->
    // measures the single-face common-case overhead). Radius has no per-neighbour
    // ids, so it still runs the two-pass (seed + filter + orient).
    struct Row { const char* name; float off; float on; };
    Row rows[3] = {
        { "k-NN (V2) [adaptive]",
          med([&]{ tree.compute_normals_morton(k, nd, true, nullptr, nullptr, nullptr, nullptr, nullptr, -1.f); }),
          med([&]{ tree.compute_normals_morton(k, nd, true, nullptr, nullptr, nullptr, nullptr, dirs,    cos_t); }) },
        { "mixed [adaptive]",
          med([&]{ tree.compute_normals_mixed_morton(k, radius, nd, nullptr, nullptr, -1.f); }),
          med([&]{ tree.compute_normals_mixed_morton(k, radius, nd, nullptr, dirs,    cos_t); }) },
        { "radius [two-pass]",
          med([&]{ tree.compute_normals_radius_morton(radius, nd, nullptr, nullptr, -1.f); }),
          med([&]{ tree.compute_normals_radius_morton(radius, seed, nullptr, dirs,  cos_t);
                   tree.compute_normals_radius_morton(radius, nd,   nullptr, seedv, 0.f); orient(); }) },
    };

    printf("%-22s %14s %14s %10s\n", "Mode", "off (M pts/s)", "on (M pts/s)", "cost");
    for (auto& r : rows)
        printf("%-22s %14.1f %14.1f %9.2fx\n", r.name,
               N / r.off * 1e-3f, N / r.on * 1e-3f, r.on / r.off);
    printf("\n");
    CUDA_CHECK(cudaFree(nd)); CUDA_CHECK(cudaFree(seed));
}

/* --------------------------------------------------------------------------- */
/*  Main                                                                        */
/* --------------------------------------------------------------------------- */

int main(int argc, char** argv) {
    int N     = (argc >= 2) ? atoi(argv[1]) : 10000000;
    int k     = (argc >= 3) ? atoi(argv[2]) : 30;
    int iters = (argc >= 4) ? atoi(argv[3]) : 5;

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    printf("GPU: %s  (%.1f GB VRAM)\n", prop.name,
           prop.totalGlobalMem / 1073741824.0);
    printf("N = %d  k = %d  iterations = %d\n\n", N, k, iters);

    printf("Generating %d random points... ", N); fflush(stdout);
    std::vector<float> pts(N * 3);
    generate_uniform(pts.data(), N);
    printf("done\n\n");

    /* ---- Correctness check (small N) ---- */
    {
        int Ncheck = std::min(N, 50000);
        printf("Correctness check (N=%d)... ", Ncheck); fflush(stdout);
        float max_ang = verify_agreement(pts.data(), Ncheck, k);
        printf("max angle between classic and fused normals = %.4f°\n\n", max_ang);
        if (max_ang > 5.f)
            printf("WARNING: large angle discrepancy — possible bug!\n\n");
    }

    // Memory estimates (bytes/point): classic=313, fused=73
    // Leave 5% headroom for CUDA context overhead
    double vram_usable = prop.totalGlobalMem * 0.95;
    bool classic_fits = (double)N * 313.0 <= vram_usable;
    bool fused_fits   = (double)N *  73.0 <= vram_usable;

    printf("Memory estimate: classic=%.1f GB  fused=%.1f GB  available=%.1f GB\n",
           N * 313.0 / 1073741824.0, N * 73.0 / 1073741824.0,
           vram_usable / 1073741824.0);
    if (!classic_fits) printf("  → classic will OOM, skipping\n");
    if (!fused_fits)   printf("  → fused will OOM, skipping\n");
    printf("\n");

    /* ---- Warm-up ---- */
    printf("Warm-up runs...\n");
    if (classic_fits) {
        try { run_classic(pts.data(), N, k); printf("  classic OK\n"); }
        catch (const std::exception& e) { printf("  classic OOM/error: %s\n", e.what()); classic_fits = false; cudaGetLastError(); }
    }
    if (fused_fits) {
        try { run_fused(pts.data(), N, k, false); printf("  fused-V1 OK\n"); }
        catch (const std::exception& e) { printf("  fused-V1 OOM/error: %s\n", e.what()); fused_fits = false; cudaGetLastError(); }
    }
    if (fused_fits) {
        try { run_fused(pts.data(), N, k, true);  printf("  fused-V2 OK\n"); }
        catch (const std::exception& e) { printf("  fused-V2 OOM/error: %s\n", e.what()); fused_fits = false; cudaGetLastError(); }
    }
    if (fused_fits) {
        try { run_fused(pts.data(), N, k, true, true); printf("  fused-V2+stddev OK\n"); }
        catch (const std::exception& e) { printf("  fused-V2+stddev OOM/error: %s\n", e.what()); cudaGetLastError(); }
    }
    printf("Warm-up done.\n\n");

    /* ---- Timed runs ---- */
    auto run_n = [&](const char* label, bool enabled,
                     std::function<BenchResult()> fn) -> std::vector<BenchResult> {
        printf("=== %s ===\n", label);
        std::vector<BenchResult> rs;
        if (!enabled) {
            BenchResult r{}; r.oom = true;
            printf("  skipped (OOM)\n\n");
            rs.push_back(r);
            return rs;
        }
        for (int it = 0; it < iters; ++it) {
            printf("  Run %d/%d ... ", it + 1, iters); fflush(stdout);
            BenchResult r{};
            try { r = fn(); }
            catch (const std::exception& e) {
                printf("OOM/ERROR: %s\n", e.what());
                cudaGetLastError();  // clear error state without full reset
                r.oom = true;
                rs.push_back(r);
                break;
            }
            printf("total=%.1f ms  (build=%.1f  normals=%.1f)\n",
                   r.total_ms, r.build_ms, r.normals_ms);
            rs.push_back(r);
        }
        printf("\n");
        return rs;
    };

    // Radius equivalents for a uniform-density cloud in [0,1]^3:
    //   avg_neighbours = N * (4π/3) * r³  →  r_equiv30 gives ~k=30 avg neighbours
    float r_equiv  = cbrtf(k * 3.f / (4.f * 3.14159265f * (float)N));  // ~30 neighbours
    float r_large  = r_equiv * 4.f;    // ~30 * 4³ = ~1920 neighbours
    float r_small  = r_equiv * 0.4f;   // ~30 * 0.4³ ≈  2 neighbours (→ many defaults)
    float avg30    = (float)N * (4.f/3.f * 3.14159265f) * r_equiv  * r_equiv  * r_equiv;
    float avg_large= (float)N * (4.f/3.f * 3.14159265f) * r_large  * r_large  * r_large;
    printf("Radius equivalents (uniform cloud):\n");
    printf("  r_equiv =%.5f m  avg ~%.0f neighbours  (≈ k=%d)\n", r_equiv,  avg30,  k);
    printf("  r_large =%.5f m  avg ~%.0f neighbours  (4x radius)\n", r_large, avg_large);
    printf("  r_small =%.5f m  avg ~%.0f neighbours  (0.4x radius)\n\n",
           r_small, avg30 * 0.4f*0.4f*0.4f);

    auto rc = run_n("Classic (kNN + ComputeNormals)",           classic_fits, [&]{return run_classic(pts.data(),N,k);});
    auto r1 = run_n("Fused-V1 (position heap, 129 reg/thread)", fused_fits,  [&]{return run_fused(pts.data(),N,k,false);});
    auto r2 = run_n("Fused-V2 (re-read from L2, 76 reg/thread)",fused_fits,  [&]{return run_fused(pts.data(),N,k,true);});
    auto r3 = run_n("Fused-V2 + stddev (normal + sqrt(l1))",    fused_fits,  [&]{return run_fused(pts.data(),N,k,true,true);});

    char rad_label_equiv[64], rad_label_large[64], rad_label_small[64];
    snprintf(rad_label_equiv, sizeof(rad_label_equiv),
             "Radius r=%.5f (~%.0f avg nbrs)", r_equiv,  avg30);
    snprintf(rad_label_large, sizeof(rad_label_large),
             "Radius r=%.5f (~%.0f avg nbrs)", r_large,  avg_large);
    snprintf(rad_label_small, sizeof(rad_label_small),
             "Radius r=%.5f (~%.0f avg nbrs)", r_small,  avg30*0.064f);
    auto rr1 = run_n(rad_label_equiv, fused_fits, [&]{return run_radius(pts.data(),N,r_equiv);});
    auto rr2 = run_n(rad_label_large, fused_fits, [&]{return run_radius(pts.data(),N,r_large);});
    auto rr3 = run_n(rad_label_small, fused_fits, [&]{return run_radius(pts.data(),N,r_small);});
    auto rr4 = run_n("Radius r_equiv + stddev",   fused_fits, [&]{return run_radius(pts.data(),N,r_equiv,true);});

    if (fused_fits) bench_direction_overhead(pts.data(), N, k, r_equiv, iters);

    /* ---- Summary ---- */
    auto has_results = [](const std::vector<BenchResult>& v) {
        return !v.empty() && !v[0].oom;
    };
    auto get = [&](const std::vector<BenchResult>& v, float BenchResult::*f) -> float {
        if (!has_results(v)) return 0.f;
        return stats(v, f).first;
    };
    auto fmt = [&](const std::vector<BenchResult>& v, float BenchResult::*f, const char* fmt_ok = "%10.1f") -> std::string {
        if (!has_results(v)) return "       OOM";
        char buf[32];
        snprintf(buf, sizeof(buf), fmt_ok, get(v, f));
        return std::string(buf);
    };
    auto fmt2 = [&](const std::vector<BenchResult>& v, float val) -> std::string {
        if (!has_results(v)) return "       OOM";
        char buf[32];
        snprintf(buf, sizeof(buf), "%10.2f", val);
        return std::string(buf);
    };

    /* ---- k-NN table ---- */
    printf("=== k-NN Summary (k=%d) ===\n", k);
    printf("%-38s %10s %10s %10s %15s\n", "Phase", "classic", "fused-V1", "fused-V2", "fused-V2+stddev");
    printf("%-38s %s %s %s %s\n", "build() ms",
           fmt(rc,&BenchResult::build_ms).c_str(),
           fmt(r1,&BenchResult::build_ms).c_str(),
           fmt(r2,&BenchResult::build_ms).c_str(),
           fmt(r3,&BenchResult::build_ms).c_str());
    {
        std::string sc = has_results(rc) ? [&]{ char b[32]; snprintf(b,32,"%10.1f",get(rc,&BenchResult::knn_ms)+get(rc,&BenchResult::normals_ms)); return std::string(b); }() : std::string("       OOM");
        printf("%-38s %s %s %s %s\n", "knn+normals ms",
               sc.c_str(),
               fmt(r1,&BenchResult::normals_ms).c_str(),
               fmt(r2,&BenchResult::normals_ms).c_str(),
               fmt(r3,&BenchResult::normals_ms).c_str());
    }
    printf("%-38s %10s %s %s %s\n", "  of which: build_ilist ms",
           "n/a",
           fmt(r1,&BenchResult::ilist_ms).c_str(),
           fmt(r2,&BenchResult::ilist_ms).c_str(),
           fmt(r3,&BenchResult::ilist_ms).c_str());
    printf("%-38s %10s %s %s %s\n", "  of which: leaf kernel ms",
           "n/a",
           fmt(r1,&BenchResult::leaf_ms).c_str(),
           fmt(r2,&BenchResult::leaf_ms).c_str(),
           fmt(r3,&BenchResult::leaf_ms).c_str());
    printf("%-38s %s %s %s %s\n", "TOTAL ms",
           fmt(rc,&BenchResult::total_ms).c_str(),
           fmt(r1,&BenchResult::total_ms).c_str(),
           fmt(r2,&BenchResult::total_ms).c_str(),
           fmt(r3,&BenchResult::total_ms).c_str());
    printf("%-38s %s %s %s %s\n", "Throughput (M pts/s)",
           fmt2(rc, has_results(rc) ? N / 1000.f / get(rc,&BenchResult::total_ms) : 0.f).c_str(),
           fmt2(r1, has_results(r1) ? N / 1000.f / get(r1,&BenchResult::total_ms) : 0.f).c_str(),
           fmt2(r2, has_results(r2) ? N / 1000.f / get(r2,&BenchResult::total_ms) : 0.f).c_str(),
           fmt2(r3, has_results(r3) ? N / 1000.f / get(r3,&BenchResult::total_ms) : 0.f).c_str());

    /* ---- Radius table ---- */
    printf("\n=== Radius Summary ===\n");
    printf("%-44s %10s %10s %10s %10s\n", "Mode", "build ms", "normals ms", "total ms", "M pts/s");
    auto print_radius_row = [&](const char* label, const std::vector<BenchResult>& v) {
        if (!has_results(v)) {
            printf("  %-42s        OOM\n", label);
            return;
        }
        float bms = get(v, &BenchResult::build_ms);
        float nms = get(v, &BenchResult::normals_ms);
        float tms = get(v, &BenchResult::total_ms);
        float mps = (float)N / 1000.f / tms;
        printf("  %-42s %10.1f %10.1f %10.1f %10.2f\n", label, bms, nms, tms, mps);
    };
    print_radius_row(rad_label_equiv, rr1);
    print_radius_row(rad_label_large, rr2);
    print_radius_row(rad_label_small, rr3);
    print_radius_row("Radius r_equiv + stddev", rr4);

    // Peak memory (bytes/point): classic≈313, fused-V2≈73, radius≈73 (same as fused-V2)
    double vram_gb = prop.totalGlobalMem / 1073741824.0;
    printf("%-38s %10.0f %10s %10.0f %15.0f  M pts (@ %.1f GB VRAM)\n",
           "Max N (memory model)",
           prop.totalGlobalMem / 313.0 / 1e6,
           "n/a",
           prop.totalGlobalMem / 73.0 / 1e6,
           prop.totalGlobalMem / 77.0 / 1e6,
           vram_gb);
    printf("  Radius mode: same peak memory as fused-V2 (~73 bytes/pt), max ~%.0f M pts\n",
           prop.totalGlobalMem / 73.0 / 1e6);

    return 0;
}
