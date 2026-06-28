#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <stdexcept>

#include <cuda_runtime.h>

#include "../src/ztree_wrapper.cuh"
#include "../src/pca_normals.cuh"

/* --------------------------------------------------------------------------- */
/*  Helpers                                                                    */
/* --------------------------------------------------------------------------- */

static float dot3(const float* a, const float* b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

static float angle_deg(const float* n, const float* ref) {
    float d = fabsf(dot3(n, ref));
    if (d > 1.f) d = 1.f;
    return acosf(d) * 180.f / (float)M_PI;
}

// Compute normals using the fused kNN+PCA path (production code path).
static void run_normals_fused(
    const std::vector<float>& pts,
    int k,
    std::vector<float>& normals_out
) {
    int N = (int)(pts.size() / 3);
    ZTreeGPU tree;
    tree.build(pts.data(), N);
    normals_out.resize(N * 3);
    tree.compute_normals(k, normals_out.data());
}

// Compute normals using the classic explicit-kNN path (reference implementation).
static void run_normals_classic(
    const std::vector<float>& pts,
    int k,
    std::vector<float>& normals_out
) {
    int N = (int)(pts.size() / 3);
    ZTreeGPU tree;
    tree.build(pts.data(), N);

    std::vector<int32_t> knn_idx(N * k);
    tree.knn_search(k, knn_idx.data());

    int32_t* knn_d;
    float*   pos_d;
    float*   norm_d;
    cudaMalloc(&knn_d, (size_t)N * k * sizeof(int32_t));
    cudaMalloc(&pos_d, (size_t)N * 3 * sizeof(float));
    cudaMalloc(&norm_d,(size_t)N * 3 * sizeof(float));
    cudaMemcpy(pos_d, pts.data(),     (size_t)N * 3 * sizeof(float),  cudaMemcpyHostToDevice);
    cudaMemcpy(knn_d, knn_idx.data(), (size_t)N * k * sizeof(int32_t),cudaMemcpyHostToDevice);

    int block = 256, grid = (N + 255) / 256;
    ComputeNormals<<<grid, block>>>(pos_d, knn_d, k, N, norm_d);
    cudaDeviceSynchronize();

    normals_out.resize(N * 3);
    cudaMemcpy(normals_out.data(), norm_d, (size_t)N * 3 * sizeof(float),
               cudaMemcpyDeviceToHost);
    cudaFree(knn_d); cudaFree(pos_d); cudaFree(norm_d);
}

/* --------------------------------------------------------------------------- */
/*  Test 1: flat plane z=0 with small noise                                    */
/* --------------------------------------------------------------------------- */

static bool test_flat_plane() {
    printf("[test_flat_plane]  ");
    const int N = 2000, K = 30;

    uint32_t rng = 42u;
    auto rand01 = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return (rng >> 8) / (float)(1 << 24);
    };

    std::vector<float> pts(N * 3);
    for (int i = 0; i < N; ++i) {
        pts[i*3+0] = rand01() * 10.f - 5.f;
        pts[i*3+1] = rand01() * 10.f - 5.f;
        pts[i*3+2] = (rand01() - 0.5f) * 1e-3f;
    }

    std::vector<float> normals;
    try {
        run_normals_fused(pts, K, normals);
    } catch (const std::exception& e) {
        printf("EXCEPTION: %s\n", e.what()); return false;
    }

    float ref[3] = {0.f, 0.f, 1.f};
    float max_err = 0.f;
    int bad = 0;
    for (int i = 0; i < N; ++i) {
        float err = angle_deg(&normals[i*3], ref);
        if (err > max_err) max_err = err;
        if (err > 5.f) ++bad;
    }
    bool ok = (bad == 0 && max_err < 5.f);
    printf("%s  max_angle=%.2f deg  bad=%d/%d\n", ok ? "PASS" : "FAIL", max_err, bad, N);
    return ok;
}

/* --------------------------------------------------------------------------- */
/*  Test 2: unit sphere – normals should be radial                             */
/* --------------------------------------------------------------------------- */

static bool test_sphere() {
    printf("[test_sphere]      ");
    const int N = 2000, K = 30;

    uint32_t rng = 123u;
    auto rand_normal = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        float u1 = ((rng >> 8) / (float)(1 << 24)) + 1e-7f;
        rng = rng * 1664525u + 1013904223u;
        float u2 = (rng >> 8) / (float)(1 << 24);
        return sqrtf(-2.f * logf(u1)) * cosf(2.f * (float)M_PI * u2);
    };

    std::vector<float> pts(N * 3);
    for (int i = 0; i < N; ++i) {
        float x = rand_normal(), y = rand_normal(), z = rand_normal();
        float r = sqrtf(x*x + y*y + z*z) + 1e-10f;
        pts[i*3+0] = x / r + rand_normal() * 1e-3f;
        pts[i*3+1] = y / r + rand_normal() * 1e-3f;
        pts[i*3+2] = z / r + rand_normal() * 1e-3f;
    }

    std::vector<float> normals;
    try {
        run_normals_fused(pts, K, normals);
    } catch (const std::exception& e) {
        printf("EXCEPTION: %s\n", e.what()); return false;
    }

    float max_err = 0.f;
    int bad = 0;
    for (int i = 0; i < N; ++i) {
        float px = pts[i*3+0], py = pts[i*3+1], pz = pts[i*3+2];
        float r  = sqrtf(px*px + py*py + pz*pz);
        float ref[3] = {px/r, py/r, pz/r};
        float err = angle_deg(&normals[i*3], ref);
        if (err > max_err) max_err = err;
        if (err > 10.f) ++bad;
    }
    bool ok = (bad == 0 && max_err < 10.f);
    printf("%s  max_angle=%.2f deg  bad=%d/%d\n", ok ? "PASS" : "FAIL", max_err, bad, N);
    return ok;
}

/* --------------------------------------------------------------------------- */
/*  Test 3: kNN consistency                                                     */
/* --------------------------------------------------------------------------- */

static bool test_knn_consistency() {
    printf("[test_knn_consist] ");
    const int N = 500, K = 10;

    uint32_t rng = 777u;
    auto rand01 = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return (rng >> 8) / (float)(1 << 24);
    };

    std::vector<float> pts(N * 3);
    for (int i = 0; i < N * 3; ++i) pts[i] = rand01();

    ZTreeGPU tree;
    tree.build(pts.data(), N);
    std::vector<int32_t> knn_idx(N * K);
    tree.knn_search(K, knn_idx.data());

    int errors = 0;
    for (int i = 0; i < N; ++i) {
        float px = pts[i*3], py = pts[i*3+1], pz = pts[i*3+2];
        float best_d2 = 1e30f;
        int best_j = -1;
        for (int j = 0; j < N; ++j) {
            if (j == i) continue;
            float dx = pts[j*3]-px, dy = pts[j*3+1]-py, dz = pts[j*3+2]-pz;
            float d2 = dx*dx + dy*dy + dz*dz;
            if (d2 < best_d2) { best_d2 = d2; best_j = j; }
        }
        bool found = false;
        for (int s = 0; s < K; ++s)
            if (knn_idx[i*K+s] == best_j) { found = true; break; }
        if (!found) ++errors;
    }
    bool ok = (errors == 0);
    printf("%s  errors=%d/%d\n", ok ? "PASS" : "FAIL", errors, N);
    return ok;
}

/* --------------------------------------------------------------------------- */
/*  Test 4: fused vs. classic agreement                                         */
/* --------------------------------------------------------------------------- */

static bool test_fused_vs_classic() {
    printf("[test_fused_agree] ");
    const int N = 1000, K = 20;

    uint32_t rng = 99u;
    auto rand01 = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return (rng >> 8) / (float)(1 << 24);
    };

    std::vector<float> pts(N * 3);
    for (int i = 0; i < N * 3; ++i) pts[i] = rand01();

    std::vector<float> nf, nc;
    try {
        run_normals_fused(pts, K, nf);
        run_normals_classic(pts, K, nc);
    } catch (const std::exception& e) {
        printf("EXCEPTION: %s\n", e.what()); return false;
    }

    float max_err = 0.f;
    int bad = 0;
    for (int i = 0; i < N; ++i) {
        float err = angle_deg(&nf[i*3], &nc[i*3]);
        if (err > max_err) max_err = err;
        if (err > 2.f) ++bad;
    }
    bool ok = (bad == 0 && max_err < 2.f);
    printf("%s  max_angle=%.2f deg  bad=%d/%d\n", ok ? "PASS" : "FAIL", max_err, bad, N);
    return ok;
}

/* --------------------------------------------------------------------------- */
/*  Test 5: flat plane at millimetre scale (near-scanner density scenario)     */
/*  Regression for sym3_eigenvec absolute threshold bug: covariance ~1e-6 m²  */
/*  caused cofactor magnitude ~1e-21 < old threshold 1e-20 → fallback (1,0,0) */
/* --------------------------------------------------------------------------- */

static bool test_small_scale_plane() {
    printf("[test_small_scale] ");
    const int K = 30;

    uint32_t rng = 99u;
    auto rand01 = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return (rng >> 8) / (float)(1 << 24);
    };

    bool all_ok = true;
    // Test multiple radii from 1mm to 100mm (typical near-scanner densities)
    const float radii[] = {0.001f, 0.005f, 0.010f, 0.050f, 0.100f};
    for (float R : radii) {
        const int N = 50;
        std::vector<float> pts(N * 3);
        for (int i = 0; i < N; ++i) {
            float a = rand01() * 6.2832f;
            float r = rand01() * R;
            pts[i*3+0] = r * cosf(a);
            pts[i*3+1] = r * sinf(a);
            pts[i*3+2] = (rand01() - 0.5f) * R * 0.02f; // 2% noise
        }

        std::vector<float> normals;
        try {
            run_normals_fused(pts, K, normals);
        } catch (const std::exception& e) {
            printf("EXCEPTION at R=%.1fmm: %s\n", R*1000.f, e.what()); return false;
        }

        float ref[3] = {0.f, 0.f, 1.f};
        int bad = 0;
        for (int i = 0; i < N; ++i) {
            float err = angle_deg(&normals[i*3], ref);
            if (err > 5.f) ++bad;
        }
        if (bad > 0) all_ok = false;
    }

    printf("%s  (flat plane at 1/5/10/50/100 mm radius)\n", all_ok ? "PASS" : "FAIL");
    return all_ok;
}

/* --------------------------------------------------------------------------- */
/*  Test 6: direction-aware normals — two thin sheets, opposite beam directions */
/*  Front/back faces of a thin double-sided object must get clean OPPOSITE,     */
/*  beam-oriented normals (not one averaged plane). Checks k-NN, radius, mixed. */
/* --------------------------------------------------------------------------- */

static int count_misoriented(const std::vector<float>& pts,
                             const std::vector<float>& nrm, int N) {
    // top sheet (z>0) must have nz>0, bottom sheet (z<0) must have nz<0
    int bad = 0;
    for (int i = 0; i < N; ++i) {
        float z = pts[i*3+2], nz = nrm[i*3+2];
        if (z > 0.f && !(nz >  0.5f)) ++bad;
        if (z < 0.f && !(nz < -0.5f)) ++bad;
    }
    return bad;
}

// One double-sided-sheet config: top sheet z=+1cm scanned with beam (fx,0,fz),
// bottom sheet z=-1cm with beam (bx,0,bz). Front normal must come out +z, back -z.
// Uses a TIGHT seed angle (two-pass) so it must work even when the two beams are
// far less than 180 deg apart (oblique incidence).
static bool check_two_sheets(const char* label, float fx, float fz, float bx, float bz) {
    const int n = 2000, N = 2 * n;
    uint32_t rng = 2024u;
    auto rand01 = [&]() -> float { rng = rng*1664525u + 1013904223u; return (rng>>8)/(float)(1<<24); };

    std::vector<float> pts(N*3), dir(N*3);
    int idx = 0;
    const float cfg[2][3] = {{ 0.01f, fx, fz}, {-0.01f, bx, bz}};
    for (int s = 0; s < 2; ++s)
        for (int i = 0; i < n; ++i) {
            pts[idx*3+0]=rand01(); pts[idx*3+1]=rand01(); pts[idx*3+2]=cfg[s][0];
            dir[idx*3+0]=cfg[s][1]; dir[idx*3+1]=0.f;     dir[idx*3+2]=cfg[s][2];
            ++idx;
        }

    const float cos_t = cosf(20.f * (float)M_PI / 180.f); // TIGHT seed tolerance (two-pass)
    std::vector<float> nk(N*3), nr(N*3), nm(N*3);
    try {
        { ZTreeGPU t; t.build(pts.data(), N); t.compute_normals(30, nk.data(), true, nullptr, dir.data(), cos_t); }
        { ZTreeGPU t; t.build(pts.data(), N); t.compute_normals_radius(0.05f, nr.data(), nullptr, dir.data(), cos_t); }
        { ZTreeGPU t; t.build(pts.data(), N); t.compute_normals_mixed(30, 0.05f, nm.data(), nullptr, dir.data(), cos_t); }
    } catch (const std::exception& e) { printf("EXCEPTION: %s\n", e.what()); return false; }

    int bk = count_misoriented(pts, nk, N), br = count_misoriented(pts, nr, N), bm = count_misoriented(pts, nm, N);
    bool ok = (bk == 0 && br == 0 && bm == 0);
    printf("    %-28s %s  kNN=%d radius=%d mixed=%d /%d\n", label, ok?"PASS":"FAIL", bk, br, bm, N);
    return ok;
}

static bool test_direction_two_sheets() {
    printf("[test_direction]\n");
    bool ok = true;
    // (a) normal incidence: beams 180 deg apart (easy case)
    ok &= check_two_sheets("normal incidence (180 deg)",  0.f,    -1.f,    0.f,    1.f);
    // (b) 60 deg incidence: BOTH beams from the same side (x), so they differ by only
    //     60 deg -> the old single-threshold filter could NOT separate; two-pass must.
    const float s60 = 0.8660254f, c60 = 0.5f;
    ok &= check_two_sheets("oblique 60 deg (60 deg apart)", s60, -c60,   s60,    c60);
    return ok;
}

/* --------------------------------------------------------------------------- */
/*  Main                                                                       */
/* --------------------------------------------------------------------------- */

int main() {
    printf("=== ztree-pca-normals tests ===\n\n");

    bool all_pass = true;
    all_pass &= test_knn_consistency();
    all_pass &= test_flat_plane();
    all_pass &= test_sphere();
    all_pass &= test_fused_vs_classic();
    all_pass &= test_small_scale_plane();
    all_pass &= test_direction_two_sheets();

    printf("\n%s\n", all_pass ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return all_pass ? 0 : 1;
}
