# ztree-pca-normals

GPU-accelerated surface-normal estimation for 3D point clouds: PCA over a local
neighbourhood found with a Z-order (Morton) tree, fully on the GPU.

- **Pure CUDA C++** — no Python, JAX, or heavy runtime dependencies; reads/writes raw `float32` `.bin`
- **k-NN mode** (`-k 30`): fused kNN + PCA pass, no O(N·k) index array, ~77 bytes/point peak memory
- **Radius mode** (`--radius R`): fixed-sphere neighbourhood, variable neighbour count, same memory footprint
- **Mixed mode** (`--mixed --radius R [k]`): use all points within R when there are ≥ k, otherwise expand to the k nearest
  - optional **direction-aware** (`--direction`): keep the front and back face of a thin object apart and orient each normal against the sensor beam
- **Cross-cloud mode** (`--tree F`): kNN from a separate tree cloud → normal + stddev + max_dist per query point
- Optional per-point **std_dev** (`--stddev`, planarity) at zero extra cost, and optional **PCA shape descriptors** (`--stats`, mixed mode)
- Linear scaling: **75–96 M pts/s** (radius) / **50–66 M pts/s** (k-NN) on an RTX 5070 (Windows / CUDA 13.3) — see [BENCHMARKS.md](BENCHMARKS.md)
- Uses the [jztree](https://github.com/jstuecker/jztree) Z-order (Morton) tree for the GPU-side kNN

---

## Build

### Linux / WSL
**Requirements:** CUDA Toolkit ≥ 12, CMake ≥ 3.24, GCC 13/14

```bash
mkdir build && cd build
cmake .. -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build . -j --target pca_normals test_normals benchmark
ctest --output-on-failure
```

### Windows (native)
**Requirements:** CUDA Toolkit ≥ 12, CMake ≥ 3.24, Visual Studio 2022 ("Desktop development with C++").

```bat
:: Developer Command Prompt for VS 2022
mkdir build && cd build
cmake .. -G "Visual Studio 17 2022" -A x64 -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build . --config Release --target pca_normals test_normals benchmark
```

Set `-DCMAKE_CUDA_ARCHITECTURES` to your GPU (e.g. `89` Ada, `120` Blackwell, or `"86;89;120"` for a fat binary).
If `native` mis-detects the architecture (driver CUDA older than the toolkit), set it explicitly.

---

## Usage

```
pca_normals <input.bin> <output.bin> [k=30] [--radius R] [--mixed] [--stddev] \
            [--direction <dir.bin> [--direction-angle DEG]] [--stats <stats.bin>]
pca_normals <query.bin> <output.bin> [k=30] --tree <tree.bin> [--include-query]
```

| Argument | Description |
|---|---|
| `input.bin` | Binary: N × 3 × `float32`, x/y/z interleaved, no header |
| `output.bin` | Binary: N × 6 × `float32` (x,y,z,nx,ny,nz); N × 7 with `--stddev` |
| `k` | k nearest neighbours (default 30, max 32). Mutually exclusive with `--radius` unless `--mixed`. |
| `--radius R` | Fixed-sphere radius in metres; all points within R are used. Replaces `-k`. |
| `--mixed` | Combine `--radius R` and `k`: all neighbours within R when ≥ k, otherwise expand to the k nearest. Requires `--radius`. |
| `--stddev` | Also output planarity std_dev per point → N × 7 output. |
| `--direction F` | **Direction-aware normals.** Per-point beam/sensor directions (sensor→point), N × 3 × `float32`, same order as `input.bin`. Front and back faces of a thin object scanned from both sides get clean, **opposite**, beam-oriented normals. Works with k-NN, `--radius`, `--mixed`. |
| `--direction-angle DEG` | Optional. k-NN/mixed separate faces adaptively (no angle needed); only the radius-mode fallback uses it as a tight seed tolerance (~15–25°). |
| `--stats F` | (`--mixed` only) Also write per-point PCA shape descriptors to `F`: `PCA_STATS_STRIDE` floats/point in input order — see [Optional PCA shape descriptors](#optional-pca-shape-descriptors). |
| `--tree F` | **Cross-cloud mode**: `F` = tree cloud (kNN search space), `input.bin` = query cloud. Output is N × 8 floats (x,y,z,nx,ny,nz,stddev,max_dist). |
| `--include-query` | Cross-cloud mode: include the query point itself in the PCA neighbourhood. |

```bash
# k-NN normals + planarity std-dev
./pca_normals cloud.bin cloud_n.bin 30 --stddev

# Mixed (5 cm sphere, >=30 neighbours) + direction-aware + PCA shape descriptors
./pca_normals cloud.bin cloud_n.bin --mixed --radius 0.05 30 \
              --direction dirs.bin --stats cloud_stats.bin

# Cross-cloud: normals for query.bin using tree.bin as the search cloud
./pca_normals query.bin query_n.bin 30 --tree tree.bin
```

Reading the output in Python:

```python
import numpy as np
d = np.fromfile("cloud_n.bin", "f4").reshape(-1, 6)   # 7 with --stddev, 8 cross-cloud
xyz, n = d[:, :3], d[:, 3:6]
# stddev = d[:, 6]   # with --stddev: sqrt(min eigenvalue) = RMS perpendicular distance (m)
```

> **Orientation:** without `--direction` the normals have no consistent inward/outward
> sign — flip per your convention (e.g. `dot(n, sensor - p) > 0`). With `--direction`
> each normal is oriented against the beam during estimation.

---

## C++ / CUDA API (`ZTreeGPU`)

`#include "ztree_wrapper.cuh"` (header-only; pulls in the jztree CUDA headers).

| Method | Description |
|---|---|
| `build(pts, N)` | Z-sort + build tree. `pts`: N×3 float host pointer. |
| `compute_normals(k, out_host, use_v2=true, stddev=nullptr, dir=nullptr, cos=-1)` | Fused kNN+PCA, original input order. Optional `dir` (N×3 beam dirs) → direction-aware. |
| `compute_normals_radius(R, out_host, stddev=nullptr, dir=nullptr, cos=-1)` | Radius mode: fixed sphere R. |
| `compute_normals_mixed(k, R, out_host, stddev=nullptr, dir=nullptr, cos=-1, stats=nullptr)` | Mixed mode. `stats` = `PCA_STATS_STRIDE` floats/point (optional, see below). |
| `compute_normals_cross(q, k, nrm, stddev, maxdist, include_query=false)` | Cross-cloud: `*this` = tree, `q` = query. Outputs normals + stddev + max_dist. |
| `upload_directions(dir_host)` | Upload + Morton-reorder per-point beam directions (called automatically by the `dir`-aware overloads). |
| `knn_search(k, idx_out)` | Explicit kNN indices, host, original order. |
| `num_points()` / `num_leaves()` | N / number of tree leaves (≈ N/32). |

`*_morton` variants of the above return results on the GPU in Morton order.
**Constraint:** k ≤ 32 (template limit).

### Optional PCA shape descriptors

Pass a `stats` buffer of `PCA_STATS_STRIDE` (= 6) `float32` per point to
`compute_normals_mixed(...)` (or `--stats` on the CLI). Layout per point, in input order:

| idx | field | meaning |
|---|---|---|
| 0 | `eigenvalue_norm_min` | λ₀ / (λ₀+λ₁+λ₂) — planarity (0 = flat) |
| 1 | `eigenvalue_norm_max` | λ₂ / Σλ — elongation |
| 2 | `pca_diameter` | neighbourhood diameter (m) |
| 3 | `point_count` | neighbours used in the PCA |
| 4 | `shape_id` | 0 invalid / 1 planar / 2 linear / 3 volumetric (from the eigenvalue ratios) |
| 5 | `angle_of_incidence` | beam vs. surface normal (deg; 0 without direction) |

The statistics path is template-gated (`if constexpr`): a normals-only run computes nothing extra.

---

## Performance

Full numbers (platform comparison, N-sweeps, radius/mixed/cross-cloud, std_dev overhead)
are in [BENCHMARKS.md](BENCHMARKS.md). Highlights on an RTX 5070 (CUDA 13.3, uniform random):

| Mode | 10 M pts | 100 M pts |
|---|---|---|
| Radius (~30 nbrs) | 82.6 M/s | 84.9 M/s |
| k-NN (Fused-V2) | 51.2 M/s | 53.7 M/s |

Radius mode is fastest (no kNN heap); structured real scans run ~50 % faster than uniform random.

---

## Algorithm & attribution

PCA normal = eigenvector of the smallest eigenvalue of the 3×3 neighbourhood
covariance. Eigenvalues via the analytic Cardano / trigonometric formula, the
eigenvector via cofactors (`src/pca_math.cuh`) — standard mathematics, no
third-party license.

The GPU Z-order (Morton) tree and kNN traversal are adapted from
[jztree](https://github.com/jstuecker/jztree) (`include/ztree_cuda/`); see
`include/ztree_cuda/LICENSE` for its terms. The tree construction and dual-tree kNN
algorithm are described in:

> Jens Stücker, Oliver Hahn, Lukas Winkler, Adrian Gutierrez Adame, Thomas Flöss,
> *JZ-Tree: GPU friendly neighbour search and friends-of-friends with dual tree walks
> in JAX plus CUDA*, arXiv:2604.05885 (2026).
> <https://arxiv.org/abs/2604.05885>

If you use this code in academic work, please cite the JZ-Tree paper:

```bibtex
@article{stucker2026jztree,
  title   = {JZ-Tree: GPU friendly neighbour search and friends-of-friends with dual tree walks in JAX plus CUDA},
  author  = {St\"ucker, Jens and Hahn, Oliver and Winkler, Lukas and Gutierrez Adame, Adrian and Fl\"oss, Thomas},
  journal = {arXiv preprint arXiv:2604.05885},
  year    = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE).
