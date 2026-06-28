# Benchmark Results

**Hardware:** NVIDIA GeForce RTX 5070, 11.9 GB VRAM  
**Settings:** k = 30 (or radius equivalent), uniformly distributed random 3D points in [0,1]³, 5 iterations  
**Note on data distribution:** Real scan data (see §"Real-scan benchmark" below) runs
~50% faster than uniform random because structured clouds generate fewer leaf–leaf interactions.

Two environments were benchmarked on the same machine:

| Environment | OS | CUDA | Compiler |
|---|---|---|---|
| **WSL** | Ubuntu 24.04 (WSL 2) | 12.9 | GCC 14 |
| **Windows native** | Windows 11 Pro | 13.3 | MSVC 19.44 (VS 2022) |

---

## Platform comparison: Windows native vs WSL/Linux

Same GPU, same binary (recompiled for each platform). Numbers are median of 5 runs.
Throughput = N / total_ms (build + normals), M pts/s.

> **Caveat:** The two environments differ in both OS and CUDA version (12.9 vs 13.3).
> Performance differences therefore reflect the combined effect of OS overhead,
> driver architecture, and compiler/runtime improvements between CUDA releases.

### k-NN mode (Fused-V2, k = 30)

| N | WSL (CUDA 12.9) | Windows (CUDA 13.3) | Δ |
|---|---|---|---|
| 100 K | 1.1 M/s | **1.1 M/s** | ≈ 0% |
| 1 M | 41.8 M/s | **52.7 M/s** | **+26%** |
| 10 M | 48.2 M/s | **51.2 M/s** | **+6%** |
| 50 M | 54.5 M/s | **62.4 M/s** | **+15%** |
| 100 M | 50.5 M/s | **53.7 M/s** | **+6%** |

### Radius mode (~30 neighbours equivalent)

| N | WSL (CUDA 12.9) | Windows (CUDA 13.3) | Δ |
|---|---|---|---|
| 100 K | 3.9 M/s | **4.0 M/s** | +3% |
| 1 M | 58.8 M/s | **74.7 M/s** | **+27%** |
| 10 M | 79.3 M/s | **82.6 M/s** | +4% |
| 50 M | **95.6 M/s** | 94.2 M/s | -1% |
| 100 M | **86.9 M/s** | 84.9 M/s | -2% |

### Classic mode (explicit kNN index array, k = 30)

| N | WSL (CUDA 12.9) | Windows (CUDA 13.3) | Δ |
|---|---|---|---|
| 100 K | 2.2 M/s | **2.5 M/s** | +14% |
| 1 M | 42.9 M/s | **60.0 M/s** | **+40%** |
| 10 M | 49.6 M/s | **65.5 M/s** | **+32%** |
| 50 M | OOM | OOM | — |
| 100 M | OOM | OOM | — |

### Fused-V1 (position heap, 129 reg/thread)

| N | WSL (CUDA 12.9) | Windows (CUDA 13.3) | Δ |
|---|---|---|---|
| 1 M | 16.8 M/s | **39.0 M/s** | **+132%** |
| 10 M | 18.1 M/s | **34.8 M/s** | **+93%** |
| 50 M | 17.6 M/s | **46.4 M/s** | **+164%** |
| 100 M | 18.8 M/s | **36.0 M/s** | **+91%** |

### Interpretation

**Small N (100 K):** Both platforms are dominated by CUDA API/launch overhead.
The difference is negligible.

**Medium N (1 M – 10 M):** Windows / CUDA 13.3 is noticeably faster (+6 to +40%).
At 1 M, WSL's CUDA API virtualisation adds measurable latency to the many small
kernel launches (build → sort → tree → ilist → leaf). Windows avoids this overhead
because the GPU driver runs natively.

**Large N (50 M – 100 M):** Performance converges. At this scale the GPU is
memory-bandwidth-bound and runtime overhead is amortised over many milliseconds.
WSL 2's direct GPU memory access (WDDM 2.x pass-through) eliminates most
virtualisation overhead for long-running kernels.

**Fused-V1 anomaly (+91 % to +164 %):** The dramatic V1 speed-up on Windows/CUDA 13.3
relative to WSL/CUDA 12.9 suggests a compiler or occupancy improvement in CUDA 13
for high-register-count kernels (V1 uses 129 regs/thread). This is a CUDA-version
effect, not an OS effect — both Fused-V2 (76 regs/thread) and Radius mode (fewer
registers) show much smaller gains.

**Windows-specific compile notes:**
- Requires `CUDA_PATH_V13_3` environment variable (set by CUDA installer or manually).
- `#undef rad2` before `knn.cuh`: Windows SDK `dlgs.h` defines `rad2 = 0x0421`
  (radio-button-2 dialog ID), colliding with `InteractionList::rad2`.
- `/Zc:preprocessor` required for CCCL (CUDA 13 headers).

---

## Windows native: full results (CUDA 13.3, MSVC, Windows 11)

**Hardware:** NVIDIA GeForce RTX 5070, 11.9 GB VRAM  
**Software:** CUDA 13.3, MSVC 19.44 (VS 2022 Build Tools), Windows 11 Pro  
**Settings:** 5 iterations, uniform random points in [0,1]³

### Summary: Throughput vs. N (Windows, uniform random, k = 30)

| N | Classic | Fused-V2 | Fused-V2 + stddev | Radius ~30 nbrs | Radius ~30 nbrs + stddev |
|---|---|---|---|---|---|
| 100 000 | 2.5 M/s | 1.1 M/s | 1.1 M/s | **4.0 M/s** | 4.0 M/s |
| 1 000 000 | 60.0 M/s | 52.7 M/s | 51.9 M/s | **74.7 M/s** | 74.6 M/s |
| 10 000 000 | 65.5 M/s | 51.2 M/s | 51.2 M/s | **82.6 M/s** | 82.3 M/s |
| 50 000 000 | OOM | 62.4 M/s | 61.8 M/s | **94.2 M/s** | 93.9 M/s |
| 100 000 000 | OOM | 53.7 M/s | 53.6 M/s | **84.9 M/s** | 85.0 M/s |

### N = 100 000 (Windows)

| Phase | Classic | Fused-V1 | Fused-V2 | Fused-V2+stddev |
|---|---|---|---|---|
| build() ms | 1.3 | 1.2 | 1.5 | 1.3 |
| knn + normals ms | 38.5 | 176.7 | 90.5 | 89.8 |
| → build_ilist ms | n/a | 1.7 | 1.7 | 1.7 |
| → leaf kernel ms | n/a | 174.0 | 87.7 | 87.1 |
| **TOTAL ms** | **39.8** | 178.0 | 91.9 | 91.1 |
| Throughput | **2.5 M/s** | 0.6 M/s | 1.1 M/s | 1.1 M/s |

### N = 1 000 000 (Windows)

| Phase | Classic | Fused-V1 | Fused-V2 | Fused-V2+stddev |
|---|---|---|---|---|
| build() ms | 3.5 | 3.5 | 3.5 | 3.8 |
| knn + normals ms | 13.1 | 22.1 | 15.5 | 15.5 |
| → build_ilist ms | n/a | 8.0 | 8.2 | 8.2 |
| → leaf kernel ms | n/a | 13.9 | 7.1 | 7.1 |
| **TOTAL ms** | **16.7** | 25.6 | 19.0 | 19.3 |
| Throughput | **60.0 M/s** | 39.0 M/s | 52.7 M/s | 51.9 M/s |

### N = 10 000 000 (Windows)

| Phase | Classic | Fused-V1 | Fused-V2 | Fused-V2+stddev |
|---|---|---|---|---|
| build() ms | 27.5 | 27.9 | 27.2 | 27.5 |
| knn + normals ms | 125.2 | 259.2 | 168.0 | 167.8 |
| → build_ilist ms | n/a | 71.5 | 71.6 | 71.6 |
| → leaf kernel ms | n/a | 186.3 | 95.1 | 95.0 |
| **TOTAL ms** | **152.7** | 287.0 | 195.2 | 195.3 |
| Throughput | **65.5 M/s** | 34.8 M/s | 51.2 M/s | 51.2 M/s |

### N = 50 000 000 (Windows, fused only)

Classic OOM.

| Phase | Fused-V1 | Fused-V2 | Fused-V2+stddev |
|---|---|---|---|
| build() ms | 135.8 | 138.5 | 143.4 |
| knn + normals ms | 942.3 | 662.3 | 666.1 |
| → build_ilist ms | 361.4 | 361.1 | 364.4 |
| → leaf kernel ms | 576.0 | 296.3 | 296.9 |
| **TOTAL ms** | 1 078.1 | **800.8** | **809.4** |
| Throughput | 46.4 M/s | **62.4 M/s** | **61.8 M/s** |

### N = 100 000 000 (Windows, fused only)

Classic OOM.

| Phase | Fused-V1 | Fused-V2 | Fused-V2+stddev |
|---|---|---|---|
| build() ms | 279.3 | 279.6 | 288.3 |
| knn + normals ms | 2 499.1 | 1 581.3 | 1 579.1 |
| → build_ilist ms | 656.5 | 657.4 | 654.4 |
| → leaf kernel ms | 1 837.3 | 918.6 | 919.3 |
| **TOTAL ms** | 2 778.4 | **1 860.9** | **1 867.3** |
| Throughput | 36.0 M/s | **53.7 M/s** | **53.6 M/s** |

### Radius mode (Windows, N = 10 M)

| Mode | avg nbrs | normals ms | total ms | Throughput |
|---|---|---|---|---|
| Fused-V2 k=30 (reference) | 30 | 168.0 | 195.2 | 51.2 M/s |
| **Radius ~30 nbrs** | 30 | **93.7** | **121.1** | **82.6 M/s** |
| Radius ~30 nbrs + stddev | 30 | 93.9 | 121.6 | 82.3 M/s |
| Radius ~1920 nbrs | 1 920 | 435.3 | 463.0 | 21.6 M/s |
| Radius ~2 nbrs | ~2 | 80.5 | 107.7 | 92.8 M/s |

### Radius N-sweep (Windows, ~30 nbrs equivalent)

| N | total ms | Throughput | vs. Fused-V2 |
|---|---|---|---|
| 100 K | 24.9 ms | 4.0 M/s | +265% |
| 1 M | 13.4 ms | 74.7 M/s | +42% |
| 10 M | 121.1 ms | 82.6 M/s | +61% |
| 50 M | 531.0 ms | 94.2 M/s | +51% |
| 100 M | 1 178.3 ms | 84.9 M/s | +58% |

---

## WSL / Linux results (CUDA 12.9, GCC 14, Ubuntu 24.04)

The sections below are the original detailed results from the WSL environment.

---

## Summary: Throughput vs. N (uniform random points, k = 30)

| N | Classic | Fused-V2 | Fused-V2 + stddev | Radius ~30 nbrs | Radius ~30 nbrs + stddev |
|---|---|---|---|---|---|
| 100 000 | 2.1 M/s | 1.1 M/s | 1.1 M/s | **3.9 M/s** | 3.9 M/s |
| 1 000 000 | 39.5 M/s | 39.7 M/s | 41.6 M/s | **58.8 M/s** | 58.8 M/s |
| 10 000 000 | 49.2 M/s | 48.3 M/s | 48.6 M/s | **79.3 M/s** | 79.3 M/s |
| 50 000 000 | OOM | 55.2 M/s | 55.2 M/s | **95.6 M/s** | 95.6 M/s |
| 100 000 000 | OOM | 50.2 M/s | 50.2 M/s | **86.9 M/s** | 86.9 M/s |

Classic = explicit kNN index array (k×N int32) + separate PCA kernel.  
Fused-V2 = kNN walk with inline PCA, no index array stored.  
Radius ~30 nbrs = sphere of radius `r = cbrt(30×3/4πN)` → same avg. neighbour count as k=30.

**Key finding: Radius mode with equivalent neighbourhood density is 48–73% faster than Fused-V2.**  
At N ≥ 1 M the radius kernel out-performs all k-NN modes. Reasons:
1. No heap overhead (no sorted insertion)
2. Interaction list uses the exact radius instead of a 1.5× safety-factor overestimate
3. Single-pass König formula (anchor = posQ) eliminates the second interaction-list traversal

Classic is OOM for N > 41 M; at N = 100 K the kernel-launch overhead dominates all modes.

---

## Detailed Results by N

### N = 100 000

| Phase | Classic | Fused-V1 | Fused-V2 | Fused-V2+stddev |
|---|---|---|---|---|
| build() ms | 2.0 | 1.6 | 1.6 | 1.5 |
| knn + normals ms | 44.4 | 89.7 | 91.0 | 91.7 |
| → build_ilist ms | n/a | 1.9 | 1.8 | 1.8 |
| → leaf kernel ms | n/a | 86.2 | 87.9 | 88.7 |
| **TOTAL ms** | **46.4** | 91.3 | 92.7 | 93.3 |
| Throughput | **2.2 M/s** | 1.1 M/s | 1.1 M/s | 1.1 M/s |

At this scale the 3-level ilist build (not the leaf kernel) dominates for Fused paths.

---

### N = 1 000 000

| Phase | Classic | Fused-V1 | Fused-V2 | Fused-V2+stddev |
|---|---|---|---|---|
| build() ms | 4.3 | 4.5 | 4.3 | 4.2 |
| knn + normals ms | 19.0 | 55.0 | 19.6 | 19.4 |
| → build_ilist ms | n/a | 10.8 | 10.3 | 10.4 |
| → leaf kernel ms | n/a | 43.8 | 8.8 | 8.6 |
| **TOTAL ms** | **23.3** | 59.5 | 23.9 | 23.6 |
| Throughput | **42.9 M/s** | 16.8 M/s | 41.8 M/s | 42.4 M/s |

---

### N = 10 000 000

| Phase | Classic | Fused-V1 | Fused-V2 | Fused-V2+stddev |
|---|---|---|---|---|
| build() ms | 30.0 | 29.3 | 29.2 | 30.2 |
| knn + normals ms | 171.9 | 524.6 | 178.2 | 176.9 |
| → build_ilist ms | n/a | 72.7 | 73.1 | 72.0 |
| → leaf kernel ms | n/a | 450.1 | 103.4 | 103.3 |
| **TOTAL ms** | **201.8** | 553.9 | 207.4 | 207.1 |
| Throughput | **49.6 M/s** | 18.1 M/s | 48.2 M/s | **48.3 M/s** |

Fused-V2 and Classic are essentially tied at this scale.  
Fused-V2+stddev is **indistinguishable** from Fused-V2 (< 0.2% difference, within noise).

---

### N = 50 000 000 (fused only)

Classic OOM (requires ~15.4 GB, only 11.3 GB available).

| Phase | Fused-V1 | Fused-V2 | Fused-V2+stddev |
|---|---|---|---|
| build() ms | 152.6 | 154.0 | 154.9 |
| knn + normals ms | 2 689.9 | 763.0 | 764.6 |
| → build_ilist ms | 352.9 | 353.4 | 354.2 |
| → leaf kernel ms | 2 331.1 | 403.6 | 404.5 |
| **TOTAL ms** | 2 842.4 | **917.0** | **919.5** |
| Throughput | 17.6 M/s | **54.5 M/s** | **54.4 M/s** |

---

### N = 100 000 000 (fused only)

Classic OOM.

| Phase | Fused-V1 | Fused-V2 | Fused-V2+stddev |
|---|---|---|---|
| build() ms | 292.5 | 285.9 | 297.8 |
| knn + normals ms | 5 024.3 | 1 695.0 | 1 696.1 |
| → build_ilist ms | 642.8 | 639.5 | 640.0 |
| → leaf kernel ms | 4 375.2 | 1 049.3 | 1 049.4 |
| **TOTAL ms** | 5 316.8 | **1 980.9** | **1 993.9** |
| Throughput | 18.8 M/s | **50.5 M/s** | **50.2 M/s** |

---

---

## Radius Mode: Throughput vs. Neighbourhood Size

Benchmark with N = 10 M. "~30 nbrs" and "~1920 nbrs" are the analytic average neighbours
for a uniform cloud; actual count depends on local density.

| Mode | avg nbrs | normals ms | total ms | Throughput |
|---|---|---|---|---|
| Fused-V2 (k=30, reference) | 30 | 176.7 | 207.2 | 48.3 M/s |
| **Radius ~30 nbrs** | 30 | **95.0** | **126.1** | **79.3 M/s** |
| Radius ~30 nbrs + stddev | 30 | 93.6 | 123.5 | 79.3 M/s |
| Radius ~1920 nbrs | 1920 | 437.3 | 469.6 | 21.3 M/s |
| Radius ~2 nbrs (mostly defaults) | ~2 | 81.0 | 113.5 | 88.1 M/s |

**Throughput scales inversely with neighbourhood size.**  
At ~30 nbrs the radius kernel is **64% faster** than Fused-V2 (same logical neighbourhood).  
At ~1920 nbrs (4× radius → 64× work), throughput drops to ~21 M/s — arithmetic-bound on
covariance accumulation (single-pass, so roughly 2× faster than the old two-pass kernel).  
At ~2 nbrs almost all points fall back to the default normal (0,0,1); work is minimal.

**stddev with --radius is free** (same as k-NN mode, < 1% difference).

### Improvement from single-pass König formula (vs. old two-pass, N=10M)

| Mode | Old normals ms | New normals ms | Speedup |
|---|---|---|---|
| Radius ~30 nbrs | 108.3 ms | 95.0 ms | **+14%** |
| Radius ~1920 nbrs | 548.0 ms | 437.3 ms | **+20%** |

The König formula (`C = (M − S·Sᵀ/n) / n`, anchor = posQ) replaces two full interaction-list
traversals with one. Improvement is larger for big neighbourhoods where traversal dominates.

### N-sweep (radius ~30 nbrs equivalent, uniform random)

| N | total ms | Throughput | vs. Fused-V2 |
|---|---|---|---|
| 100 K | 25.4 ms | 3.9 M/s | +265% |
| 1 M | 17.0 ms | 58.8 M/s | +48% |
| 10 M | 126.1 ms | 79.3 M/s | +64% |
| 50 M | 523.0 ms | 95.6 M/s | +73% |
| 100 M | 1 151.3 ms | 86.9 M/s | +73% |

At N = 100 K both modes are dominated by CUDA launch/init overhead (~23 ms for radius
vs ~91 ms for Fused-V2); the actual per-point compute is negligible at this scale.

---

## Cross-cloud mode benchmarks

Query points are drawn from the same uniform distribution as the tree cloud (different random seed).
All times in milliseconds, k = 30.  
Throughput = query points processed per second (N_query / normals_ms).

### Symmetric: N_tree = N_query (same cloud density)

| N_tree = N_query | Build tree | Build query | Ilist + normals | Query throughput | Fused-V2 (same-cloud) |
|---|---|---|---|---|---|
| 1 M | 28 ms | 4.6 ms | 23.1 ms | **43.3 M pts/s** | 44.7 M pts/s |
| 10 M | 51 ms | 29 ms | 208 ms | **48.2 M pts/s** | 50.4 M pts/s |
| 50 M | 163 ms | 142 ms | 1 007 ms | **49.6 M pts/s** | 54.1 M pts/s |

Cross-cloud overhead vs same-cloud Fused-V2:
- **Per-point throughput: 3–8% slower** — the cross interaction list and two-cloud build add modest overhead.
- **Total wall time** (tree build + query build + normals) is ~10–21% longer due to the extra query build step.

### Asymmetric: N_tree ≠ N_query

| N_tree | N_query | Build tree | Build query | Ilist + normals | Query throughput | Note |
|---|---|---|---|---|---|---|
| 10 M | 1 M | 52 ms | 4.3 ms | 86 ms | **11.6 M pts/s** | Tree 10× denser than query |

**Why 11.6 M pts/s instead of ~44 M pts/s?**  
When the tree is much denser than the query cloud, the rmax estimate (from tree median spacing) is smaller,
so tree leaves are smaller. A single query leaf (from the sparser 1 M cloud, leaf bbox ≈ 32 mm) overlaps
with ~6× more tree leaves than in the symmetric case. This inflates the interaction list and the
kNN search work proportionally.

**Guideline:** cross-cloud is most efficient when N_tree ≈ N_query or N_tree ≤ N_query.
If N_tree >> N_query (e.g. full scan vs. sparse sample), throughput degrades as ∝ (N_tree/N_query)^(2/3).

### Key findings

1. **Symmetric cross-cloud ≈ same-cloud Fused-V2** — for equal-density clouds the overhead is < 8%.
2. **Query build is fast** — for N_query = 1 M only 4–5 ms; for N_query = 10 M only 29 ms.
3. **Memory footprint** — both tree and query structures live on GPU simultaneously; peak memory ≈ (N_tree + N_query) × 77 B/pt, plus the cross interaction list.
4. **--include-query** — negligible runtime difference (one extra branch per point in register phase).

---

## Real-scan benchmark

A real LIDAR scan (structured ground + facade):  
N = 14 329 227, k = 30, Fused-V2 + stddev:

```
Z-tree built:      55.7 ms
Normals computed: 188.9 ms  (75.9 M pts/s)  [+stddev]
```

Real structured scan data runs **~55% faster** than uniform random at similar N,
because spatial clustering reduces the number of leaf–leaf interaction pairs.

---

## Mixed mode (radius + kNN), radius = 5 cm, k = 30

Mixed mode (`--mixed --radius 0.05 30`): per point, use **all** neighbours within
5 cm when there are ≥ k, otherwise expand the search until k = 30 are found.
Measured on Windows native (CUDA 13.3, MSVC), throughput = normals kernel only,
median of 3 runs. Synthetic clouds are uniform random at a fixed ~2 cm spacing
(≈ 65 neighbours inside a 5 cm sphere); the real LIDAR cloud is the same scan as above.

| Dataset | N | mixed M/s | radius M/s | kNN M/s |
|---|---|---|---|---|
| synthetic | 1 M | 44.8 | 55.8 | 43.0 |
| synthetic | 5 M | 52.2 | 72.6 | 51.9 |
| synthetic | 10 M | 52.0 | 71.6 | 51.2 |
| **real LIDAR** | 14.34 M | **38.2** | 59.8 | 76.5 |

**Interpretation:** mixed mode does *strictly more work* than either pure mode —
it maintains the k-nearest heap **and** accumulates the sphere covariance in the
same pass, and its interaction-list traversal must reach `max(radius, kth-NN
distance)`. On uniform clouds (sphere holds > k points almost everywhere) it
tracks kNN speed, with radius mode faster because it carries no heap. On the
structured real scan, pure kNN is fastest (the heap fills and the walk terminates
early), pure radius is intermediate, and mixed pays for both — the cost of
guaranteeing "all points in radius, but never fewer than k".

---

## std_dev overhead

`--stddev` adds `sqrtf(l1)` per point after the already-computed eigenvalue.
Measured overhead across all N:

| N | Without stddev | With stddev | Overhead |
|---|---|---|---|
| 1 M | 23.9 ms | 23.6 ms | < 1% (noise) |
| 10 M | 207.4 ms | 207.1 ms | < 0.2% (noise) |
| 50 M | 917.0 ms | 919.5 ms | < 0.3% (noise) |
| 100 M | 1 980.9 ms | 1 993.9 ms | < 0.7% (noise) |

**Conclusion: std_dev is free.** The `sqrtf` is compute-bound and executes in parallel
with the normal-write memory traffic. The extra 4 bytes/point write is negligible
against the 12 bytes/point already written for normals.

---

## PCA shape descriptors (`--stats`) overhead

`--stats` (mixed mode) writes `PCA_STATS_STRIDE` = 6 floats/point in input order
(eigenvalue_norm_min/max, pca_diameter, point_count, shape_id, angle_of_incidence),
filled in the same mixed pass as the normals. Measured on a synthetic 10 M-point
uniform cloud (~2 cm spacing, ≈ 65 neighbours in the 5 cm sphere), RTX 5070 /
CUDA 13.3, GPU kernel time, min of 2:

| Mode | Time | Throughput |
|---|--:|--:|
| mixed normals (`--mixed --radius 0.05 30`) | 192 ms | 52.2 M pts/s |
| mixed + `--stats` | 277 ms | 36.1 M pts/s |

The shape descriptors reuse the eigenvalues already computed for the normal, so the
~1.45× cost is mostly the extra 6 floats/point of output traffic (vs 3 for the
normal). Still a single pass — but, unlike `--stddev` (free), a measurable add-on.

---

## Memory Model

| Mode | Bytes / point | Max N on 11.9 GB (95% usable) |
|---|---|---|
| Classic (k=30) | ~313 B | ~41 M |
| Fused-V2 (k=30) | ~73 B | ~176 M |
| Fused-V2 + stddev | ~77 B | ~166 M |
| **Radius** (any radius) | **~73 B** | **~176 M** |
| Radius + stddev | ~77 B | ~166 M |

Radius mode has **identical peak memory to Fused-V2** — no kNN index array, no heap registers
stored to device. Maximum N is the same regardless of the chosen radius.

**Fused-V2 + stddev peak breakdown (per point):**

| Buffer | Bytes / point |
|---|---|
| pos_sorted (GPU) | 12 |
| morton_order + node tree + splitters | ~5 |
| Interaction list (~25 entries/leaf × 8 B / 32 pts/leaf) | ~6 |
| normals_out (3 floats) | 12 |
| stddev_out (1 float) | 4 |
| sort_tmp during build (peak) | ~38 |
| **Peak total** | **~77** |

With stddev enabled, maximum N drops from ~176 M to ~166 M on 11.9 GB VRAM.

---

## Algorithm: 3-Level Interaction List

The leaf interaction list is built via a 3-level hierarchy:

1. **Super-group level** (~2 000 super-groups): dense all-pairs matrix (~4 M entries, constant size)
2. **Group level** (ngroups = N/2 048): sparse group interaction list via `KnnNode2NodeCountInsert` (super→group)
3. **Leaf level** (nleaves = N/32): sparse leaf interaction list via `KnnNode2NodeCountInsert` (group→leaf)

Key design choices:
- **G = 64** (leaves per group = blockDim): 100% thread utilisation in CountInsert kernels
- **No FindRmax**: per-leaf rmax set from `1.5 × cbrt(3k / 4πN)` (handles 3.4× density variation)
- **CUB DeviceSegmentedSort**: replaces per-block bitonic sort → faster at scale

---

## Comparison: V1 vs V2

Fused-V1 stores k neighbour positions in registers during the tree walk (129 regs/thread, ~22% SM occupancy).  
Fused-V2 stores only distances+IDs (76 regs/thread, ~39% SM occupancy), then re-reads positions from L2 cache for PCA.

At N ≥ 10 M, V2 is **5–6× faster** than V1 due to better occupancy.  
V2 is the default for all `compute_normals()` calls.

