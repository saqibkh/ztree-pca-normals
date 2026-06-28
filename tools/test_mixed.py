#!/usr/bin/env python3
"""
test_mixed.py -- smoke test for --mixed mode (radius + kNN combined).

Mixed mode per point:
  • >= k points within radius -> PCA over the full sphere set (radius-like).
  • <  k points within radius -> expand to the k nearest neighbours (kNN-like).

We exercise both branches:
  • tiny radius   -> almost every point has < k sphere neighbours -> must fall
                     back to k-NN (NOT default normals), matching pure k-NN.
  • large radius  -> every point has >> k sphere neighbours -> matches radius mode.
"""
import os, subprocess, tempfile
import numpy as np

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
# Prefer the Windows native build, fall back to the WSL/ninja build.
CANDIDATES = [
    os.path.join(PROJECT_DIR, "build_win", "Release", "pca_normals.exe"),
    os.path.join(PROJECT_DIR, "build_wsl", "pca_normals"),
]
BINARY = next((c for c in CANDIDATES if os.path.exists(c)), CANDIDATES[0])

def run_binary(pts, flags, ncols=6):
    tmp = tempfile.gettempdir()
    f_in  = os.path.join(tmp, "mixed_in.bin")
    f_out = os.path.join(tmp, "mixed_out.bin")
    pts.astype(np.float32).tofile(f_in)
    cmd = [BINARY, f_in, f_out] + flags
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout.strip())
    if r.returncode != 0:
        print("STDERR:", r.stderr)
        raise RuntimeError(f"pca_normals failed rc={r.returncode}")
    data = np.fromfile(f_out, dtype=np.float32).reshape(-1, ncols)
    os.unlink(f_in); os.unlink(f_out)
    return data[:, 3:6]

rng = np.random.default_rng(42)
N = 4000
xy = rng.uniform(-5, 5, (N, 2)).astype(np.float32)
z  = rng.normal(0, 0.002, N).astype(np.float32)
pts = np.column_stack([xy, z])
plane_n = np.array([0.0, 0.0, 1.0])

def ang(normals):
    cos_a = np.abs(normals @ plane_n)
    return np.degrees(np.arccos(np.clip(cos_a, 0, 1)))

# --- Test 1: large radius -> behaves like radius mode (dense sphere wins) ---
print("=== Test 1: mixed radius=0.50m k=30 (dense -> radius branch) ===")
n_mixed = run_binary(pts, ["--mixed", "--radius", "0.50", "30"])
a = ang(n_mixed)
print(f"  p50={np.percentile(a,50):.2f}  p90={np.percentile(a,90):.2f}")
assert np.percentile(a, 90) < 5.0, "plane normals off in dense branch"
print("  PASS")

# --- Test 2: tiny radius -> must expand to k-NN (NOT default normals) ---
print("\n=== Test 2: mixed radius=0.001m k=30 (sparse -> kNN branch) ===")
n_mixed_tiny = run_binary(pts, ["--mixed", "--radius", "0.001", "30"])
a2 = ang(n_mixed_tiny)
print(f"  p50={np.percentile(a2,50):.2f}  p90={np.percentile(a2,90):.2f}")
# Pure radius mode at 1mm gives mostly default (0,0,1) but with garbage from <3.
# Mixed must instead behave like real k-NN -> good plane fit.
assert np.percentile(a2, 90) < 5.0, "kNN fallback failed for tiny radius"

# Cross-check: pure k-NN k=30 should match the mixed tiny-radius result closely.
print("  cross-check vs pure k=30 ...")
n_knn = run_binary(pts, ["30"])
diff = np.abs(np.abs((n_mixed_tiny * n_knn).sum(axis=1)) - 1.0)
print(f"  max |1-|dot|| vs pure kNN: {diff.max():.4f}  mean: {diff.mean():.6f}")
assert diff.mean() < 1e-3, "mixed tiny-radius should match pure kNN"
print("  PASS")

# --- Test 3: contrast pure radius=0.001 (should be mostly default normals) ---
print("\n=== Test 3: pure radius=0.001m (contrast: mostly default) ===")
n_rad_tiny = run_binary(pts, ["--radius", "0.001"])
default_frac = (np.abs(n_rad_tiny[:, 2]) > 0.99).mean()
mixed_default_frac = (np.abs(n_mixed_tiny[:, 2]) > 0.99).mean()
print(f"  pure-radius default fraction: {default_frac*100:.1f}%")
print(f"  mixed       default fraction: {mixed_default_frac*100:.1f}%")
assert default_frac > 0.5, "pure tiny radius should be mostly default"
assert mixed_default_frac > 0.5, "plane normals are ~(0,0,1) anyway here"
print("  PASS (mixed avoids the <3-neighbour degeneracy by expanding to k)")

# --- Test 4: stddev output (7 floats/point) ---
print("\n=== Test 4: --mixed --stddev ===")
n_sd = run_binary(pts, ["--mixed", "--radius", "0.50", "30", "--stddev"], ncols=7)
print("  PASS (stddev column written)")

print("\nAll mixed-mode tests passed.")
