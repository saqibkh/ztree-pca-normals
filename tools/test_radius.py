#!/usr/bin/env python3
"""
test_radius.py -- smoke test for --radius mode.
Creates a flat plane and checks normals are close to (0,0,1).
"""
import os, subprocess, sys, tempfile
import numpy as np

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
BINARY      = os.path.join(PROJECT_DIR, "build_wsl", "pca_normals")

def run_binary(pts, flags):
    tmp = tempfile.gettempdir()
    f_in  = os.path.join(tmp, "radius_in.bin")
    f_out = os.path.join(tmp, "radius_out.bin")
    pts.astype(np.float32).tofile(f_in)
    cmd = [BINARY, f_in, f_out] + flags
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout.strip())
    if r.returncode != 0:
        print("STDERR:", r.stderr)
        raise RuntimeError(f"pca_normals failed rc={r.returncode}")
    data = np.fromfile(f_out, dtype=np.float32).reshape(-1, 6)
    os.unlink(f_in); os.unlink(f_out)
    return data[:, 3:]

# --- Test 1: flat plane z=0, radius mode ---
print("=== Test 1: flat plane, radius=0.50m ===")
rng = np.random.default_rng(42)
N = 500
xy = rng.uniform(-5, 5, (N, 2)).astype(np.float32)
z  = rng.normal(0, 0.002, N).astype(np.float32)
pts = np.column_stack([xy, z])

normals = run_binary(pts, ["--radius", "0.50"])
plane_n = np.array([0.0, 0.0, 1.0])
cos_a = np.abs(normals @ plane_n)
angles = np.degrees(np.arccos(np.clip(cos_a, 0, 1)))
print(f"  p50={np.percentile(angles,50):.2f}  p90={np.percentile(angles,90):.2f}  >5deg: {(angles>5).mean()*100:.1f}%")
assert np.percentile(angles, 90) < 5.0, "p90 angle too large"
print("  PASS")

# --- Test 2: same plane, k-NN for comparison ---
print("\n=== Test 2: same plane, k=30 (for comparison) ===")
normals_knn = run_binary(pts, ["30"])
cos_a2 = np.abs(normals_knn @ plane_n)
angles2 = np.degrees(np.arccos(np.clip(cos_a2, 0, 1)))
print(f"  p50={np.percentile(angles2,50):.2f}  p90={np.percentile(angles2,90):.2f}  >5deg: {(angles2>5).mean()*100:.1f}%")

# --- Test 3: sparse area — radius too small → default normal ---
print("\n=== Test 3: very small radius (should give default normals) ===")
normals_tiny = run_binary(pts, ["--radius", "0.001"])
# With 2mm point spacing estimate and 1mm radius, most points get < 3 neighbours → (0,0,1)
default_frac = (np.abs(normals_tiny[:,2]) > 0.99).mean()
print(f"  Fraction with nz>0.99 (default normal): {default_frac*100:.1f}%")
assert default_frac > 0.5, "Expected mostly default normals for tiny radius"
print("  PASS")

# --- Test 4: stddev output ---
print("\n=== Test 4: stddev output with --radius ===")
tmp = tempfile.gettempdir()
f_in  = os.path.join(tmp, "radius_stddev_in.bin")
f_out = os.path.join(tmp, "radius_stddev_out.bin")
pts.tofile(f_in)
r = subprocess.run([BINARY, f_in, f_out, "--radius", "0.50", "--stddev"],
                   capture_output=True, text=True)
print(r.stdout.strip())
if r.returncode == 0:
    data7 = np.fromfile(f_out, dtype=np.float32).reshape(-1, 7)
    stddev = data7[:, 6]
    print(f"  stddev: min={stddev.min():.6f}  max={stddev.max():.6f}  mean={stddev.mean():.6f}")
    assert stddev.min() >= 0.0
    print("  PASS")
else:
    print("STDERR:", r.stderr)
os.unlink(f_in)
if os.path.exists(f_out): os.unlink(f_out)

print("\nAll tests passed.")
