#!/usr/bin/env python3
"""
test_normals.py – interactive test tool for pca_normals

Works on both WSL/Linux and native Windows Python.

Usage:
  python3 tools/test_normals.py                      # built-in geometry tests
  python3 tools/test_normals.py mycloud.bin          # test your own point cloud
  python3 tools/test_normals.py --binary /path/to/pca_normals mycloud.bin

Built-in tests:
  flat_plane    – N points on z=0 (+ noise), expected normal: (0,0,1)
  sphere        – N points on unit sphere,   expected normal: radial outward
  three_planes  – three axis-aligned planes in one cloud

Install numpy if missing:
  sudo apt install python3-numpy    # WSL / Ubuntu
  pip install numpy                 # Windows
"""

import argparse
import os
import subprocess
import sys
import tempfile

# Ensure UTF-8 output on Windows (avoids cp1252 encoding errors)
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

try:
    import numpy as np
except ImportError:
    print("ERROR: numpy not found.")
    print("  WSL/Linux:  sudo apt install python3-numpy")
    print("  Windows:    pip install numpy")
    sys.exit(1)


# ---------------------------------------------------------------------------
#  Platform abstraction
#  On Windows: binary lives in WSL → call via  wsl <wsl-path> <args>
#              temp files go to Windows %TEMP%, accessible from WSL as /mnt/…
#  On Linux/WSL: call binary directly, use /tmp/ for temp files
# ---------------------------------------------------------------------------

IS_WINDOWS = sys.platform == "win32"

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)


def win_to_wsl(path):
    """Convert  C:\\foo\\bar  →  /mnt/c/foo/bar"""
    path = path.replace("\\", "/")
    if len(path) >= 2 and path[1] == ":":
        drive = path[0].lower()
        path = f"/mnt/{drive}" + path[2:]
    return path


def find_binary(hint=None):
    """
    Return (binary_cmd, wsl_binary_path).
    binary_cmd  = list prefix to prepend to the subprocess call
                  []        on Linux/WSL  (call binary directly)
                  ["wsl"]   on Windows    (call via wsl)
    wsl_binary_path = absolute path as WSL sees it (used as the actual executable arg)
    """
    candidates_win = [
        os.path.join(PROJECT_DIR, "build_wsl", "pca_normals"),
        os.path.join(PROJECT_DIR, "build",     "pca_normals"),
    ]
    candidates_lnx = [
        os.path.join(PROJECT_DIR, "build_wsl", "pca_normals"),
        os.path.join(PROJECT_DIR, "build",     "pca_normals"),
        "/usr/local/bin/pca_normals",
    ]

    if hint:
        if IS_WINDOWS:
            # hint can be a Windows or WSL path
            win_path = hint if not hint.startswith("/mnt/") else None
            wsl_path = win_to_wsl(hint) if win_path else hint
            # check existence via wsl
            r = subprocess.run(["wsl", "test", "-f", wsl_path])
            if r.returncode == 0:
                return ["wsl"], wsl_path
            raise FileNotFoundError(f"Binary not found in WSL: {wsl_path}")
        else:
            if os.path.isfile(hint):
                return [], hint
            raise FileNotFoundError(f"Binary not found: {hint}")

    if IS_WINDOWS:
        for win_path in candidates_win:
            wsl_path = win_to_wsl(win_path)
            r = subprocess.run(["wsl", "test", "-f", wsl_path],
                               capture_output=True)
            if r.returncode == 0:
                return ["wsl"], wsl_path
        raise FileNotFoundError(
            "pca_normals not found in WSL.\n"
            "Build it first in WSL:  cd build_wsl && ninja pca_normals\n"
            "Or pass --binary C:\\path\\to\\pca_normals"
        )
    else:
        for p in candidates_lnx:
            if os.path.isfile(p):
                return [], p
        raise FileNotFoundError(
            "pca_normals binary not found.\n"
            "Build it first:  cd build_wsl && ninja pca_normals\n"
            "Or pass --binary /path/to/pca_normals"
        )


def make_temp_paths():
    """
    Return (win_in, win_out, wsl_in, wsl_out).
    On Linux, win_* == wsl_* (same path).
    On Windows, win_* are Windows paths, wsl_* are the /mnt/… equivalents.
    """
    tmp = tempfile.gettempdir()
    win_in  = os.path.join(tmp, "pca_test_in.bin")
    win_out = os.path.join(tmp, "pca_test_out.bin")
    if IS_WINDOWS:
        wsl_in  = win_to_wsl(win_in)
        wsl_out = win_to_wsl(win_out)
    else:
        wsl_in, wsl_out = win_in, win_out
    return win_in, win_out, wsl_in, wsl_out


def input_path_for_binary(path):
    """Convert a user-supplied path to the form the binary (in WSL) expects."""
    if IS_WINDOWS:
        return win_to_wsl(os.path.abspath(path))
    return os.path.abspath(path)

def output_path_for_binary(path):
    if IS_WINDOWS:
        return win_to_wsl(os.path.abspath(path))
    return os.path.abspath(path)


# ---------------------------------------------------------------------------
#  Run pca_normals
# ---------------------------------------------------------------------------

def run_pca_normals(cmd_prefix, binary_path, pts, k=30, stddev=False):
    """
    Run pca_normals on an (N,3) float32 array.
    Returns (N,3) float32 normals (and optionally (N,) float32 stddev) in input order.
    With stddev=True, returns (normals, stddev_array).
    """
    win_in, win_out, wsl_in, wsl_out = make_temp_paths()
    try:
        pts.astype(np.float32).tofile(win_in)

        cmd = cmd_prefix + [binary_path, wsl_in, wsl_out, str(k)]
        if stddev:
            cmd.append("--stddev")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.stdout.strip():
            print(result.stdout.strip())
        if result.returncode != 0:
            print("STDERR:", result.stderr)
            raise RuntimeError(f"pca_normals exited with code {result.returncode}")

        if stddev:
            data = np.fromfile(win_out, dtype=np.float32).reshape(-1, 7)
            return data[:, 3:6], data[:, 6]
        else:
            data = np.fromfile(win_out, dtype=np.float32).reshape(-1, 6)
            return data[:, 3:]
    finally:
        for p in (win_in, win_out):
            if os.path.exists(p):
                os.unlink(p)


# ---------------------------------------------------------------------------
#  Angle metric
# ---------------------------------------------------------------------------

def angle_errors_deg(normals, reference):
    """Unsigned angle (0–90°) between each normal and its reference."""
    dots = np.clip(np.abs((normals * reference).sum(axis=1)), 0.0, 1.0)
    return np.degrees(np.arccos(dots))


def print_stats(label, angles):
    ok = (angles < 5.0).sum()
    status = "OK" if angles.max() < 5.0 else "WARN"
    print(f"  {label:22s}  mean={angles.mean():5.2f}°  "
          f"max={angles.max():5.2f}°  "
          f"<5°: {ok}/{len(angles)}  {status}")


# ---------------------------------------------------------------------------
#  Built-in test geometries
# ---------------------------------------------------------------------------

def test_flat_plane(cmd, binary, k=30, N=10_000, seed=42):
    """Points on z=0 plane + small noise.  Expected normal: (0,0,1)."""
    print("\n--- test: flat plane ---")
    rng = np.random.default_rng(seed)
    pts = np.column_stack([
        rng.uniform(-5, 5, N),
        rng.uniform(-5, 5, N),
        rng.uniform(-5e-4, 5e-4, N),
    ]).astype(np.float32)

    normals = run_pca_normals(cmd, binary, pts, k)
    ref = np.zeros_like(normals); ref[:, 2] = 1.0
    angles = angle_errors_deg(normals, ref)
    print_stats("angle to (0,0,1)", angles)
    return angles.max() < 5.0


def test_sphere(cmd, binary, k=30, N=10_000, seed=7):
    """Points on unit sphere.  Expected normal: radial outward."""
    print("\n--- test: unit sphere ---")
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((N, 3))
    pts = (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)
    pts += rng.uniform(-5e-4, 5e-4, pts.shape).astype(np.float32)

    normals = run_pca_normals(cmd, binary, pts, k)
    ref = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    angles = angle_errors_deg(normals, ref)
    print_stats("angle to radial", angles)
    return angles.max() < 10.0


def test_three_planes(cmd, binary, k=30, N=10_000, seed=99):
    """Three axis-aligned planes.  Each checked against its expected normal."""
    print("\n--- test: three perpendicular planes ---")
    rng = np.random.default_rng(seed)
    n_each = N // 3

    def plane_pts(fixed_axis, offset):
        p = rng.uniform(0, 1, (n_each, 3)).astype(np.float32)
        p[:, fixed_axis] = offset + rng.uniform(-5e-4, 5e-4, n_each).astype(np.float32)
        return p

    pts = np.concatenate([
        plane_pts(2, 0.0),   # z=0  → normal (0,0,1)
        plane_pts(0, 2.0),   # x=2  → normal (1,0,0)
        plane_pts(1, 4.0),   # y=4  → normal (0,1,0)
    ])
    normals = run_pca_normals(cmd, binary, pts, k)

    margin = 0.1
    ok = True
    for start, end, axis, label in [
        (0,       n_each,   2, "z-plane → (0,0,1)"),
        (n_each,  2*n_each, 0, "x-plane → (1,0,0)"),
        (2*n_each,3*n_each, 1, "y-plane → (0,1,0)"),
    ]:
        p = pts[start:end]
        n = normals[start:end]
        other = [i for i in range(3) if i != axis]
        mask = ((p[:, other[0]] > margin) & (p[:, other[0]] < 1 - margin) &
                (p[:, other[1]] > margin) & (p[:, other[1]] < 1 - margin))
        ref = np.zeros_like(n); ref[:, axis] = 1.0
        angles = angle_errors_deg(n[mask], ref[mask])
        print_stats(label, angles)
        ok &= (angles.max() < 5.0)
    return ok


# ---------------------------------------------------------------------------
#  Custom point cloud
# ---------------------------------------------------------------------------

def test_custom(cmd, binary, path, k=30):
    """Load a user-supplied .bin file (N×3 float32) and compute normals."""
    print(f"\n--- custom cloud: {path} ---")
    raw = np.fromfile(path, dtype=np.float32)
    if raw.size % 3 != 0:
        print(f"ERROR: file size ({raw.size} floats) not divisible by 3")
        return
    pts = raw.reshape(-1, 3)
    print(f"  {len(pts):,} points  (bounding box: "
          f"x=[{pts[:,0].min():.3f}, {pts[:,0].max():.3f}]  "
          f"y=[{pts[:,1].min():.3f}, {pts[:,1].max():.3f}]  "
          f"z=[{pts[:,2].min():.3f}, {pts[:,2].max():.3f}])")

    normals = run_pca_normals(cmd, binary, pts, k)

    lengths = np.linalg.norm(normals, axis=1)
    print(f"  normal length: min={lengths.min():.4f}  max={lengths.max():.4f}  "
          f"mean={lengths.mean():.4f}  (should be ~1.0)")

    # Save result alongside input
    base = path if not path.endswith(".bin") else path[:-4]
    out_path = base + "_normals.bin"
    np.concatenate([pts, normals], axis=1).astype(np.float32).tofile(out_path)
    print(f"  saved: {out_path}  (N×6 float32: x y z nx ny nz)")


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Test pca_normals with built-in geometries or a custom point cloud.\n"
                    "Works on both WSL/Linux and native Windows Python.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", nargs="?",
                        help="Custom .bin point cloud (N×3 float32). "
                             "If omitted, runs built-in geometry tests.")
    parser.add_argument("--binary", default=None,
                        help="Path to pca_normals binary (auto-detected if omitted).")
    parser.add_argument("-k", type=int, default=30,
                        help="Number of nearest neighbours (default: 30).")
    parser.add_argument("-N", type=int, default=10_000,
                        help="Points per built-in test geometry (default: 10000).")
    args = parser.parse_args()

    platform_str = "Windows (calling binary via wsl)" if IS_WINDOWS else "Linux / WSL"
    print(f"Platform: {platform_str}")

    try:
        cmd, binary = find_binary(args.binary)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        sys.exit(1)
    print(f"Binary:   {binary}\n")

    if args.input:
        test_custom(cmd, binary, args.input, k=args.k)
    else:
        results = [
            ("flat_plane",   test_flat_plane(cmd,   binary, k=args.k, N=args.N)),
            ("sphere",       test_sphere(cmd,       binary, k=args.k, N=args.N)),
            ("three_planes", test_three_planes(cmd, binary, k=args.k, N=args.N)),
        ]
        print("\n=== summary ===")
        all_ok = True
        for name, ok in results:
            print(f"  {name:20s}  {'PASS' if ok else 'FAIL'}")
            all_ok &= ok
        print()
        sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
