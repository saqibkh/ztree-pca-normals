#!/bin/bash
# Benchmark sweep across N values for k-NN and radius modes.
# Run from build_wsl: ../tools/run_bench_sweep.sh

BENCH="$(dirname "$0")/../build_wsl/benchmark"
ITERS=3

echo "================================================================"
echo " ztree-pca-normals  --  Benchmark Sweep"
echo " GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo unknown)"
echo "================================================================"

for N in 100000 1000000 10000000 50000000 100000000; do
    echo ""
    echo "================================================================"
    echo "  N = $N"
    echo "================================================================"
    "$BENCH" "$N" 30 "$ITERS" 2>&1 | \
        grep -v '^\[ZTreeGPU\] N=' | \
        grep -v '^Generating' | \
        grep -v '^Correctness' | \
        grep -v '^Warm-up' | \
        grep -v '^  classic\|^  fused\|^  Radius r_'
done
