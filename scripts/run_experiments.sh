#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BUILD_REL="${BUILD_REL:-build_release}"
BUILD_TSAN="${BUILD_TSAN:-build_tsan}"
OUT_DIR="${OUT_DIR:-results}"
TRIALS="${TRIALS:-5}"
JOBS="$(nproc 2>/dev/null || echo 4)"

mkdir -p "$OUT_DIR"

echo "[1/5] Building Release targets (-O3 -march=native)..."
cmake -B "$BUILD_REL" -DCMAKE_BUILD_TYPE=Release -DENABLE_TSAN=OFF -DENABLE_GBENCH=ON
cmake --build "$BUILD_REL" -j"$JOBS"

echo "[2/5] Running 5-Tier Correctness Verification (Release)..."
"./$BUILD_REL/test_correctness" "$OUT_DIR/correctness_report.csv" | tee "$OUT_DIR/correctness_release.log"

echo "[3/5] Building & Running ThreadSanitizer (-fsanitize=thread) Verification..."
cmake -B "$BUILD_TSAN" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENABLE_TSAN=ON -DENABLE_GBENCH=OFF
cmake --build "$BUILD_TSAN" --target test_correctness -j"$JOBS"
TSAN_OPTIONS="halt_on_error=1:second_deadlock_stack=1" "./$BUILD_TSAN/test_correctness" | tee "$OUT_DIR/correctness_tsan.log"

echo "[4/5] Running 7-Metric Scalability & OS Telemetry Benchmarks..."
"./$BUILD_REL/bench_suite" --exp all --trials "$TRIALS" --out "$OUT_DIR"

if [[ -x "./$BUILD_REL/bench_google" ]]; then
    echo "[4b/5] Running Google Benchmark Cross-Validation..."
    "./$BUILD_REL/bench_google" --benchmark_min_time=0.05s \
        --benchmark_out="$OUT_DIR/gbench_results.json" \
        --benchmark_out_format=json | tee "$OUT_DIR/gbench_console.log"
fi

echo "[5/5] Generating Analytical Figures..."
python3 scripts/generate_plots.py "$OUT_DIR"

echo "Done! All empirical artifacts written to $OUT_DIR/"
