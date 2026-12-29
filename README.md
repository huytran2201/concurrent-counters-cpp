# Concurrent Counters: C++20 Synchronization, Verification & Scalability Suite

A modular C++20 implementation, 5-tier verification suite, and multi-metric scalability benchmark studying **27 concurrent counter variants** across **6 architectural paradigms** on shared-memory multicore processors.

---

## Repository Structure

```text
.
├── CMakeLists.txt                       # C++20 CMake build configuration (Release, TSan, Google Benchmark)
├── Makefile                             # Developer shortcuts (build, test, tsan, bench, gbench, plots)
├── include/
│   └── counters/
│       ├── common.hpp                   # ICounter interface, alignas(64) constants, _mm_pause(), TLS PRNG & telemetry
│       ├── group0_baselines.hpp         # Single-thread ceiling & unsynchronized data-race control
│       ├── group1_blocking_locks.hpp    # OS blocking primitives: std::mutex (futex) & std::shared_mutex
│       ├── group2_spinlocks.hpp         # TAS (atomic_flag), TTAS, TTAS+Backoff, Ticket FIFO, MCS Queue Lock
│       ├── group3_atomics_cas.hpp       # fetch_add (seq_cst/acq_rel/relaxed) & CAS (weak/strong + sleep/yield/pause)
│       ├── group4_combining_networks.hpp# Flat Combining, Software Combining Tree, Bitonic Counting Net, Reactive Sync
│       ├── group5_sharded_approximate.hpp# Striped (Unpadded vs 64B), TLS Exact, OSTEP Sloppy, Folly CachedInt, Probabilistic
│       └── registry.hpp                 # Unified factory instantiating all concurrent counter variants
├── tests/
│   └── test_correctness.cpp             # 5-tier correctness suite (final state, monotonicity, ticket bijection, error bounds, TSan)
├── benchmarks/
│   ├── bench_suite.cpp                  # 7-metric scalability & Linux getrusage scheduler telemetry engine
│   └── bench_google.cpp                 # Independent Google Benchmark cross-validation suite
└── scripts/
    ├── run_experiments.sh               # End-to-end build, verification, benchmark, and figure pipeline
    └── generate_plots.py                # Matplotlib analytical figure generator (PDF & PNG)
```

---

## Implemented Synchronization Paradigms

| Group | Variants | Progress Guarantee | Exactness | Ticket Allocation |
| :--- | :--- | :--- | :--- | :--- |
| **0. Baselines** | `SingleThread_NoSync`, `Naive_Unsynchronized` | Sequential / UB | Reference / Lost Updates | N/A |
| **1. OS Blocking Locks** | `StdMutex_Lock`, `StdSharedMutex_RWLock` | Blocking (OS `futex`) | Exact | Yes |
| **2. Spinlocks** | `TAS`, `TTAS`, `TTAS + ExpBackoff`, `Ticket FIFO`, `MCS Queue` | Blocking (Spin / FIFO) | Exact | Yes |
| **3. Hardware Atomics** | `fetch_add` (`seq_cst`, `acq_rel`, `relaxed`), `CAS` (`strong`, `weak`, `sleep_for`, `yield`, `_mm_pause`) | Wait-free (`fetch_add`) / Lock-free (`CAS`) | Exact | Yes |
| **4. Combining & Networks** | `FlatCombining_SPAA10`, `SoftwareCombiningTree`, `BitonicCountingNetwork_W8`, `Reactive_AdaptiveSync` | Blocking (Combiner) / Lock-free | Exact | Yes (except Reactive) |
| **5. Sharded & Approximate** | `Striped` (`Unpadded` vs `alignas(64)`), `ThreadLocal_Exact`, `Sloppy_OSTEP`, `ThreadCachedInt_Folly`, `Probabilistic_Scale64` | Wait-free / Local Lock | Exact or Bounded ($\le P \cdot S$) | No |

---

## Quick Start

### Prerequisites
- **Compiler:** GCC 13+ or Clang 16+ with C++20 and `pthread` support (`ThreadSanitizer` recommended on Linux/WSL2)
- **Build System:** CMake 3.16+
- **Plotting (Optional):** Python 3.10+ with `numpy`, `pandas`, `matplotlib`

### 1. Build & Run 5-Tier Correctness Verification
```bash
# Release build (-O3 -march=native)
cmake -B build_release -DCMAKE_BUILD_TYPE=Release -DENABLE_TSAN=OFF -DFETCH_GBENCH=OFF
cmake --build build_release -j$(nproc)
./build_release/test_correctness results/correctness_report.csv

# ThreadSanitizer build (-fsanitize=thread)
cmake -B build_tsan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENABLE_TSAN=ON -DENABLE_GBENCH=OFF
cmake --build build_tsan --target test_correctness -j$(nproc)
TSAN_OPTIONS="halt_on_error=1:second_deadlock_stack=1" ./build_tsan/test_correctness
```

### 2. Run Multi-Metric Scalability Benchmarks & Generate Plots
```bash
./build_release/bench_suite --exp all --trials 5 --out results
python3 scripts/generate_plots.py results
```

### 3. Optional Google Benchmark Cross-Validation
Pass `-DFETCH_GBENCH=ON` during CMake configuration if Google Benchmark is not already installed on the system:
```bash
cmake -B build_release -DCMAKE_BUILD_TYPE=Release -DENABLE_GBENCH=ON -DFETCH_GBENCH=ON
cmake --build build_release --target bench_google -j$(nproc)
./build_release/bench_google --benchmark_min_time=0.05s --benchmark_out=results/gbench_results.json --benchmark_out_format=json
```
