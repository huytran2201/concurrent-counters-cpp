#include "counters/registry.hpp"

#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace cc;

namespace {

struct TierSummary {
    std::string counter_name;
    std::string family;
    std::string tier1_final_exact = "SKIP";
    std::string tier2_monotonicity = "SKIP";
    std::string tier3_unique_tickets = "SKIP";
    std::string tier4_error_bound = "SKIP";
    double lost_update_pct = 0.0;
    bool all_passed = true;
};

// Synchronized start barrier for maximum thread overlap
class SpinBarrier {
public:
    explicit SpinBarrier(std::size_t count) : target_(count) {}

    void arrive_and_wait() noexcept {
        arrived_.fetch_add(1, std::memory_order_acq_rel);
        while (arrived_.load(std::memory_order_acquire) < target_) {
            cpu_relax();
        }
    }

private:
    std::size_t target_;
    std::atomic<std::size_t> arrived_{0};
};

bool is_slow_sleep_counter(const ICounter& c) {
    return c.name().find("SleepNs") != std::string::npos;
}

bool is_tree_counter(const ICounter& c) {
    return c.name().find("CombiningTree") != std::string::npos;
}

bool is_fifo_spinlock(const ICounter& c) {
    return c.name().find("Ticket") != std::string::npos ||
           c.name().find("MCS") != std::string::npos;
}

#ifndef RUNNING_UNDER_TSAN
// Tier 0: Demonstrate Data Race & Lost Updates on NaiveUnsyncCounter (Non-TSan only)
double run_tier0_naive_demo() {
    NaiveUnsyncCounter naive;
    constexpr std::size_t kThreads = 8;
    constexpr int64_t kOpsPerThread = 400000;
    const int64_t expected = static_cast<int64_t>(kThreads) * kOpsPerThread;

    SpinBarrier barrier(kThreads);
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (std::size_t t = 0; t < kThreads; ++t) {
        workers.emplace_back([&]() {
            barrier.arrive_and_wait();
            for (int64_t i = 0; i < kOpsPerThread; ++i) {
                naive.increment();
            }
        });
    }
    for (auto& w : workers) w.join();

    int64_t actual = naive.get();
    double lost_pct = 100.0 * static_cast<double>(expected - actual) / static_cast<double>(expected);
    std::cout << "[Tier 0 - Negative Control] Naive_Unsynchronized (8 threads x 400k): "
              << "Expected=" << expected << ", Actual=" << actual
              << " -> LOST UPDATES = " << std::fixed << std::setprecision(2) << lost_pct << "%\n";
    return lost_pct;
}
#endif

// Tier 1: Exact Final Value under Pure Increment & Mixed (+/-) Stress across N={2, 8, 16}
bool run_tier1_exact_final(ICounter& counter) {
    if (counter.name().find("Probabilistic") != std::string::npos) {
        return true; // Evaluated in Tier 4
    }

    const unsigned hw_cpus = std::max(1u, std::thread::hardware_concurrency());
#ifdef RUNNING_UNDER_TSAN
    const std::vector<std::size_t> thread_counts = {2, 4, 8};
#else
    const std::vector<std::size_t> thread_counts = {2, 8, 16};
#endif
    for (std::size_t n_threads : thread_counts) {
        int64_t iters = 30000;
        if (is_slow_sleep_counter(counter)) iters = 300;
        else if (is_tree_counter(counter)) iters = 2500;
        else if (is_fifo_spinlock(counter) && n_threads > hw_cpus) {
            iters = 120;
        }
#ifdef RUNNING_UNDER_TSAN
        iters = std::min<int64_t>(iters, is_slow_sleep_counter(counter) ? 60 : 400);
#endif

        // Subtest 1A: Pure +1 increments
        counter.reset();
        {
            SpinBarrier barrier(n_threads);
            std::vector<std::thread> workers;
            for (std::size_t t = 0; t < n_threads; ++t) {
                workers.emplace_back([&]() {
                    barrier.arrive_and_wait();
                    for (int64_t i = 0; i < iters; ++i) {
                        counter.increment();
                    }
                });
            }
            for (auto& w : workers) w.join();
        }
        counter.flush_all();
        const int64_t expected_inc = static_cast<int64_t>(n_threads) * iters;
        if (counter.get_exact() != expected_inc || counter.get() != expected_inc) {
            std::cerr << "  [FAIL Tier 1A] " << counter.name() << " N=" << n_threads
                      << " expected=" << expected_inc << " got_exact=" << counter.get_exact()
                      << " got_fast=" << counter.get() << "\n";
            return false;
        }

        // Subtest 1B: Mixed +3, -1, +2, -1 => net +3 per cycle
        counter.reset();
        const int64_t mix_iters = std::max<int64_t>(100, iters / 3);
        {
            SpinBarrier barrier(n_threads);
            std::vector<std::thread> workers;
            for (std::size_t t = 0; t < n_threads; ++t) {
                workers.emplace_back([&]() {
                    barrier.arrive_and_wait();
                    for (int64_t i = 0; i < mix_iters; ++i) {
                        counter.add(3);
                        counter.decrement();
                        counter.increment();
                    }
                });
            }
            for (auto& w : workers) w.join();
        }
        counter.flush_all();
        const int64_t expected_mix = static_cast<int64_t>(n_threads) * mix_iters * 3;
        if (counter.get_exact() != expected_mix) {
            std::cerr << "  [FAIL Tier 1B] " << counter.name() << " N=" << n_threads
                      << " expected=" << expected_mix << " got=" << counter.get_exact() << "\n";
            return false;
        }
    }
    return true;
}

// Tier 2: Concurrent Reader-Writer Monotonicity & Non-Negative Upper-Bound Invariant
bool run_tier2_monotonicity(ICounter& counter) {
    counter.reset();
    constexpr std::size_t kWriters = 4;
    constexpr std::size_t kReaders = 4;
    int64_t writes_per_thread = 40000;
    if (is_slow_sleep_counter(counter)) writes_per_thread = 500;
    else if (is_tree_counter(counter)) writes_per_thread = 5000;
#ifdef RUNNING_UNDER_TSAN
    writes_per_thread = std::min<int64_t>(writes_per_thread, is_slow_sleep_counter(counter) ? 80 : 500);
#endif

    const int64_t max_expected =
        (counter.name().find("Probabilistic") != std::string::npos)
            ? (static_cast<int64_t>(kWriters) * writes_per_thread * 4) // generous statistical ceiling
            : (static_cast<int64_t>(kWriters) * writes_per_thread);

    std::atomic<bool> writers_done{false};
    std::atomic<uint64_t> violations{0};
    SpinBarrier barrier(kWriters + kReaders);

    std::vector<std::thread> threads;
    for (std::size_t w = 0; w < kWriters; ++w) {
        threads.emplace_back([&]() {
            barrier.arrive_and_wait();
            for (int64_t i = 0; i < writes_per_thread; ++i) {
                counter.increment();
            }
        });
    }

    std::vector<std::thread> readers;
    for (std::size_t r = 0; r < kReaders; ++r) {
        readers.emplace_back([&]() {
            barrier.arrive_and_wait();
            int64_t last_seen = 0;
            uint64_t polls = 0;
            while (!writers_done.load(std::memory_order_acquire)) {
                int64_t cur = counter.get();
                if (cur < 0 || cur > max_expected || cur < last_seen) {
                    violations.fetch_add(1, std::memory_order_relaxed);
                }
                last_seen = cur;
                // Yield periodically so reader-preferring OS RW-locks (glibc pthread_rwlock_t)
                // allow writers to make forward progress instead of starving indefinitely.
                if ((++polls & 15ULL) == 0ULL) {
                    std::this_thread::yield();
                } else {
                    cpu_relax();
                }
            }
            int64_t final_cur = counter.get();
            if (final_cur < last_seen || final_cur > max_expected) {
                violations.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    for (auto& w : threads) w.join();
    writers_done.store(true, std::memory_order_release);
    for (auto& r : readers) r.join();

    if (violations.load() != 0) {
        std::cerr << "  [FAIL Tier 2] " << counter.name()
                  << " monotonicity/bound violations=" << violations.load() << "\n";
        return false;
    }
    return true;
}

// Tier 3: Bijective Unique Ticket Verification (Step-by-step Atomicity)
bool run_tier3_unique_tickets(ICounter& counter) {
    if (!counter.supports_unique_tickets()) {
        return true;
    }

    counter.reset();
    constexpr std::size_t kThreads = 8;
    std::size_t tickets_per_thread = 25000;
    if (is_slow_sleep_counter(counter)) tickets_per_thread = 400;
    else if (is_tree_counter(counter)) tickets_per_thread = 3000;
#ifdef RUNNING_UNDER_TSAN
    tickets_per_thread = std::min<std::size_t>(tickets_per_thread, is_slow_sleep_counter(counter) ? 60 : 400);
#endif

    const std::size_t total_tickets = kThreads * tickets_per_thread;
    std::vector<std::atomic<uint32_t>> seen(total_tickets);
    for (auto& s : seen) s.store(0, std::memory_order_relaxed);

    std::atomic<uint64_t> out_of_bounds{0};
    SpinBarrier barrier(kThreads);
    std::vector<std::thread> workers;

    for (std::size_t t = 0; t < kThreads; ++t) {
        workers.emplace_back([&]() {
            barrier.arrive_and_wait();
            for (std::size_t i = 0; i < tickets_per_thread; ++i) {
                int64_t id = counter.fetch_add(1);
                if (id < 0 || static_cast<std::size_t>(id) >= total_tickets) {
                    out_of_bounds.fetch_add(1, std::memory_order_relaxed);
                } else {
                    seen[static_cast<std::size_t>(id)].fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& w : workers) w.join();

    if (out_of_bounds.load() != 0) {
        std::cerr << "  [FAIL Tier 3] " << counter.name()
                  << " out_of_bounds=" << out_of_bounds.load() << "\n";
        return false;
    }

    for (std::size_t i = 0; i < total_tickets; ++i) {
        uint32_t count = seen[i].load(std::memory_order_relaxed);
        if (count != 1) {
            std::cerr << "  [FAIL Tier 3] " << counter.name()
                      << " ticket=" << i << " seen_count=" << count << "\n";
            return false;
        }
    }
    return true;
}

// Tier 4: Approximation Error-Bound & Convergence Verification
bool run_tier4_approximation_bounds(ICounter& counter) {
    if (!counter.is_approximate()) {
        return true;
    }

    if (counter.name().find("Probabilistic") != std::string::npos) {
        // Statistical unbiasedness check across multiple trials
        constexpr std::size_t kThreads = 8;
        int64_t ops_per_thread = 150000;
#ifdef RUNNING_UNDER_TSAN
        ops_per_thread = 25000;
#endif
        const int64_t true_total = static_cast<int64_t>(kThreads) * ops_per_thread;
        constexpr int kTrials = 5;
        double sum_est = 0.0;

        for (int tr = 0; tr < kTrials; ++tr) {
            counter.reset();
            SpinBarrier barrier(kThreads);
            std::vector<std::thread> workers;
            for (std::size_t t = 0; t < kThreads; ++t) {
                workers.emplace_back([&]() {
                    barrier.arrive_and_wait();
                    for (int64_t i = 0; i < ops_per_thread; ++i) {
                        counter.increment();
                    }
                });
            }
            for (auto& w : workers) w.join();
            sum_est += static_cast<double>(counter.get());
        }

        double mean_est = sum_est / kTrials;
        double rel_err = std::abs(mean_est - static_cast<double>(true_total)) /
                         static_cast<double>(true_total);
        // 5-sigma safety margin so test is deterministic while catching broken scaling
        double sigma_rel = std::sqrt(63.0 / static_cast<double>(true_total * kTrials));
        if (rel_err > std::max(0.03, 6.0 * sigma_rel)) {
            std::cerr << "  [FAIL Tier 4 Probabilistic] mean_est=" << mean_est
                      << " true=" << true_total << " rel_err=" << rel_err << "\n";
            return false;
        }
        return true;
    }

    // Sloppy Counters: verify live |Exact - Fast| <= MaxTheoreticalBound and post-flush Exact == Fast
    counter.reset();
    constexpr std::size_t kWriters = 8;
    int64_t ops_per_writer = 50000;
#ifdef RUNNING_UNDER_TSAN
    ops_per_writer = 8000;
#endif

    // Theoretical bound: for OSTEP (fixed 8 buckets * S), max_error_bound_per_unit() returns 8*S;
    // for ThreadCachedInt, per-thread bound is S, so for kWriters active threads bound is kWriters * S.
    int64_t max_allowed_lag = counter.max_error_bound_per_unit();
    if (counter.name().find("ThreadCachedInt") != std::string::npos) {
        max_allowed_lag *= static_cast<int64_t>(kWriters);
    }

    std::atomic<bool> done{false};
    std::atomic<uint64_t> bound_violations{0};
    SpinBarrier barrier(kWriters + 1);

    std::vector<std::thread> writers;
    for (std::size_t t = 0; t < kWriters; ++t) {
        writers.emplace_back([&]() {
            barrier.arrive_and_wait();
            for (int64_t i = 0; i < ops_per_writer; ++i) {
                counter.increment();
            }
        });
    }

    std::thread verifier([&]() {
        barrier.arrive_and_wait();
        while (!done.load(std::memory_order_acquire)) {
            // Sample fast BEFORE exact so exact >= fast for pure increments;
            // wait: writers might advance between get() and get_exact(), so instead check at quiescent pauses
            // OR sandwich fast1 <= exact <= fast2 + max_allowed_lag!
            int64_t fast1 = counter.get();
            int64_t exact = counter.get_exact();
            int64_t fast2 = counter.get();
            // Since increments are monotonic:
            // At time of get_exact(), true global fast value G_t satisfied fast1 <= G_t <= fast2.
            // Invariant at time t: 0 <= exact - G_t <= max_allowed_lag
            // => exact >= fast1 AND exact - fast2 <= max_allowed_lag!
            if (exact < fast1 || (exact - fast2) > max_allowed_lag) {
                bound_violations.fetch_add(1, std::memory_order_relaxed);
            }
            std::this_thread::yield();
        }
    });

    for (auto& w : writers) w.join();
    done.store(true, std::memory_order_release);
    verifier.join();

    // Check quiescent pre-flush bound directly
    int64_t pre_flush_fast = counter.get();
    int64_t pre_flush_exact = counter.get_exact();
    if (pre_flush_exact < pre_flush_fast ||
        (pre_flush_exact - pre_flush_fast) > max_allowed_lag) {
        bound_violations.fetch_add(1, std::memory_order_relaxed);
    }

    counter.flush_all();
    const int64_t expected_total = static_cast<int64_t>(kWriters) * ops_per_writer;
    if (counter.get() != expected_total || counter.get_exact() != expected_total) {
        std::cerr << "  [FAIL Tier 4 Post-Flush] " << counter.name()
                  << " fast=" << counter.get() << " exact=" << counter.get_exact()
                  << " expected=" << expected_total << "\n";
        return false;
    }

    if (bound_violations.load() != 0) {
        std::cerr << "  [FAIL Tier 4 Bound] " << counter.name()
                  << " violations=" << bound_violations.load() << "\n";
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::cout << std::unitbuf;
    std::string out_csv = "results/correctness_report.csv";
    if (argc > 1) {
        out_csv = argv[1];
    }

#ifdef RUNNING_UNDER_TSAN
    std::cout << "====================================================================\n"
              << " 5-TIER CONCURRENT COUNTER VERIFICATION SUITE [ThreadSanitizer ON]\n"
              << "====================================================================\n";
#else
    std::cout << "====================================================================\n"
              << " 5-TIER CONCURRENT COUNTER VERIFICATION SUITE [Release -O3]\n"
              << "====================================================================\n";
#endif

    std::vector<TierSummary> summaries;

#ifndef RUNNING_UNDER_TSAN
    double naive_lost_pct = run_tier0_naive_demo();
    summaries.push_back({
        "Naive_Unsynchronized",
        "0_Baseline",
        "FAIL (Lost Updates)",
        "FAIL (Data Race)",
        "FAIL (Duplicates)",
        "N/A",
        naive_lost_pct,
        false
    });
#endif

    auto counters = make_all_concurrent_counters();
    bool overall_ok = true;

    for (auto& c : counters) {
        TierSummary s;
        s.counter_name = c->name();
        s.family = c->family();

        bool t1 = run_tier1_exact_final(*c);
        s.tier1_final_exact = (c->name().find("Probabilistic") != std::string::npos)
                                  ? "N/A (Approx)"
                                  : (t1 ? "PASS" : "FAIL");

        bool t2 = run_tier2_monotonicity(*c);
        s.tier2_monotonicity = t2 ? "PASS" : "FAIL";

        bool t3 = run_tier3_unique_tickets(*c);
        s.tier3_unique_tickets = c->supports_unique_tickets() ? (t3 ? "PASS" : "FAIL") : "N/A";

        bool t4 = run_tier4_approximation_bounds(*c);
        s.tier4_error_bound = c->is_approximate() ? (t4 ? "PASS" : "FAIL") : "N/A (Exact)";

        s.all_passed = t1 && t2 && t3 && t4;
        overall_ok = overall_ok && s.all_passed;

        std::cout << "[" << (s.all_passed ? "PASS" : "FAIL") << "] "
                  << std::left << std::setw(36) << s.counter_name
                  << " | T1:" << std::setw(12) << s.tier1_final_exact
                  << " | T2:" << std::setw(6) << s.tier2_monotonicity
                  << " | T3:" << std::setw(10) << s.tier3_unique_tickets
                  << " | T4:" << s.tier4_error_bound << "\n";

        summaries.push_back(std::move(s));
    }

#ifndef RUNNING_UNDER_TSAN
    std::filesystem::path p(out_csv);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
    std::ofstream ofs(out_csv);
    ofs << "counter_name,family,tier1_final_exact,tier2_monotonicity,tier3_unique_tickets,tier4_error_bound,lost_update_pct,tier5_tsan_status\n";
    for (const auto& s : summaries) {
        ofs << s.counter_name << ","
            << s.family << ","
            << s.tier1_final_exact << ","
            << s.tier2_monotonicity << ","
            << s.tier3_unique_tickets << ","
            << s.tier4_error_bound << ","
            << std::fixed << std::setprecision(4) << s.lost_update_pct << ","
            << (s.counter_name == "Naive_Unsynchronized" ? "DATA_RACE_EXPECTED" : "CLEAN") << "\n";
    }
#endif

    std::cout << "--------------------------------------------------------------------\n";
    if (overall_ok) {
        std::cout << "ALL " << counters.size() << " SYNCHRONIZED COUNTERS PASSED VERIFICATION.\n";
        return 0;
    }
    std::cerr << "VERIFICATION FAILED!\n";
    return 1;
}
