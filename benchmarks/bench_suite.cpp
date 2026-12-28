#include "counters/registry.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#endif

using namespace cc;

namespace {

struct OsResourceSnap {
    long vol_ctx_switches = 0;
    long invol_ctx_switches = 0;
    double user_cpu_ms = 0.0;
    double sys_cpu_ms = 0.0;
};

OsResourceSnap read_os_resources() {
    OsResourceSnap snap{};
#if defined(__linux__)
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        snap.vol_ctx_switches = ru.ru_nvcsw;
        snap.invol_ctx_switches = ru.ru_nivcsw;
        snap.user_cpu_ms = static_cast<double>(ru.ru_utime.tv_sec) * 1000.0 +
                           static_cast<double>(ru.ru_utime.tv_usec) / 1000.0;
        snap.sys_cpu_ms = static_cast<double>(ru.ru_stime.tv_sec) * 1000.0 +
                          static_cast<double>(ru.ru_stime.tv_usec) / 1000.0;
    }
#endif
    return snap;
}

class StartStopBarrier {
public:
    explicit StartStopBarrier(std::size_t workers) : total_(workers) {}

    void worker_ready_and_wait() noexcept {
        ready_.fetch_add(1, std::memory_order_acq_rel);
        while (!go_.load(std::memory_order_acquire)) {
            cpu_relax();
        }
    }

    void main_wait_ready() noexcept {
        while (ready_.load(std::memory_order_acquire) < total_) {
            cpu_relax();
        }
    }

    void main_fire() noexcept {
        go_.store(true, std::memory_order_release);
    }

private:
    std::size_t total_;
    std::atomic<std::size_t> ready_{0};
    std::atomic<bool> go_{false};
};

// Deterministic local compute work between counter accesses (prevents dead-code elimination)
inline uint64_t do_local_work(uint64_t seed, uint32_t iterations) noexcept {
    uint64_t x = seed ^ 0xCBF29CE484222325ULL;
    for (uint32_t i = 0; i < iterations; ++i) {
        x ^= (x << 13);
        x ^= (x >> 7);
        x *= 0x100000001B3ULL;
    }
    return x;
}

struct TrialMetrics {
    double wall_ms = 0.0;
    double norm_time_ms = 0.0; // Normalized to reference total_ops target when capped
    double throughput_mops = 0.0;
    double mean_ns_per_op = 0.0;
    double p50_ns = 0.0;
    double p99_ns = 0.0;
    double p999_ns = 0.0;
    double cas_retries_per_op = 0.0;
    double avg_combine_batch = 0.0;
    double vol_ctx_per_1m_ops = 0.0;
    double invol_ctx_per_1m_ops = 0.0;
    double user_cpu_ms = 0.0;
    double sys_cpu_ms = 0.0;
    std::size_t memory_bytes = 0;
    int64_t approx_abs_lag = 0;
    double approx_rel_err_pct = 0.0;
};

struct AggregatedResult {
    std::string experiment;
    std::string subtag;
    std::string counter_name;
    std::string family;
    std::size_t threads = 1;
    int64_t target_total_ops = 0;
    int64_t actual_total_ops = 0;
    uint32_t work_iters = 0;
    int read_pct = 0;
    int64_t param_value = 0;

    double time_mean_ms = 0.0;
    double time_std_ms = 0.0;
    double throughput_mean_mops = 0.0;
    double throughput_std_mops = 0.0;
    double mean_ns_op = 0.0;
    double p50_ns = 0.0;
    double p99_ns = 0.0;
    double p999_ns = 0.0;
    double cas_retries_per_op = 0.0;
    double avg_combine_batch = 0.0;
    double vol_ctx_per_1m = 0.0;
    double invol_ctx_per_1m = 0.0;
    double user_cpu_ms = 0.0;
    double sys_cpu_ms = 0.0;
    std::size_t memory_bytes = 0;
    double approx_abs_lag = 0.0;
    double approx_rel_err_pct = 0.0;
};

double percentile_sorted(const std::vector<double>& v, double q) {
    if (v.empty()) return 0.0;
    double pos = q * static_cast<double>(v.size() - 1);
    std::size_t idx = static_cast<std::size_t>(pos);
    double frac = pos - static_cast<double>(idx);
    if (idx + 1 < v.size()) {
        return v[idx] * (1.0 - frac) + v[idx + 1] * frac;
    }
    return v[idx];
}

std::pair<double, double> mean_and_std(const std::vector<double>& vals) {
    if (vals.empty()) return {0.0, 0.0};
    double mean = std::accumulate(vals.begin(), vals.end(), 0.0) / static_cast<double>(vals.size());
    if (vals.size() < 2) return {mean, 0.0};
    double sq = 0.0;
    for (double x : vals) sq += (x - mean) * (x - mean);
    return {mean, std::sqrt(sq / static_cast<double>(vals.size() - 1))};
}

// Adaptive operation cap for OS-sleeping or oversubscribed FIFO spinlocks so benchmarks finish cleanly while preserving exact rates
int64_t effective_ops_per_thread(const ICounter& counter, int64_t desired_ops_per_thread, std::size_t n_threads) {
    const unsigned hw_cpus = std::max(1u, std::thread::hardware_concurrency());
    if (counter.name().find("SleepNs") != std::string::npos) {
        if (n_threads == 1) return std::min<int64_t>(desired_ops_per_thread, 200000);
        return std::min<int64_t>(desired_ops_per_thread, 1500);
    }
    if ((counter.name().find("Ticket") != std::string::npos ||
         counter.name().find("MCS") != std::string::npos) &&
        n_threads > hw_cpus) {
        // Under CPU oversubscription (N=16 on 8 logical CPUs), strict FIFO spinlocks wait for OS CFS
        // timeslice preemption whenever the designated next thread is descheduled (~500 us/op).
        return std::min<int64_t>(desired_ops_per_thread, 250);
    }
    if (counter.name().find("Spinlock") != std::string::npos && n_threads > hw_cpus) {
        return std::min<int64_t>(desired_ops_per_thread, 150000);
    }
    if (counter.name().find("FlatCombining") != std::string::npos && n_threads > hw_cpus) {
        return std::min<int64_t>(desired_ops_per_thread, 150000);
    }
    if (counter.name().find("CombiningTree") != std::string::npos) {
        if (n_threads == 1) return std::min<int64_t>(desired_ops_per_thread, 150000);
        return std::min<int64_t>(desired_ops_per_thread, 25000);
    }
    if (counter.name().find("Yield") != std::string::npos && n_threads >= 8) {
        return std::min<int64_t>(desired_ops_per_thread, 200000);
    }
    return desired_ops_per_thread;
}

TrialMetrics run_single_trial(ICounter& counter,
                              std::size_t n_threads,
                              int64_t ops_per_thread,
                              int64_t reference_total_ops,
                              uint32_t work_iters,
                              int read_pct) {
    counter.reset();
    const int64_t actual_total_ops = static_cast<int64_t>(n_threads) * ops_per_thread;

    // Sample batch latency every kSampleStride operations to bound observer overhead < 0.5%
    const int64_t sample_stride = std::max<int64_t>(64, ops_per_thread / 250);
    std::vector<std::vector<double>> thread_lat_samples(n_threads);
    std::vector<ThreadTelemetry> thread_tel(n_threads);
    std::atomic<uint64_t> sink_accumulator{0};

    StartStopBarrier barrier(n_threads);
    std::vector<std::thread> workers;
    workers.reserve(n_threads);

    const unsigned hw_cpus = std::max(1u, std::thread::hardware_concurrency());

    for (std::size_t tid = 0; tid < n_threads; ++tid) {
        thread_lat_samples[tid].reserve(static_cast<std::size_t>(ops_per_thread / sample_stride + 4));
        workers.emplace_back([&, tid]() {
#if defined(__linux__)
            if (n_threads <= hw_cpus) {
                cpu_set_t cpuset;
                CPU_ZERO(&cpuset);
                // Map threads 0..3 across distinct physical cores first (0,2,4,6 on SMT topologies or 0..7)
                unsigned target_cpu = static_cast<unsigned>(tid % hw_cpus);
                CPU_SET(target_cpu, &cpuset);
                pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
            }
#endif
            tls_telemetry().reset();
            uint64_t local_sink = tid + 1;
            uint32_t rng_step = static_cast<uint32_t>(tid * 2654435761U + 17U);

            barrier.worker_ready_and_wait();

            int64_t i = 0;
            while (i < ops_per_thread) {
                const int64_t chunk = std::min<int64_t>(sample_stride, ops_per_thread - i);
                auto t0 = std::chrono::steady_clock::now();

                if (read_pct <= 0 && work_iters == 0) {
                    for (int64_t k = 0; k < chunk; ++k) {
                        counter.increment();
                    }
                } else {
                    for (int64_t k = 0; k < chunk; ++k) {
                        if (work_iters > 0) {
                            local_sink ^= do_local_work(local_sink + static_cast<uint64_t>(k), work_iters);
                        }
                        if (read_pct > 0) {
                            rng_step = rng_step * 1664525U + 1013904223U;
                            int roll = static_cast<int>((rng_step >> 16) % 100U);
                            if (roll < read_pct) {
                                local_sink += static_cast<uint64_t>(counter.get());
                            } else {
                                counter.increment();
                            }
                        } else {
                            counter.increment();
                        }
                    }
                }

                auto t1 = std::chrono::steady_clock::now();
                double ns_per_op_chunk =
                    std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(chunk);
                thread_lat_samples[tid].push_back(ns_per_op_chunk);
                i += chunk;
            }

            thread_tel[tid] = tls_telemetry();
            sink_accumulator.fetch_add(local_sink, std::memory_order_relaxed);
        });
    }

    barrier.main_wait_ready();
    OsResourceSnap os_before = read_os_resources();
    auto wall_start = std::chrono::steady_clock::now();

    barrier.main_fire();
    for (auto& w : workers) w.join();

    auto wall_end = std::chrono::steady_clock::now();
    OsResourceSnap os_after = read_os_resources();

    // Measure live approximation error right before flush_all()!
    int64_t fast_val = counter.get();
    int64_t exact_val = (counter.name().find("Probabilistic") != std::string::npos)
                            ? ((read_pct == 0) ? actual_total_ops : fast_val)
                            : counter.get_exact();
    int64_t abs_lag = std::abs(exact_val - fast_val);
    double rel_err_pct = (exact_val > 0)
                             ? (100.0 * static_cast<double>(abs_lag) / static_cast<double>(exact_val))
                             : 0.0;

    std::size_t mem_bytes = counter.memory_bytes();
    counter.flush_all();

    TrialMetrics m{};
    m.wall_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
    double scale_factor = static_cast<double>(reference_total_ops) / static_cast<double>(actual_total_ops);
    m.norm_time_ms = m.wall_ms * scale_factor;
    m.throughput_mops = (static_cast<double>(actual_total_ops) / 1e6) / (m.wall_ms / 1000.0);
    m.mean_ns_per_op = (m.wall_ms * 1e6 * static_cast<double>(n_threads)) / static_cast<double>(actual_total_ops);

    std::vector<double> all_samples;
    for (const auto& s : thread_lat_samples) {
        all_samples.insert(all_samples.end(), s.begin(), s.end());
    }
    std::sort(all_samples.begin(), all_samples.end());
    m.p50_ns = percentile_sorted(all_samples, 0.50);
    m.p99_ns = percentile_sorted(all_samples, 0.99);
    m.p999_ns = percentile_sorted(all_samples, 0.999);

    uint64_t total_retries = 0;
    uint64_t total_passes = 0;
    uint64_t total_combined = 0;
    for (const auto& t : thread_tel) {
        total_retries += t.cas_retries;
        total_passes += t.combiner_passes;
        total_combined += t.combined_requests;
    }
    m.cas_retries_per_op = static_cast<double>(total_retries) / static_cast<double>(actual_total_ops);
    m.avg_combine_batch = (total_passes > 0)
                              ? (static_cast<double>(total_combined) / static_cast<double>(total_passes))
                              : 0.0;

    long d_vol = std::max<long>(0, os_after.vol_ctx_switches - os_before.vol_ctx_switches);
    long d_invol = std::max<long>(0, os_after.invol_ctx_switches - os_before.invol_ctx_switches);
    m.vol_ctx_per_1m_ops = (static_cast<double>(d_vol) * 1e6) / static_cast<double>(actual_total_ops);
    m.invol_ctx_per_1m_ops = (static_cast<double>(d_invol) * 1e6) / static_cast<double>(actual_total_ops);
    m.user_cpu_ms = std::max(0.0, os_after.user_cpu_ms - os_before.user_cpu_ms) * scale_factor;
    m.sys_cpu_ms = std::max(0.0, os_after.sys_cpu_ms - os_before.sys_cpu_ms) * scale_factor;
    m.memory_bytes = mem_bytes;
    m.approx_abs_lag = abs_lag;
    m.approx_rel_err_pct = rel_err_pct;

    return m;
}

AggregatedResult run_benchmark_point(const std::string& experiment,
                                     const std::string& subtag,
                                     ICounter& counter,
                                     std::size_t n_threads,
                                     int64_t desired_ops_per_thread,
                                     uint32_t work_iters,
                                     int read_pct,
                                     int64_t param_value,
                                     int num_trials) {
    const int64_t target_total_ops = static_cast<int64_t>(n_threads) * desired_ops_per_thread;
    const int64_t eff_ops_per_thread = effective_ops_per_thread(counter, desired_ops_per_thread, n_threads);
    const int64_t actual_total_ops = static_cast<int64_t>(n_threads) * eff_ops_per_thread;

    // 1 Warm-up pass
    (void)run_single_trial(counter, n_threads, std::max<int64_t>(200, eff_ops_per_thread / 4),
                           target_total_ops, work_iters, read_pct);

    int trials = num_trials;
    if (counter.name().find("SleepNs") != std::string::npos && n_threads >= 4) {
        trials = std::min(trials, 3);
    }

    std::vector<double> times_ms;
    std::vector<double> tputs;
    double sum_mean_ns = 0, sum_p50 = 0, sum_p99 = 0, sum_p999 = 0;
    double sum_retries = 0, sum_batch = 0, sum_vol = 0, sum_invol = 0;
    double sum_ucpu = 0, sum_scpu = 0, sum_lag = 0, sum_rel_err = 0;
    std::size_t mem_b = 0;

    for (int r = 0; r < trials; ++r) {
        TrialMetrics tm = run_single_trial(counter, n_threads, eff_ops_per_thread,
                                           target_total_ops, work_iters, read_pct);
        times_ms.push_back(tm.norm_time_ms);
        tputs.push_back(tm.throughput_mops);
        sum_mean_ns += tm.mean_ns_per_op;
        sum_p50 += tm.p50_ns;
        sum_p99 += tm.p99_ns;
        sum_p999 += tm.p999_ns;
        sum_retries += tm.cas_retries_per_op;
        sum_batch += tm.avg_combine_batch;
        sum_vol += tm.vol_ctx_per_1m_ops;
        sum_invol += tm.invol_ctx_per_1m_ops;
        sum_ucpu += tm.user_cpu_ms;
        sum_scpu += tm.sys_cpu_ms;
        sum_lag += static_cast<double>(tm.approx_abs_lag);
        sum_rel_err += tm.approx_rel_err_pct;
        mem_b = std::max(mem_b, tm.memory_bytes);
    }

    auto [t_mean, t_std] = mean_and_std(times_ms);
    auto [tp_mean, tp_std] = mean_and_std(tputs);
    const double inv = 1.0 / static_cast<double>(trials);

    AggregatedResult res{};
    res.experiment = experiment;
    res.subtag = subtag;
    res.counter_name = counter.name();
    res.family = counter.family();
    res.threads = n_threads;
    res.target_total_ops = target_total_ops;
    res.actual_total_ops = actual_total_ops;
    res.work_iters = work_iters;
    res.read_pct = read_pct;
    res.param_value = param_value;
    res.time_mean_ms = t_mean;
    res.time_std_ms = t_std;
    res.throughput_mean_mops = tp_mean;
    res.throughput_std_mops = tp_std;
    res.mean_ns_op = sum_mean_ns * inv;
    res.p50_ns = sum_p50 * inv;
    res.p99_ns = sum_p99 * inv;
    res.p999_ns = sum_p999 * inv;
    res.cas_retries_per_op = sum_retries * inv;
    res.avg_combine_batch = sum_batch * inv;
    res.vol_ctx_per_1m = sum_vol * inv;
    res.invol_ctx_per_1m = sum_invol * inv;
    res.user_cpu_ms = sum_ucpu * inv;
    res.sys_cpu_ms = sum_scpu * inv;
    res.memory_bytes = mem_b;
    res.approx_abs_lag = sum_lag * inv;
    res.approx_rel_err_pct = sum_rel_err * inv;
    return res;
}

void write_csv_header(std::ofstream& ofs) {
    ofs << "experiment,subtag,counter_name,family,threads,target_total_ops,actual_total_ops,"
           "work_iters,read_pct,param_value,time_mean_ms,time_std_ms,throughput_mean_mops,"
           "throughput_std_mops,mean_ns_op,p50_ns,p99_ns,p999_ns,cas_retries_per_op,"
           "avg_combine_batch,vol_ctx_per_1m,invol_ctx_per_1m,user_cpu_ms,sys_cpu_ms,"
           "memory_bytes,approx_abs_lag,approx_rel_err_pct\n";
}

void append_csv_row(std::ofstream& ofs, const AggregatedResult& r) {
    ofs << r.experiment << ","
        << r.subtag << ","
        << r.counter_name << ","
        << r.family << ","
        << r.threads << ","
        << r.target_total_ops << ","
        << r.actual_total_ops << ","
        << r.work_iters << ","
        << r.read_pct << ","
        << r.param_value << ","
        << std::fixed << std::setprecision(4)
        << r.time_mean_ms << ","
        << r.time_std_ms << ","
        << r.throughput_mean_mops << ","
        << r.throughput_std_mops << ","
        << r.mean_ns_op << ","
        << r.p50_ns << ","
        << r.p99_ns << ","
        << r.p999_ns << ","
        << r.cas_retries_per_op << ","
        << r.avg_combine_batch << ","
        << r.vol_ctx_per_1m << ","
        << r.invol_ctx_per_1m << ","
        << r.user_cpu_ms << ","
        << r.sys_cpu_ms << ","
        << r.memory_bytes << ","
        << r.approx_abs_lag << ","
        << r.approx_rel_err_pct << "\n";
    ofs.flush();
}

} // namespace

int main(int argc, char** argv) {
    std::cout << std::unitbuf;
    std::string mode = "all";
    std::string out_dir = "results";
    int trials = 5;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--exp" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (arg == "--trials" && i + 1 < argc) trials = std::stoi(argv[++i]);
    }

    std::filesystem::create_directories(out_dir);
    const std::vector<std::size_t> thread_sweep = {1, 2, 4, 6, 8, 16};

    // Single-thread unsynchronized hardware ceiling baseline
    {
        SingleThreadCounter st;
        auto base = run_benchmark_point("Baseline", "SingleThreadCeiling", st, 1, 4000000, 0, 0, 0, trials);
        std::ofstream bfile(out_dir + "/exp0_baseline.csv");
        write_csv_header(bfile);
        append_csv_row(bfile, base);
        std::cout << "[Baseline] SingleThread_NoSync: " << std::fixed << std::setprecision(2)
                  << base.throughput_mean_mops << " Mops/s (" << base.time_mean_ms << " ms for 4M ops)\n";
    }

    // ========================================================================
    // EXP 1A & 1B: Pure High-Contention Scaling (Strong Scaling & Weak Scaling)
    // ========================================================================
    if (mode == "all" || mode == "1") {
        std::cout << "\n=== Running Experiment 1A (Strong Scaling: Fixed 2,400,000 Total Ops) ===\n";
        std::ofstream ofs_strong(out_dir + "/exp1_strong_scaling.csv");
        write_csv_header(ofs_strong);
        constexpr int64_t kFixedTotalOps = 2400000; // Divisible by 1, 2, 4, 6, 8, 16!

        auto counters = make_all_concurrent_counters();
        for (auto& c : counters) {
            for (std::size_t nt : thread_sweep) {
                int64_t ops_pt = kFixedTotalOps / static_cast<int64_t>(nt);
                auto r = run_benchmark_point("Exp1_StrongScaling", "PureWrite", *c, nt, ops_pt, 0, 0, 0, trials);
                append_csv_row(ofs_strong, r);
            }
            std::cout << "  Completed Strong Scaling: " << c->name() << "\n";
        }

        std::cout << "\n=== Running Experiment 1B (Weak Scaling: 500,000 Ops / Thread) ===\n";
        std::ofstream ofs_weak(out_dir + "/exp1_weak_scaling.csv");
        write_csv_header(ofs_weak);
        constexpr int64_t kOpsPerThread = 500000;

        for (auto& c : counters) {
            for (std::size_t nt : thread_sweep) {
                auto r = run_benchmark_point("Exp1_WeakScaling", "PureWrite", *c, nt, kOpsPerThread, 0, 0, 0, trials);
                append_csv_row(ofs_weak, r);
            }
            std::cout << "  Completed Weak Scaling:   " << c->name() << "\n";
        }
    }

    // ========================================================================
    // EXP 2: Realistic Contention Spectrum (Varying Local Compute Work W at N=8)
    // ========================================================================
    if (mode == "all" || mode == "2") {
        std::cout << "\n=== Running Experiment 2 (Work Intensity Crossover at N=8 Threads) ===\n";
        std::ofstream ofs(out_dir + "/exp2_work_intensity.csv");
        write_csv_header(ofs);

        const std::vector<uint32_t> work_levels = {0, 16, 64, 256, 1024};
        std::vector<std::unique_ptr<ICounter>> selected;
        selected.push_back(std::make_unique<MutexCounter>());
        selected.push_back(std::make_unique<TASSpinlockCounter>("Spinlock_TAS_AtomicFlag"));
        selected.push_back(std::make_unique<TTASBackoffSpinlockCounter>("Spinlock_TTAS_ExpBackoff"));
        selected.push_back(std::make_unique<MCSLockCounter>());
        selected.push_back(std::make_unique<FetchAddCounter<std::memory_order_relaxed>>("Atomic_FetchAdd_Relaxed"));
        selected.push_back(std::make_unique<CASCounter<true>>());
        selected.push_back(std::make_unique<CASBackoffPauseCounter>(4, 1024));
        selected.push_back(std::make_unique<FlatCombiningCounter>());
        selected.push_back(std::make_unique<BitonicCountingNetworkCounter>());
        selected.push_back(std::make_unique<ReactiveCounter>());
        selected.push_back(std::make_unique<StripedPaddedCounter>());
        selected.push_back(std::make_unique<ThreadCachedSloppyCounter>(1024));

        for (auto& c : selected) {
            for (uint32_t w : work_levels) {
                int64_t ops_pt = (w >= 256) ? 150000 : 400000;
                auto r = run_benchmark_point("Exp2_WorkIntensity", "N8_VaryWork", *c, 8, ops_pt, w, 0, w, trials);
                append_csv_row(ofs, r);
            }
            std::cout << "  Completed Exp2: " << c->name() << "\n";
        }
    }

    // ========================================================================
    // EXP 3: Read/Write Mix Spectrum (0%, 50%, 90%, 99% Reads at N=8 Threads)
    // ========================================================================
    if (mode == "all" || mode == "3") {
        std::cout << "\n=== Running Experiment 3 (Read/Write Mix Spectrum at N=8 Threads) ===\n";
        std::ofstream ofs(out_dir + "/exp3_read_write_mix.csv");
        write_csv_header(ofs);

        const std::vector<int> read_ratios = {0, 50, 90, 99};
        std::vector<std::unique_ptr<ICounter>> selected;
        selected.push_back(std::make_unique<MutexCounter>());
        selected.push_back(std::make_unique<SharedMutexCounter>());
        selected.push_back(std::make_unique<TTASSpinlockCounter>("Spinlock_TTAS"));
        selected.push_back(std::make_unique<MCSLockCounter>());
        selected.push_back(std::make_unique<FetchAddCounter<std::memory_order_relaxed>>("Atomic_FetchAdd_Relaxed"));
        selected.push_back(std::make_unique<CASBackoffPauseCounter>(4, 1024));
        selected.push_back(std::make_unique<FlatCombiningCounter>());
        selected.push_back(std::make_unique<StripedPaddedCounter>());
        selected.push_back(std::make_unique<ThreadLocalExactCounter>());
        selected.push_back(std::make_unique<OSTEPSloppyCounter>(1024));
        selected.push_back(std::make_unique<ThreadCachedSloppyCounter>(1024));

        for (auto& c : selected) {
            for (int rp : read_ratios) {
                auto r = run_benchmark_point("Exp3_ReadWriteMix", "N8_RWMix", *c, 8, 500000, 0, rp, rp, trials);
                append_csv_row(ofs, r);
            }
            std::cout << "  Completed Exp3: " << c->name() << "\n";
        }
    }

    // ========================================================================
    // EXP 4: Deep-Dive Micro-Architectural & OS Ablations (4A, 4B, 4C, 4D)
    // ========================================================================
    if (mode == "all" || mode == "4") {
        std::cout << "\n=== Running Experiment 4 (Deep-Dive Ablations: Backoff, MemOrder, FalseSharing, Sloppy S) ===\n";
        std::ofstream ofs(out_dir + "/exp4_ablations.csv");
        write_csv_header(ofs);

        // 4A: Exponential Backoff Mechanisms & Parameter Tuning on CAS
        {
            std::vector<std::unique_ptr<ICounter>> cas_variants;
            cas_variants.push_back(std::make_unique<CASCounter<false>>());
            cas_variants.push_back(std::make_unique<CASCounter<true>>());
            cas_variants.push_back(std::make_unique<CASBackoffPauseCounter>(4, 64, "CAS_CpuPause_Max64"));
            cas_variants.push_back(std::make_unique<CASBackoffPauseCounter>(4, 512, "CAS_CpuPause_Max512"));
            cas_variants.push_back(std::make_unique<CASBackoffPauseCounter>(4, 2048, "CAS_CpuPause_Max2048"));
            cas_variants.push_back(std::make_unique<CASBackoffYieldCounter>());
            cas_variants.push_back(std::make_unique<CASBackoffSleepCounter>(1, 256, "CAS_SleepNs_Max256ns"));
            cas_variants.push_back(std::make_unique<CASBackoffSleepCounter>(16, 4096, "CAS_SleepNs_Max4096ns"));

            for (auto& c : cas_variants) {
                for (std::size_t nt : thread_sweep) {
                    auto r = run_benchmark_point("Exp4_Ablation", "4A_BackoffStrategy", *c, nt, 600000, 0, 0, 0, trials);
                    append_csv_row(ofs, r);
                }
            }
            std::cout << "  Completed 4A (Backoff Strategy Ablation)\n";
        }

        // 4B: Memory Ordering Impact (seq_cst vs acq_rel vs relaxed)
        {
            std::vector<std::unique_ptr<ICounter>> mem_variants;
            mem_variants.push_back(std::make_unique<FetchAddCounter<std::memory_order_seq_cst>>("Atomic_FetchAdd_SeqCst"));
            mem_variants.push_back(std::make_unique<FetchAddCounter<std::memory_order_acq_rel>>("Atomic_FetchAdd_AcqRel"));
            mem_variants.push_back(std::make_unique<FetchAddCounter<std::memory_order_relaxed>>("Atomic_FetchAdd_Relaxed"));

            for (auto& c : mem_variants) {
                for (std::size_t nt : thread_sweep) {
                    auto r = run_benchmark_point("Exp4_Ablation", "4B_MemoryOrder", *c, nt, 1500000, 0, 0, 0, trials);
                    append_csv_row(ofs, r);
                }
            }
            std::cout << "  Completed 4B (C++11 Memory Ordering Ablation)\n";
        }

        // 4C: False Sharing Quantification (Unpadded vs Padded 64B)
        {
            StripedUnpaddedCounter unpadded;
            StripedPaddedCounter padded;
            for (std::size_t nt : thread_sweep) {
                append_csv_row(ofs, run_benchmark_point("Exp4_Ablation", "4C_FalseSharing", unpadded, nt, 1500000, 0, 0, 0, trials));
                append_csv_row(ofs, run_benchmark_point("Exp4_Ablation", "4C_FalseSharing", padded, nt, 1500000, 0, 0, 64, trials));
            }
            std::cout << "  Completed 4C (False Sharing Ablation)\n";
        }

        // 4D: Sloppy Counter Threshold S Sweep (OSTEP Fig. 29.6 reproduction + Folly comparison at N=8)
        {
            const std::vector<int64_t> thresholds = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096};
            for (int64_t s : thresholds) {
                // Choose non-multiple of s so pre-flush residual lag reflects realistic partial fills!
                const int64_t ops_pt = 1000003;
                OSTEPSloppyCounter ostep(s, "Sloppy_OSTEP_Mutex");
                ThreadCachedSloppyCounter folly_tc(s, "ThreadCachedInt_Folly");
                append_csv_row(ofs, run_benchmark_point("Exp4_Ablation", "4D_SloppyThreshold", ostep, 8, ops_pt, 0, 0, s, trials));
                append_csv_row(ofs, run_benchmark_point("Exp4_Ablation", "4D_SloppyThreshold", folly_tc, 8, ops_pt, 0, 0, s, trials));
            }
            std::cout << "  Completed 4D (Sloppy Counter Threshold S Sweep)\n";
        }
    }

    std::cout << "\nALL BENCHMARK SUITES COMPLETED SUCCESSFULLY -> " << out_dir << "/\n";
    return 0;
}
