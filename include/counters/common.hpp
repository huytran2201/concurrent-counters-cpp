#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace cc {

inline constexpr std::size_t kCacheLineSize = 64;

// Hardware pause / spin-loop hint to reduce pipeline speculation overhead and power consumption.
inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
    asm volatile("yield" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// Fast thread-local SplitMix64 / XorShift64* PRNG (zero shared state, zero contention).
class FastThreadRng {
public:
    static uint64_t next() noexcept {
        thread_local uint64_t state = init_seed();
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 0x2545F4914F6CDD1DULL;
    }

    // Uniform integer in [low, high] where high >= low.
    static uint32_t range(uint32_t low, uint32_t high) noexcept {
        if (high <= low) return low;
        return low + static_cast<uint32_t>(next() % (high - low + 1));
    }

private:
    static uint64_t init_seed() noexcept {
        static std::atomic<uint64_t> seq{0x9E3779B97F4A7C15ULL};
        uint64_t z = seq.fetch_add(0x9E3779B97F4A7C15ULL, std::memory_order_relaxed);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        return z ? z : 0xCAFEBABEDEADBEEFULL;
    }
};

// Stable dense thread index allocator [0, MaxSlots-1] via modulo when needed.
inline std::size_t current_thread_index() noexcept {
    static std::atomic<std::size_t> next_id{0};
    thread_local std::size_t tid = next_id.fetch_add(1, std::memory_order_relaxed);
    return tid;
}

// Thread-local contention diagnostics (zero cross-thread traffic during measurement).
struct ThreadTelemetry {
    uint64_t cas_retries = 0;
    uint64_t combiner_passes = 0;
    uint64_t combined_requests = 0;

    void reset() noexcept {
        cas_retries = 0;
        combiner_passes = 0;
        combined_requests = 0;
    }
};

inline ThreadTelemetry& tls_telemetry() noexcept {
    thread_local ThreadTelemetry t{};
    return t;
}

// Unified polymorphic interface for test harnesses and comparative reporting.
class ICounter {
public:
    virtual ~ICounter() = default;

    virtual std::string name() const = 0;
    virtual std::string family() const = 0;

    virtual void increment() = 0;
    virtual void decrement() = 0;
    virtual void add(int64_t delta) = 0;

    // Atomically adds delta and returns previous value (for counters supporting ticket semantics).
    virtual int64_t fetch_add(int64_t delta) = 0;

    // Fast read path (returns approximate global value for sloppy counters, exact for exact counters).
    virtual int64_t get() const = 0;

    // Full exact read path (flushes or aggregates local buffers if applicable).
    virtual int64_t get_exact() const { return get(); }

    // Explicitly flush pending thread-local buffers (if any) to global state.
    virtual void flush_all() {}

    virtual void reset() = 0;

    virtual std::size_t memory_bytes() const = 0;
    virtual bool supports_unique_tickets() const { return false; }
    virtual bool is_approximate() const { return false; }
    virtual bool is_data_race_demo() const { return false; }
    virtual int64_t max_error_bound_per_unit() const { return 0; }
};

} // namespace cc
