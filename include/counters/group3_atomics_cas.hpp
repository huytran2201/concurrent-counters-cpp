#pragma once

#include "common.hpp"
#include <chrono>
#include <thread>

namespace cc {

// 3.1 Hardware Wait-Free Fetch-and-Add Counter parameterized by C++11 Memory Order
template <std::memory_order Order>
class FetchAddCounter final : public ICounter {
public:
    explicit FetchAddCounter(std::string counter_name)
        : name_(std::move(counter_name)) {}

    std::string name() const override { return name_; }
    std::string family() const override { return "3_HardwareAtomics"; }

    void increment() override {
        value_.fetch_add(1, Order);
    }

    void decrement() override {
        value_.fetch_sub(1, Order);
    }

    void add(int64_t delta) override {
        value_.fetch_add(delta, Order);
    }

    int64_t fetch_add(int64_t delta) override {
        return value_.fetch_add(delta, Order);
    }

    int64_t get() const override {
        if constexpr (Order == std::memory_order_relaxed) {
            return value_.load(std::memory_order_relaxed);
        } else if constexpr (Order == std::memory_order_acq_rel) {
            return value_.load(std::memory_order_acquire);
        } else {
            return value_.load(std::memory_order_seq_cst);
        }
    }

    void reset() override {
        value_.store(0, std::memory_order_seq_cst);
    }

    std::size_t memory_bytes() const override { return sizeof(*this); }
    bool supports_unique_tickets() const override { return true; }

private:
    std::string name_;
    alignas(kCacheLineSize) std::atomic<int64_t> value_{0};
};

// 3.2 Lock-Free Compare-And-Swap (CAS) Counter without Backoff (Weak vs Strong; Slide 02a p.16-18)
template <bool UseWeak>
class CASCounter final : public ICounter {
public:
    std::string name() const override {
        return UseWeak ? "CAS_Weak_NoBackoff" : "CAS_Strong_NoBackoff";
    }
    std::string family() const override { return "3_HardwareAtomics"; }

    void increment() override { (void)fetch_add(1); }
    void decrement() override { (void)fetch_add(-1); }
    void add(int64_t delta) override { (void)fetch_add(delta); }

    int64_t fetch_add(int64_t delta) override {
        int64_t expected = value_.load(std::memory_order_relaxed);
        for (;;) {
            bool ok = false;
            if constexpr (UseWeak) {
                ok = value_.compare_exchange_weak(
                    expected, expected + delta,
                    std::memory_order_acq_rel,
                    std::memory_order_relaxed);
            } else {
                ok = value_.compare_exchange_strong(
                    expected, expected + delta,
                    std::memory_order_acq_rel,
                    std::memory_order_relaxed);
            }
            if (ok) {
                return expected;
            }
            ++tls_telemetry().cas_retries;
        }
    }

    int64_t get() const override {
        return value_.load(std::memory_order_acquire);
    }

    void reset() override {
        value_.store(0, std::memory_order_seq_cst);
    }

    std::size_t memory_bytes() const override { return sizeof(*this); }
    bool supports_unique_tickets() const override { return true; }

private:
    alignas(kCacheLineSize) std::atomic<int64_t> value_{0};
};

// 3.3 CAS with Exponential Backoff via std::this_thread::sleep_for(nanoseconds)
// Implements the EXACT C++ pattern specified in Dr. Diep Thanh Dang's Assignment 1 PDF.
class CASBackoffSleepCounter final : public ICounter {
public:
    explicit CASBackoffSleepCounter(unsigned init_delay_ns = 16,
                                    unsigned max_delay_ns = 4096,
                                    std::string custom_name = "")
        : init_delay_ns_(init_delay_ns),
          max_delay_ns_(max_delay_ns),
          name_(custom_name.empty() ? "CAS_ExpBackoff_SleepNs" : std::move(custom_name)) {}

    std::string name() const override { return name_; }
    std::string family() const override { return "3_HardwareAtomics"; }

    void increment() override { (void)fetch_add(1); }
    void decrement() override { (void)fetch_add(-1); }
    void add(int64_t delta) override { (void)fetch_add(delta); }

    int64_t fetch_add(int64_t delta) override {
        unsigned delay = init_delay_ns_;
        int64_t expected = value_.load(std::memory_order_relaxed);
        while (!value_.compare_exchange_weak(
            expected, expected + delta,
            std::memory_order_acq_rel,
            std::memory_order_relaxed)) {
            ++tls_telemetry().cas_retries;
            std::this_thread::sleep_for(std::chrono::nanoseconds(delay));
            if (delay < max_delay_ns_) {
                delay *= 2;
            }
        }
        return expected;
    }

    int64_t get() const override {
        return value_.load(std::memory_order_acquire);
    }

    void reset() override {
        value_.store(0, std::memory_order_seq_cst);
    }

    std::size_t memory_bytes() const override { return sizeof(*this); }
    bool supports_unique_tickets() const override { return true; }

private:
    unsigned init_delay_ns_;
    unsigned max_delay_ns_;
    std::string name_;
    alignas(kCacheLineSize) std::atomic<int64_t> value_{0};
};

// 3.4 CAS with OS Scheduler Yield Backoff
class CASBackoffYieldCounter final : public ICounter {
public:
    std::string name() const override { return "CAS_Backoff_Yield"; }
    std::string family() const override { return "3_HardwareAtomics"; }

    void increment() override { (void)fetch_add(1); }
    void decrement() override { (void)fetch_add(-1); }
    void add(int64_t delta) override { (void)fetch_add(delta); }

    int64_t fetch_add(int64_t delta) override {
        int64_t expected = value_.load(std::memory_order_relaxed);
        while (!value_.compare_exchange_weak(
            expected, expected + delta,
            std::memory_order_acq_rel,
            std::memory_order_relaxed)) {
            ++tls_telemetry().cas_retries;
            std::this_thread::yield();
        }
        return expected;
    }

    int64_t get() const override {
        return value_.load(std::memory_order_acquire);
    }

    void reset() override {
        value_.store(0, std::memory_order_seq_cst);
    }

    std::size_t memory_bytes() const override { return sizeof(*this); }
    bool supports_unique_tickets() const override { return true; }

private:
    alignas(kCacheLineSize) std::atomic<int64_t> value_{0};
};

// 3.5 CAS with User-Space Hardware Pause (_mm_pause) + Jitter Exponential Backoff
class CASBackoffPauseCounter final : public ICounter {
public:
    explicit CASBackoffPauseCounter(uint32_t init_pause = 4,
                                    uint32_t max_pause = 1024,
                                    std::string custom_name = "")
        : init_pause_(init_pause),
          max_pause_(max_pause),
          name_(custom_name.empty() ? "CAS_ExpBackoff_CpuPause" : std::move(custom_name)) {}

    std::string name() const override { return name_; }
    std::string family() const override { return "3_HardwareAtomics"; }

    void increment() override { (void)fetch_add(1); }
    void decrement() override { (void)fetch_add(-1); }
    void add(int64_t delta) override { (void)fetch_add(delta); }

    int64_t fetch_add(int64_t delta) override {
        uint32_t limit = init_pause_;
        int64_t expected = value_.load(std::memory_order_relaxed);
        while (!value_.compare_exchange_weak(
            expected, expected + delta,
            std::memory_order_acq_rel,
            std::memory_order_relaxed)) {
            ++tls_telemetry().cas_retries;
            uint32_t spins = FastThreadRng::range(limit / 2, limit);
            for (uint32_t i = 0; i < spins; ++i) {
                cpu_relax();
            }
            if (limit < max_pause_) {
                limit <<= 1;
            }
        }
        return expected;
    }

    int64_t get() const override {
        return value_.load(std::memory_order_acquire);
    }

    void reset() override {
        value_.store(0, std::memory_order_seq_cst);
    }

    std::size_t memory_bytes() const override { return sizeof(*this); }
    bool supports_unique_tickets() const override { return true; }

private:
    uint32_t init_pause_;
    uint32_t max_pause_;
    std::string name_;
    alignas(kCacheLineSize) std::atomic<int64_t> value_{0};
};

} // namespace cc
