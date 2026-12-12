#pragma once

#include "common.hpp"
#include <mutex>
#include <shared_mutex>

namespace cc {

// 1.1 Standard OS-backed Mutex Counter (pthread_mutex / Linux futex; OSTEP Fig. 29.2).
class MutexCounter final : public ICounter {
public:
    std::string name() const override { return "StdMutex_Lock"; }
    std::string family() const override { return "1_BlockingLocks"; }

    void increment() override {
        std::lock_guard<std::mutex> guard(mtx_);
        ++value_;
    }

    void decrement() override {
        std::lock_guard<std::mutex> guard(mtx_);
        --value_;
    }

    void add(int64_t delta) override {
        std::lock_guard<std::mutex> guard(mtx_);
        value_ += delta;
    }

    int64_t fetch_add(int64_t delta) override {
        std::lock_guard<std::mutex> guard(mtx_);
        int64_t prev = value_;
        value_ += delta;
        return prev;
    }

    int64_t get() const override {
        std::lock_guard<std::mutex> guard(mtx_);
        return value_;
    }

    void reset() override {
        std::lock_guard<std::mutex> guard(mtx_);
        value_ = 0;
    }

    std::size_t memory_bytes() const override { return sizeof(*this); }
    bool supports_unique_tickets() const override { return true; }

private:
    alignas(kCacheLineSize) mutable std::mutex mtx_;
    int64_t value_{0};
};

// 1.2 Reader-Writer Lock Counter (std::shared_mutex).
// Demonstrates RW-lock metadata contention even under read-mostly workloads.
class SharedMutexCounter final : public ICounter {
public:
    std::string name() const override { return "StdSharedMutex_RWLock"; }
    std::string family() const override { return "1_BlockingLocks"; }

    void increment() override {
        std::unique_lock<std::shared_mutex> guard(rw_mtx_);
        ++value_;
    }

    void decrement() override {
        std::unique_lock<std::shared_mutex> guard(rw_mtx_);
        --value_;
    }

    void add(int64_t delta) override {
        std::unique_lock<std::shared_mutex> guard(rw_mtx_);
        value_ += delta;
    }

    int64_t fetch_add(int64_t delta) override {
        std::unique_lock<std::shared_mutex> guard(rw_mtx_);
        int64_t prev = value_;
        value_ += delta;
        return prev;
    }

    int64_t get() const override {
        std::shared_lock<std::shared_mutex> guard(rw_mtx_);
        return value_;
    }

    void reset() override {
        std::unique_lock<std::shared_mutex> guard(rw_mtx_);
        value_ = 0;
    }

    std::size_t memory_bytes() const override { return sizeof(*this); }
    bool supports_unique_tickets() const override { return true; }

private:
    alignas(kCacheLineSize) mutable std::shared_mutex rw_mtx_;
    int64_t value_{0};
};

} // namespace cc
