#pragma once

#include "common.hpp"

namespace cc {

// 0.1 Single-thread unsynchronized reference counter (measures hardware ceiling without sync).
class SingleThreadCounter final : public ICounter {
public:
    std::string name() const override { return "SingleThread_NoSync"; }
    std::string family() const override { return "0_Baseline"; }

    void increment() override { ++value_; }
    void decrement() override { --value_; }
    void add(int64_t delta) override { value_ += delta; }
    int64_t fetch_add(int64_t delta) override {
        int64_t prev = value_;
        value_ += delta;
        return prev;
    }
    int64_t get() const override { return value_; }
    void reset() override { value_ = 0; }
    std::size_t memory_bytes() const override { return sizeof(*this); }
    bool is_data_race_demo() const override { return true; }

private:
    int64_t value_{0};
};

// 0.2 Naive unsynchronized counter shared across threads.
// Used exclusively in non-TSan correctness tests to demonstrate Lost Updates & Data Races.
class NaiveUnsyncCounter final : public ICounter {
public:
    std::string name() const override { return "Naive_Unsynchronized"; }
    std::string family() const override { return "0_Baseline"; }

    void increment() override {
        int64_t tmp = *const_cast<volatile int64_t*>(&value_);
        *const_cast<volatile int64_t*>(&value_) = tmp + 1;
    }
    void decrement() override {
        int64_t tmp = *const_cast<volatile int64_t*>(&value_);
        *const_cast<volatile int64_t*>(&value_) = tmp - 1;
    }
    void add(int64_t delta) override {
        int64_t tmp = *const_cast<volatile int64_t*>(&value_);
        *const_cast<volatile int64_t*>(&value_) = tmp + delta;
    }
    int64_t fetch_add(int64_t delta) override {
        int64_t tmp = *const_cast<volatile int64_t*>(&value_);
        *const_cast<volatile int64_t*>(&value_) = tmp + delta;
        return tmp;
    }
    int64_t get() const override {
        return *const_cast<const volatile int64_t*>(&value_);
    }
    void reset() override { value_ = 0; }
    std::size_t memory_bytes() const override { return sizeof(*this); }
    bool is_data_race_demo() const override { return true; }

private:
    alignas(kCacheLineSize) int64_t value_{0};
};

} // namespace cc
