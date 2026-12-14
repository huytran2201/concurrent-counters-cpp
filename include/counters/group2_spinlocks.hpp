#pragma once

#include "common.hpp"

namespace cc {

// 2.1 Test-and-Set (TAS) Spinlock using std::atomic_flag (Lecture Slide 02a, page 10).
class TASSpinlock {
public:
    void lock() noexcept {
        while (flag_.test_and_set(std::memory_order_acquire)) {
            cpu_relax();
        }
    }

    void unlock() noexcept {
        flag_.clear(std::memory_order_release);
    }

private:
    alignas(kCacheLineSize) std::atomic_flag flag_ = ATOMIC_FLAG_INIT;
};

// 2.2 Test-and-Test-and-Set (TTAS) Spinlock: spins on local L1 read state before RMW exchange.
class TTASSpinlock {
public:
    void lock() noexcept {
        for (;;) {
            if (!locked_.exchange(true, std::memory_order_acquire)) {
                return;
            }
            while (locked_.load(std::memory_order_relaxed)) {
                cpu_relax();
            }
        }
    }

    void unlock() noexcept {
        locked_.store(false, std::memory_order_release);
    }

private:
    alignas(kCacheLineSize) std::atomic<bool> locked_{false};
};

// 2.3 TTAS Spinlock with Exponential Backoff (Mellor-Crummey & Scott 1991, Algorithm 2).
class TTASBackoffSpinlock {
public:
    static constexpr uint32_t kMinBackoff = 4;
    static constexpr uint32_t kMaxBackoff = 1024;

    void lock() noexcept {
        uint32_t limit = kMinBackoff;
        for (;;) {
            while (locked_.load(std::memory_order_relaxed)) {
                cpu_relax();
            }
            if (!locked_.exchange(true, std::memory_order_acquire)) {
                return;
            }
            ++tls_telemetry().cas_retries;
            uint32_t spins = FastThreadRng::range(limit / 2, limit);
            for (uint32_t i = 0; i < spins; ++i) {
                cpu_relax();
            }
            if (limit < kMaxBackoff) {
                limit <<= 1;
            }
        }
    }

    void unlock() noexcept {
        locked_.store(false, std::memory_order_release);
    }

private:
    alignas(kCacheLineSize) std::atomic<bool> locked_{false};
};

// 2.4 Ticket Spinlock: strictly FIFO fair, separates ticket dispenser and serving counter on distinct cache lines.
class TicketSpinlock {
public:
    void lock() noexcept {
        const uint64_t my_ticket = next_ticket_.fetch_add(1, std::memory_order_relaxed);
        while (now_serving_.load(std::memory_order_acquire) != my_ticket) {
            cpu_relax();
        }
    }

    void unlock() noexcept {
        const uint64_t next = now_serving_.load(std::memory_order_relaxed) + 1;
        now_serving_.store(next, std::memory_order_release);
    }

private:
    alignas(kCacheLineSize) std::atomic<uint64_t> next_ticket_{0};
    alignas(kCacheLineSize) std::atomic<uint64_t> now_serving_{0};
};

// 2.5 Mellor-Crummey & Scott (MCS) Queue Spinlock (TOCS 1991).
// Each waiting thread spins exclusively on its own cache-line-isolated QNode.
class MCSQueueLock {
public:
    struct alignas(kCacheLineSize) QNode {
        std::atomic<QNode*> next{nullptr};
        std::atomic<bool> waiting{false};
    };

    void lock(QNode& node) noexcept {
        node.next.store(nullptr, std::memory_order_relaxed);
        node.waiting.store(true, std::memory_order_relaxed);

        QNode* pred = tail_.exchange(&node, std::memory_order_acq_rel);
        if (pred != nullptr) {
            pred->next.store(&node, std::memory_order_release);
            while (node.waiting.load(std::memory_order_acquire)) {
                cpu_relax();
            }
        }
    }

    void unlock(QNode& node) noexcept {
        QNode* succ = node.next.load(std::memory_order_acquire);
        if (succ == nullptr) {
            QNode* expected = &node;
            if (tail_.compare_exchange_strong(expected, nullptr,
                                              std::memory_order_release,
                                              std::memory_order_relaxed)) {
                return;
            }
            while ((succ = node.next.load(std::memory_order_acquire)) == nullptr) {
                cpu_relax();
            }
        }
        succ->waiting.store(false, std::memory_order_release);
    }

private:
    alignas(kCacheLineSize) std::atomic<QNode*> tail_{nullptr};
};

// Generic Counter Wrapper for standard lock()/unlock() spinlocks
template <typename SpinLockT>
class GenericSpinlockCounter final : public ICounter {
public:
    explicit GenericSpinlockCounter(std::string counter_name)
        : name_(std::move(counter_name)) {}

    std::string name() const override { return name_; }
    std::string family() const override { return "2_Spinlocks"; }

    void increment() override {
        lock_.lock();
        ++value_;
        lock_.unlock();
    }

    void decrement() override {
        lock_.lock();
        --value_;
        lock_.unlock();
    }

    void add(int64_t delta) override {
        lock_.lock();
        value_ += delta;
        lock_.unlock();
    }

    int64_t fetch_add(int64_t delta) override {
        lock_.lock();
        int64_t prev = value_;
        value_ += delta;
        lock_.unlock();
        return prev;
    }

    int64_t get() const override {
        lock_.lock();
        int64_t v = value_;
        lock_.unlock();
        return v;
    }

    void reset() override {
        lock_.lock();
        value_ = 0;
        lock_.unlock();
    }

    std::size_t memory_bytes() const override { return sizeof(*this); }
    bool supports_unique_tickets() const override { return true; }

private:
    std::string name_;
    mutable SpinLockT lock_;
    alignas(kCacheLineSize) int64_t value_{0};
};

using TASSpinlockCounter = GenericSpinlockCounter<TASSpinlock>;
using TTASSpinlockCounter = GenericSpinlockCounter<TTASSpinlock>;
using TTASBackoffSpinlockCounter = GenericSpinlockCounter<TTASBackoffSpinlock>;
using TicketLockCounter = GenericSpinlockCounter<TicketSpinlock>;

// Dedicated Counter using MCS Queue Lock with stack-local / aligned QNode
class MCSLockCounter final : public ICounter {
public:
    std::string name() const override { return "Spinlock_MCS_Queue"; }
    std::string family() const override { return "2_Spinlocks"; }

    void increment() override {
        MCSQueueLock::QNode node;
        lock_.lock(node);
        ++value_;
        lock_.unlock(node);
    }

    void decrement() override {
        MCSQueueLock::QNode node;
        lock_.lock(node);
        --value_;
        lock_.unlock(node);
    }

    void add(int64_t delta) override {
        MCSQueueLock::QNode node;
        lock_.lock(node);
        value_ += delta;
        lock_.unlock(node);
    }

    int64_t fetch_add(int64_t delta) override {
        MCSQueueLock::QNode node;
        lock_.lock(node);
        int64_t prev = value_;
        value_ += delta;
        lock_.unlock(node);
        return prev;
    }

    int64_t get() const override {
        MCSQueueLock::QNode node;
        lock_.lock(node);
        int64_t v = value_;
        lock_.unlock(node);
        return v;
    }

    void reset() override {
        MCSQueueLock::QNode node;
        lock_.lock(node);
        value_ = 0;
        lock_.unlock(node);
    }

    std::size_t memory_bytes() const override { return sizeof(*this); }
    bool supports_unique_tickets() const override { return true; }

private:
    mutable MCSQueueLock lock_;
    alignas(kCacheLineSize) int64_t value_{0};
};

} // namespace cc
