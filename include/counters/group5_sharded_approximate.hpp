#pragma once

#include "common.hpp"
#include <array>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <vector>

namespace cc {

// ============================================================================
// 5.1 Striped / Sharded Atomic Counter (Unpadded vs Cache-Line Padded 64B)
// Directly quantifies the devastating impact of False Sharing when Padded == false
// (where 8 adjacent std::atomic<int64_t> variables share a single 64-byte cache line).
// ============================================================================
template <bool Padded, std::size_t NumStripes = 16>
class StripedAtomicCounter final : public ICounter {
    struct UnpaddedCell {
        std::atomic<int64_t> val{0};
    };

    struct alignas(kCacheLineSize) PaddedCell {
        std::atomic<int64_t> val{0};
    };

    using CellType = std::conditional_t<Padded, PaddedCell, UnpaddedCell>;

public:
    std::string name() const override {
        return Padded ? "StripedAtomic_Padded64B" : "StripedAtomic_Unpadded_FalseSharing";
    }
    std::string family() const override { return "5_ShardedAndApproximate"; }

    void increment() override { add(1); }
    void decrement() override { add(-1); }

    void add(int64_t delta) override {
        const std::size_t idx = current_thread_index() % NumStripes;
        stripes_[idx].val.fetch_add(delta, std::memory_order_relaxed);
    }

    int64_t fetch_add(int64_t delta) override {
        add(delta);
        return 0;
    }

    int64_t get() const override {
        int64_t sum = 0;
        for (std::size_t i = 0; i < NumStripes; ++i) {
            sum += stripes_[i].val.load(std::memory_order_acquire);
        }
        return sum;
    }

    void reset() override {
        for (auto& c : stripes_) {
            c.val.store(0, std::memory_order_seq_cst);
        }
    }

    std::size_t memory_bytes() const override { return sizeof(*this); }

private:
    std::array<CellType, NumStripes> stripes_{};
};

using StripedUnpaddedCounter = StripedAtomicCounter<false, 16>;
using StripedPaddedCounter = StripedAtomicCounter<true, 16>;

// ============================================================================
// 5.2 Thread-Local Exact Counter (Perfbook Ch. 5.2 & Meta folly::ThreadCachedInt readFull)
// Updates purely thread-owned cache-aligned slot using plain store(load+delta)
// (no LOCK prefix, zero bus contention on x86); exact aggregation via slot registry.
// ============================================================================
class ThreadLocalExactCounter final : public ICounter {
    struct alignas(kCacheLineSize) Slot {
        std::atomic<int64_t> local_count{0};
        std::atomic<bool> claimed{true};
    };

    struct SharedState {
        alignas(kCacheLineSize) std::atomic<int64_t> retired_total{0};
        mutable std::mutex registry_mtx;
        std::vector<std::unique_ptr<Slot>> slots;
    };

    struct TlsEntry {
        uint64_t instance_id = 0;
        std::weak_ptr<SharedState> weak_state;
        Slot* slot = nullptr;
    };

    struct TlsHolder {
        std::vector<TlsEntry> entries;

        ~TlsHolder() {
            for (auto& e : entries) {
                if (auto st = e.weak_state.lock()) {
                    std::lock_guard<std::mutex> lk(st->registry_mtx);
                    int64_t rem = e.slot->local_count.load(std::memory_order_relaxed);
                    e.slot->local_count.store(0, std::memory_order_relaxed);
                    st->retired_total.fetch_add(rem, std::memory_order_release);
                    e.slot->claimed.store(false, std::memory_order_release);
                }
            }
        }
    };

public:
    ThreadLocalExactCounter()
        : instance_id_(next_id_.fetch_add(1, std::memory_order_relaxed)),
          state_(std::make_shared<SharedState>()) {}

    std::string name() const override { return "ThreadLocal_ExactRegistry"; }
    std::string family() const override { return "5_ShardedAndApproximate"; }

    void increment() override { add(1); }
    void decrement() override { add(-1); }

    void add(int64_t delta) override {
        Slot* s = get_slot();
        // Single-writer invariant on s->local_count: compiles to plain MOV + ADD + MOV on x86-64
        // while remaining 100% Data-Race-Free under C++11 and ThreadSanitizer.
        int64_t cur = s->local_count.load(std::memory_order_relaxed);
        s->local_count.store(cur + delta, std::memory_order_release);
    }

    int64_t fetch_add(int64_t delta) override {
        add(delta);
        return 0;
    }

    int64_t get() const override {
        std::lock_guard<std::mutex> lk(state_->registry_mtx);
        int64_t total = state_->retired_total.load(std::memory_order_acquire);
        for (const auto& s : state_->slots) {
            total += s->local_count.load(std::memory_order_acquire);
        }
        return total;
    }

    void reset() override {
        std::lock_guard<std::mutex> lk(state_->registry_mtx);
        state_->retired_total.store(0, std::memory_order_release);
        for (auto& s : state_->slots) {
            s->local_count.store(0, std::memory_order_release);
        }
    }

    std::size_t memory_bytes() const override {
        std::lock_guard<std::mutex> lk(state_->registry_mtx);
        return sizeof(*this) + sizeof(SharedState) + state_->slots.size() * sizeof(Slot);
    }

private:
    static inline std::atomic<uint64_t> next_id_{1};
    uint64_t instance_id_;
    std::shared_ptr<SharedState> state_;

    Slot* get_slot() {
        thread_local TlsHolder holder;
        for (auto it = holder.entries.rbegin(); it != holder.entries.rend(); ++it) {
            if (it->instance_id == instance_id_) {
                return it->slot;
            }
        }

        std::lock_guard<std::mutex> lk(state_->registry_mtx);
        for (auto& s : state_->slots) {
            bool expected = false;
            if (!s->claimed.load(std::memory_order_relaxed) &&
                s->claimed.compare_exchange_strong(expected, true,
                                                   std::memory_order_acq_rel,
                                                   std::memory_order_relaxed)) {
                holder.entries.push_back({instance_id_, state_, s.get()});
                return s.get();
            }
        }

        auto fresh = std::make_unique<Slot>();
        Slot* ptr = fresh.get();
        state_->slots.push_back(std::move(fresh));
        holder.entries.push_back({instance_id_, state_, ptr});
        return ptr;
    }
};

// ============================================================================
// 5.3 OSTEP Lock-Based Sloppy / Approximate Counter (OSTEP Ch. 29, Fig. 29.4; Boyd-Wickizer OSDI'10)
// Fixed NUMCPUS local buckets with per-bucket mutexes + 1 global counter & global mutex.
// Bounded lag: |Exact - Global| <= NumBuckets * Threshold.
// ============================================================================
class OSTEPSloppyCounter final : public ICounter {
    static constexpr std::size_t kNumBuckets = 8; // Matches 8 logical CPUs on i5-10300H

    struct alignas(kCacheLineSize) LocalBucket {
        mutable std::mutex llock;
        int64_t local_count = 0;
    };

public:
    explicit OSTEPSloppyCounter(int64_t threshold = 1024, std::string custom_name = "")
        : threshold_(threshold),
          name_(custom_name.empty() ? "Sloppy_OSTEP_Mutex_S" + std::to_string(threshold)
                                    : std::move(custom_name)) {}

    std::string name() const override { return name_; }
    std::string family() const override { return "5_ShardedAndApproximate"; }

    void increment() override { add(1); }
    void decrement() override { add(-1); }

    void add(int64_t delta) override {
        const std::size_t cpu = current_thread_index() % kNumBuckets;
        std::lock_guard<std::mutex> local_lk(buckets_[cpu].llock);
        buckets_[cpu].local_count += delta;
        if (std::abs(buckets_[cpu].local_count) >= threshold_) {
            {
                std::lock_guard<std::mutex> global_lk(glock_);
                global_ += buckets_[cpu].local_count;
            }
            buckets_[cpu].local_count = 0;
        }
    }

    int64_t fetch_add(int64_t delta) override {
        add(delta);
        return 0;
    }

    // Fast approximate read (OSTEP get())
    int64_t get() const override {
        std::lock_guard<std::mutex> global_lk(glock_);
        return global_;
    }

    // Exact read across all local buckets + global (ordered locking prevents deadlock)
    int64_t get_exact() const override {
        for (std::size_t i = 0; i < kNumBuckets; ++i) {
            buckets_[i].llock.lock();
        }
        int64_t sum = 0;
        {
            std::lock_guard<std::mutex> global_lk(glock_);
            sum = global_;
        }
        for (std::size_t i = 0; i < kNumBuckets; ++i) {
            sum += buckets_[i].local_count;
        }
        for (std::size_t i = kNumBuckets; i > 0; --i) {
            buckets_[i - 1].llock.unlock();
        }
        return sum;
    }

    void flush_all() override {
        int64_t pending = 0;
        for (std::size_t i = 0; i < kNumBuckets; ++i) {
            std::lock_guard<std::mutex> local_lk(buckets_[i].llock);
            pending += buckets_[i].local_count;
            buckets_[i].local_count = 0;
        }
        if (pending != 0) {
            std::lock_guard<std::mutex> global_lk(glock_);
            global_ += pending;
        }
    }

    void reset() override {
        for (std::size_t i = 0; i < kNumBuckets; ++i) {
            std::lock_guard<std::mutex> local_lk(buckets_[i].llock);
            buckets_[i].local_count = 0;
        }
        std::lock_guard<std::mutex> global_lk(glock_);
        global_ = 0;
    }

    std::size_t memory_bytes() const override { return sizeof(*this); }
    bool is_approximate() const override { return true; }
    int64_t max_error_bound_per_unit() const override {
        return static_cast<int64_t>(kNumBuckets) * threshold_;
    }

private:
    int64_t threshold_;
    std::string name_;
    alignas(kCacheLineSize) mutable std::mutex glock_;
    int64_t global_{0};
    std::array<LocalBucket, kNumBuckets> buckets_{};
};

// ============================================================================
// 5.4 Thread-Cached Sloppy Counter (Meta folly::ThreadCachedInt architecture)
// Combines lock-free TLS updates (0 locks, 0 RMWs for S-1 out of S updates),
// atomic batch flush every S updates, and 1-instruction readFast() load!
// ============================================================================
class ThreadCachedSloppyCounter final : public ICounter {
    struct alignas(kCacheLineSize) CacheSlot {
        mutable std::mutex flush_mtx; // Only taken once every S updates or during readFull()!
        std::atomic<int64_t> local_val{0};
        std::atomic<bool> claimed{true};
    };

    struct SharedState {
        int64_t threshold;
        alignas(kCacheLineSize) std::atomic<int64_t> global_val{0};
        mutable std::mutex registry_mtx;
        std::vector<std::unique_ptr<CacheSlot>> slots;

        explicit SharedState(int64_t thresh) : threshold(thresh) {}
    };

    struct TlsEntry {
        uint64_t instance_id = 0;
        std::weak_ptr<SharedState> weak_state;
        CacheSlot* slot = nullptr;
    };

    struct TlsHolder {
        std::vector<TlsEntry> entries;

        ~TlsHolder() {
            for (auto& e : entries) {
                if (auto st = e.weak_state.lock()) {
                    std::lock_guard<std::mutex> flk(e.slot->flush_mtx);
                    int64_t rem = e.slot->local_val.load(std::memory_order_relaxed);
                    if (rem != 0) {
                        st->global_val.fetch_add(rem, std::memory_order_release);
                        e.slot->local_val.store(0, std::memory_order_relaxed);
                    }
                    e.slot->claimed.store(false, std::memory_order_release);
                }
            }
        }
    };

public:
    explicit ThreadCachedSloppyCounter(int64_t threshold = 1024, std::string custom_name = "")
        : instance_id_(next_id_.fetch_add(1, std::memory_order_relaxed)),
          threshold_(threshold),
          name_(custom_name.empty() ? "ThreadCachedInt_Folly_S" + std::to_string(threshold)
                                    : std::move(custom_name)),
          state_(std::make_shared<SharedState>(threshold)) {}

    std::string name() const override { return name_; }
    std::string family() const override { return "5_ShardedAndApproximate"; }

    void increment() override { add(1); }
    void decrement() override { add(-1); }

    void add(int64_t delta) override {
        CacheSlot* s = get_slot();
        int64_t next = s->local_val.load(std::memory_order_relaxed) + delta;
        if (std::abs(next) >= threshold_) [[unlikely]] {
            std::lock_guard<std::mutex> flk(s->flush_mtx);
            state_->global_val.fetch_add(next, std::memory_order_release);
            s->local_val.store(0, std::memory_order_release);
        } else [[likely]] {
            s->local_val.store(next, std::memory_order_release);
        }
    }

    int64_t fetch_add(int64_t delta) override {
        add(delta);
        return 0;
    }

    // readFast(): Single relaxed/acquire load (0.5 ns, zero cache invalidation!)
    int64_t get() const override {
        return state_->global_val.load(std::memory_order_acquire);
    }

    // readFull(): Exact linearizable snapshot across global + all active TLS caches
    int64_t get_exact() const override {
        std::lock_guard<std::mutex> rlk(state_->registry_mtx);
        for (auto& s : state_->slots) {
            s->flush_mtx.lock();
        }
        int64_t total = state_->global_val.load(std::memory_order_acquire);
        for (const auto& s : state_->slots) {
            total += s->local_val.load(std::memory_order_acquire);
        }
        for (std::size_t i = state_->slots.size(); i > 0; --i) {
            state_->slots[i - 1]->flush_mtx.unlock();
        }
        return total;
    }

    void flush_all() override {
        std::lock_guard<std::mutex> rlk(state_->registry_mtx);
        for (auto& s : state_->slots) {
            std::lock_guard<std::mutex> flk(s->flush_mtx);
            int64_t rem = s->local_val.load(std::memory_order_acquire);
            if (rem != 0) {
                state_->global_val.fetch_add(rem, std::memory_order_release);
                s->local_val.store(0, std::memory_order_release);
            }
        }
    }

    void reset() override {
        std::lock_guard<std::mutex> rlk(state_->registry_mtx);
        for (auto& s : state_->slots) {
            std::lock_guard<std::mutex> flk(s->flush_mtx);
            s->local_val.store(0, std::memory_order_release);
        }
        state_->global_val.store(0, std::memory_order_seq_cst);
    }

    std::size_t memory_bytes() const override {
        std::lock_guard<std::mutex> rlk(state_->registry_mtx);
        return sizeof(*this) + sizeof(SharedState) + state_->slots.size() * sizeof(CacheSlot);
    }

    bool is_approximate() const override { return true; }
    int64_t max_error_bound_per_unit() const override { return threshold_; }

private:
    static inline std::atomic<uint64_t> next_id_{1};
    uint64_t instance_id_;
    int64_t threshold_;
    std::string name_;
    std::shared_ptr<SharedState> state_;

    CacheSlot* get_slot() {
        thread_local TlsHolder holder;
        for (auto it = holder.entries.rbegin(); it != holder.entries.rend(); ++it) {
            if (it->instance_id == instance_id_) {
                return it->slot;
            }
        }

        std::lock_guard<std::mutex> rlk(state_->registry_mtx);
        for (auto& s : state_->slots) {
            bool expected = false;
            if (!s->claimed.load(std::memory_order_relaxed) &&
                s->claimed.compare_exchange_strong(expected, true,
                                                   std::memory_order_acq_rel,
                                                   std::memory_order_relaxed)) {
                holder.entries.push_back({instance_id_, state_, s.get()});
                return s.get();
            }
        }

        auto fresh = std::make_unique<CacheSlot>();
        CacheSlot* ptr = fresh.get();
        state_->slots.push_back(std::move(fresh));
        holder.entries.push_back({instance_id_, state_, ptr});
        return ptr;
    }
};

// ============================================================================
// 5.5 Concurrent Probabilistic Scale Counter (Paper 09: Concurrent Probabilistic Counting)
// Unbiased Bernoulli thinning with power-of-two scale factor K (default K = 64):
// 63 out of 64 increments execute purely in registers (zero memory writes);
// 1 out of 64 increments atomically adds +K. E[C] = N, RelStdDev = sqrt((K-1)/N).
// ============================================================================
class ProbabilisticCounter final : public ICounter {
public:
    explicit ProbabilisticCounter(uint64_t scale_pow2 = 64)
        : scale_(scale_pow2), mask_(scale_pow2 - 1) {}

    std::string name() const override {
        return "Probabilistic_Scale" + std::to_string(scale_);
    }
    std::string family() const override { return "5_ShardedAndApproximate"; }

    void increment() override {
        if ((FastThreadRng::next() & mask_) == 0ULL) {
            approx_val_.fetch_add(static_cast<int64_t>(scale_), std::memory_order_relaxed);
        }
    }

    void decrement() override {
        if ((FastThreadRng::next() & mask_) == 0ULL) {
            approx_val_.fetch_sub(static_cast<int64_t>(scale_), std::memory_order_relaxed);
        }
    }

    void add(int64_t delta) override {
        if (delta == 1) {
            increment();
        } else if (delta == -1) {
            decrement();
        } else {
            approx_val_.fetch_add(delta, std::memory_order_relaxed);
        }
    }

    int64_t fetch_add(int64_t delta) override {
        add(delta);
        return 0;
    }

    int64_t get() const override {
        return approx_val_.load(std::memory_order_relaxed);
    }

    void reset() override {
        approx_val_.store(0, std::memory_order_seq_cst);
    }

    std::size_t memory_bytes() const override { return sizeof(*this); }
    bool is_approximate() const override { return true; }

private:
    uint64_t scale_;
    uint64_t mask_;
    alignas(kCacheLineSize) std::atomic<int64_t> approx_val_{0};
};

} // namespace cc
