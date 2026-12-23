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

} // namespace cc
