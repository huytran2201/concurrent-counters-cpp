#pragma once

#include "common.hpp"
#include <array>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <vector>

namespace cc {

// ============================================================================
// 4.1 Flat Combining Counter (Hendler, Incze, Shavit, Tzafrir - SPAA 2010)
// Threads publish requests in cache-aligned slots; a single combiner lock holder
// batches all active requests into one shared counter update and distributes
// exact linearizable starting values back to each participant.
// ============================================================================
class FlatCombiningCounter final : public ICounter {
    enum ReqState : uint8_t {
        kIdle = 0,
        kPending = 1,
        kDone = 2
    };

    struct alignas(kCacheLineSize) PubNode {
        std::atomic<int64_t> delta{0};
        std::atomic<int64_t> response{0};
        std::atomic<uint8_t> state{kIdle};
        std::atomic<bool> claimed{true};
        std::atomic<PubNode*> next{nullptr};
    };

    struct SharedState {
        alignas(kCacheLineSize) std::atomic<bool> combiner_lock{false};
        alignas(kCacheLineSize) std::atomic<int64_t> value{0};
        alignas(kCacheLineSize) std::atomic<PubNode*> head{nullptr};

        ~SharedState() {
            PubNode* curr = head.load(std::memory_order_acquire);
            while (curr != nullptr) {
                PubNode* nxt = curr->next.load(std::memory_order_relaxed);
                delete curr;
                curr = nxt;
            }
        }
    };

    struct TlsBinding {
        uint64_t instance_id = 0;
        std::weak_ptr<SharedState> weak_state;
        PubNode* node = nullptr;
    };

    struct TlsManager {
        std::vector<TlsBinding> bindings;

        ~TlsManager() {
            for (auto& b : bindings) {
                if (auto st = b.weak_state.lock()) {
                    b.node->claimed.store(false, std::memory_order_release);
                }
            }
        }
    };

public:
    FlatCombiningCounter()
        : instance_id_(next_instance_id_.fetch_add(1, std::memory_order_relaxed)),
          state_(std::make_shared<SharedState>()) {}

    std::string name() const override { return "FlatCombining_SPAA10"; }
    std::string family() const override { return "4_CombiningAndNetworks"; }

    void increment() override { (void)fetch_add(1); }
    void decrement() override { (void)fetch_add(-1); }
    void add(int64_t delta) override { (void)fetch_add(delta); }

    int64_t fetch_add(int64_t delta) override {
        PubNode* my_node = get_thread_node();
        my_node->delta.store(delta, std::memory_order_relaxed);
        my_node->state.store(kPending, std::memory_order_release);

        for (;;) {
            if (my_node->state.load(std::memory_order_acquire) == kDone) {
                int64_t res = my_node->response.load(std::memory_order_relaxed);
                my_node->state.store(kIdle, std::memory_order_relaxed);
                return res;
            }

            if (!state_->combiner_lock.load(std::memory_order_relaxed) &&
                !state_->combiner_lock.exchange(true, std::memory_order_acquire)) {
                run_combiner_pass();
                state_->combiner_lock.store(false, std::memory_order_release);

                if (my_node->state.load(std::memory_order_acquire) == kDone) {
                    int64_t res = my_node->response.load(std::memory_order_relaxed);
                    my_node->state.store(kIdle, std::memory_order_relaxed);
                    return res;
                }
            } else {
                cpu_relax();
            }
        }
    }

    int64_t get() const override {
        return state_->value.load(std::memory_order_acquire);
    }

    void reset() override {
        while (state_->combiner_lock.exchange(true, std::memory_order_acquire)) {
            cpu_relax();
        }
        state_->value.store(0, std::memory_order_release);
        state_->combiner_lock.store(false, std::memory_order_release);
    }

    std::size_t memory_bytes() const override {
        std::size_t nodes = 0;
        PubNode* curr = state_->head.load(std::memory_order_acquire);
        while (curr != nullptr) {
            ++nodes;
            curr = curr->next.load(std::memory_order_relaxed);
        }
        return sizeof(*this) + sizeof(SharedState) + nodes * sizeof(PubNode);
    }

    bool supports_unique_tickets() const override { return true; }

private:
    static inline std::atomic<uint64_t> next_instance_id_{1};
    uint64_t instance_id_;
    std::shared_ptr<SharedState> state_;

    void run_combiner_pass() noexcept {
        int64_t cur = state_->value.load(std::memory_order_relaxed);
        uint64_t combined_count = 0;

        PubNode* p = state_->head.load(std::memory_order_acquire);
        while (p != nullptr) {
            if (p->state.load(std::memory_order_acquire) == kPending) {
                int64_t d = p->delta.load(std::memory_order_relaxed);
                p->response.store(cur, std::memory_order_relaxed);
                cur += d;
                p->state.store(kDone, std::memory_order_release);
                ++combined_count;
            }
            p = p->next.load(std::memory_order_relaxed);
        }

        if (combined_count > 0) {
            state_->value.store(cur, std::memory_order_release);
            auto& tel = tls_telemetry();
            ++tel.combiner_passes;
            tel.combined_requests += combined_count;
        }
    }

    PubNode* get_thread_node() {
        thread_local TlsManager mgr;
        for (auto it = mgr.bindings.rbegin(); it != mgr.bindings.rend(); ++it) {
            if (it->instance_id == instance_id_) {
                return it->node;
            }
        }

        // Try reclaiming an unclaimed node from an exited thread first
        PubNode* curr = state_->head.load(std::memory_order_acquire);
        while (curr != nullptr) {
            bool expected = false;
            if (!curr->claimed.load(std::memory_order_relaxed) &&
                curr->claimed.compare_exchange_strong(expected, true,
                                                      std::memory_order_acq_rel,
                                                      std::memory_order_relaxed)) {
                mgr.bindings.push_back({instance_id_, state_, curr});
                return curr;
            }
            curr = curr->next.load(std::memory_order_relaxed);
        }

        // Allocate and push a fresh publication record
        auto* fresh = new PubNode();
        PubNode* old_head = state_->head.load(std::memory_order_relaxed);
        do {
            fresh->next.store(old_head, std::memory_order_relaxed);
        } while (!state_->head.compare_exchange_weak(
            old_head, fresh,
            std::memory_order_release,
            std::memory_order_relaxed));

        mgr.bindings.push_back({instance_id_, state_, fresh});
        return fresh;
    }
};

// ============================================================================
// 4.2 Software Combining Tree Counter (Goodman 1989; Herlihy, Lim, Shavit 1995)
// 4-phase binary tree (precombine -> combine -> op -> distribute) with per-leaf
// entry gates so arbitrary numbers of threads safely combine logarithmically.
// ============================================================================
class CombiningTreeCounter final : public ICounter {
    static constexpr std::size_t kNumLeaves = 8;
    static constexpr std::size_t kNumNodes = 2 * kNumLeaves - 1; // 15 nodes

    enum class CStatus : uint8_t {
        kIdle,
        kFirst,
        kSecond,
        kResult,
        kRoot
    };

    struct alignas(kCacheLineSize) TreeNode {
        std::mutex mtx;
        std::condition_variable cv;
        CStatus cstatus = CStatus::kIdle;
        bool locked = false;
        int64_t first_val = 0;
        int64_t second_val = 0;
        int64_t result = 0;
        TreeNode* parent = nullptr;

        bool precombine() {
            std::unique_lock<std::mutex> lk(mtx);
            cv.wait(lk, [&] { return !locked; });
            switch (cstatus) {
                case CStatus::kIdle:
                    cstatus = CStatus::kFirst;
                    return true;
                case CStatus::kFirst:
                    locked = true;
                    cstatus = CStatus::kSecond;
                    return false;
                case CStatus::kRoot:
                    return false;
                default:
                    return false;
            }
        }

        int64_t combine(int64_t combined) {
            std::unique_lock<std::mutex> lk(mtx);
            cv.wait(lk, [&] { return !locked; });
            locked = true;
            first_val = combined;
            switch (cstatus) {
                case CStatus::kFirst:
                    return first_val;
                case CStatus::kSecond:
                    return first_val + second_val;
                default:
                    return first_val;
            }
        }

        int64_t op(int64_t combined, std::atomic<int64_t>& root_shadow) {
            std::unique_lock<std::mutex> lk(mtx);
            if (cstatus == CStatus::kRoot) {
                int64_t prior = result;
                result += combined;
                root_shadow.store(result, std::memory_order_release);
                return prior;
            }
            // kSecond: deposit value for partner and wait for distributed result
            second_val = combined;
            locked = false;
            cv.notify_all();
            cv.wait(lk, [&] { return cstatus == CStatus::kResult; });
            int64_t res = result;
            locked = false;
            cstatus = CStatus::kIdle;
            cv.notify_all();
            return res;
        }

        void distribute(int64_t prior) {
            std::unique_lock<std::mutex> lk(mtx);
            if (cstatus == CStatus::kFirst) {
                cstatus = CStatus::kIdle;
                locked = false;
                cv.notify_all();
            } else if (cstatus == CStatus::kSecond) {
                result = prior + first_val;
                cstatus = CStatus::kResult;
                cv.notify_all();
            }
        }
    };

    struct alignas(kCacheLineSize) LeafGate {
        std::mutex mtx;
    };

public:
    CombiningTreeCounter() {
        init_tree();
    }

    std::string name() const override { return "SoftwareCombiningTree"; }
    std::string family() const override { return "4_CombiningAndNetworks"; }

    void increment() override { (void)fetch_add(1); }
    void decrement() override { (void)fetch_add(-1); }
    void add(int64_t delta) override { (void)fetch_add(delta); }

    int64_t fetch_add(int64_t delta) override {
        const std::size_t leaf_idx = current_thread_index() % kNumLeaves;
        std::lock_guard<std::mutex> entry_guard(leaf_gates_[leaf_idx].mtx);

        TreeNode* leaf = &nodes_[kNumLeaves - 1 + leaf_idx];
        TreeNode* node = leaf;

        // Phase 1: Precombine
        while (node->precombine()) {
            node = node->parent;
        }
        TreeNode* stop = node;

        // Phase 2: Combine upward
        TreeNode* stack[8];
        std::size_t depth = 0;
        node = leaf;
        int64_t combined = delta;
        while (node != stop) {
            combined = node->combine(combined);
            stack[depth++] = node;
            node = node->parent;
        }

        // Phase 3: Operation at stop node / root
        int64_t prior = stop->op(combined, root_shadow_);

        // Phase 4: Distribute results downward
        while (depth > 0) {
            stack[--depth]->distribute(prior);
        }
        return prior;
    }

    int64_t get() const override {
        return root_shadow_.load(std::memory_order_acquire);
    }

    void reset() override {
        for (auto& g : leaf_gates_) {
            g.mtx.lock();
        }
        {
            std::lock_guard<std::mutex> root_lk(nodes_[0].mtx);
            nodes_[0].result = 0;
            root_shadow_.store(0, std::memory_order_seq_cst);
        }
        for (std::size_t i = kNumLeaves; i > 0; --i) {
            leaf_gates_[i - 1].mtx.unlock();
        }
    }

    std::size_t memory_bytes() const override { return sizeof(*this); }
    bool supports_unique_tickets() const override { return true; }

private:
    std::array<TreeNode, kNumNodes> nodes_{};
    std::array<LeafGate, kNumLeaves> leaf_gates_{};
    alignas(kCacheLineSize) std::atomic<int64_t> root_shadow_{0};

    void init_tree() {
        nodes_[0].cstatus = CStatus::kRoot;
        nodes_[0].parent = nullptr;
        nodes_[0].result = 0;
        for (std::size_t i = 1; i < kNumNodes; ++i) {
            nodes_[i].cstatus = CStatus::kIdle;
            nodes_[i].parent = &nodes_[(i - 1) / 2];
        }
    }
};

} // namespace cc
