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

// ============================================================================
// 4.3 Bitonic Counting Network Counter (Aspnes, Herlihy, Shavit - JACM 1994)
// Width W = 8 (24 lock-free atomic Balancers across 6 depth stages + 8 output buckets).
// Satisfies quiescent step property & emits bijective unique tickets {0..M-1} for +1 increments!
// ============================================================================
class BitonicCountingNetworkCounter final : public ICounter {
    static constexpr std::size_t kWidth = 8;

    struct alignas(kCacheLineSize) Balancer {
        std::atomic<uint64_t> toggle{0};

        // Atomically flips balancer state: returns 0 (top wire) or 1 (bottom wire).
        std::size_t traverse() noexcept {
            return static_cast<std::size_t>(
                toggle.fetch_xor(1ULL, std::memory_order_relaxed) & 1ULL);
        }

        void reset() noexcept {
            toggle.store(0, std::memory_order_relaxed);
        }
    };

    struct WireStagePair {
        std::size_t top_wire;
        std::size_t bottom_wire;
        std::size_t balancer_id;
    };

    struct alignas(kCacheLineSize) OutputBucket {
        std::atomic<int64_t> count{0};
    };

public:
    BitonicCountingNetworkCounter() {
        build_bitonic_topology();
    }

    std::string name() const override { return "BitonicCountingNetwork_W8"; }
    std::string family() const override { return "4_CombiningAndNetworks"; }

    void increment() override { (void)fetch_add(1); }

    void decrement() override {
        const std::size_t w = route_token(current_thread_index() % kWidth);
        buckets_[w].count.fetch_sub(1, std::memory_order_acq_rel);
    }

    void add(int64_t delta) override {
        if (delta == 1) {
            (void)fetch_add(1);
        } else {
            const std::size_t w = route_token(current_thread_index() % kWidth);
            buckets_[w].count.fetch_add(delta, std::memory_order_acq_rel);
        }
    }

    int64_t fetch_add(int64_t delta) override {
        const std::size_t out_wire = route_token(current_thread_index() % kWidth);
        if (delta == 1) {
            int64_t k = buckets_[out_wire].count.fetch_add(1, std::memory_order_acq_rel);
            return k * static_cast<int64_t>(kWidth) + static_cast<int64_t>(out_wire);
        }
        int64_t prev_bucket = buckets_[out_wire].count.fetch_add(delta, std::memory_order_acq_rel);
        return prev_bucket;
    }

    int64_t get() const override {
        int64_t sum = 0;
        for (std::size_t i = 0; i < kWidth; ++i) {
            sum += buckets_[i].count.load(std::memory_order_acquire);
        }
        return sum;
    }

    void reset() override {
        for (auto& b : balancers_) {
            b.reset();
        }
        for (auto& bkt : buckets_) {
            bkt.count.store(0, std::memory_order_seq_cst);
        }
    }

    std::size_t memory_bytes() const override {
        return sizeof(*this) + balancers_.size() * sizeof(Balancer);
    }

    bool supports_unique_tickets() const override { return true; }

private:
    std::vector<Balancer> balancers_;
    // stages_[d][wire] -> index into stage_gates_ or -1
    std::vector<std::array<int, kWidth>> stage_balancer_for_wire_;
    std::vector<std::array<std::size_t, kWidth>> stage_top_wire_;
    std::vector<std::array<std::size_t, kWidth>> stage_bottom_wire_;
    std::array<OutputBucket, kWidth> buckets_{};

    std::size_t route_token(std::size_t wire) noexcept {
        for (std::size_t s = 0; s < stage_balancer_for_wire_.size(); ++s) {
            int bid = stage_balancer_for_wire_[s][wire];
            if (bid >= 0) {
                std::size_t dir = balancers_[static_cast<std::size_t>(bid)].traverse();
                wire = (dir == 0) ? stage_top_wire_[s][wire] : stage_bottom_wire_[s][wire];
            }
        }
        return wire;
    }

    void add_layer(const std::vector<std::pair<std::size_t, std::size_t>>& pairs,
                   std::size_t& next_balancer_id) {
        std::array<int, kWidth> bal_map{};
        bal_map.fill(-1);
        std::array<std::size_t, kWidth> top_map{};
        std::array<std::size_t, kWidth> bot_map{};
        for (auto [u, v] : pairs) {
            std::size_t top = (u < v) ? u : v;
            std::size_t bot = (u < v) ? v : u;
            int id = static_cast<int>(next_balancer_id++);
            bal_map[top] = id;
            bal_map[bot] = id;
            top_map[top] = top;
            top_map[bot] = top;
            bot_map[top] = bot;
            bot_map[bot] = bot;
        }
        stage_balancer_for_wire_.push_back(bal_map);
        stage_top_wire_.push_back(top_map);
        stage_bottom_wire_.push_back(bot_map);
    }

    // Build exact Aspnes-Herlihy-Shavit Bitonic[8] counting network (6 stages, 24 balancers):
    // Merger[k] takes two interleaved sub-mergers (even-odd per AHS paper Section 3) + final adjacent pairs!
    void build_merger_stages(const std::vector<std::size_t>& wires,
                             std::vector<std::vector<std::pair<std::size_t, std::size_t>>>& layers,
                             std::size_t depth_offset) {
        const std::size_t n = wires.size();
        if (n == 2) {
            if (layers.size() <= depth_offset) layers.resize(depth_offset + 1);
            layers[depth_offset].emplace_back(wires[0], wires[1]);
            return;
        }
        // AHS Merger[2k]: top half X[0..k-1], bottom half Y[0..k-1].
        // Sub-merger 1 gets X_even + Y_odd; Sub-merger 2 gets X_odd + Y_even!
        const std::size_t half = n / 2;
        std::vector<std::size_t> sub1, sub2;
        for (std::size_t i = 0; i < half; ++i) {
            if (i % 2 == 0) sub1.push_back(wires[i]);
            else sub2.push_back(wires[i]);
        }
        for (std::size_t i = 0; i < half; ++i) {
            if (i % 2 == 1) sub1.push_back(wires[half + i]);
            else sub2.push_back(wires[half + i]);
        }
        build_merger_stages(sub1, layers, depth_offset);
        build_merger_stages(sub2, layers, depth_offset);

        // Final layer of Merger[2k] connects adjacent output wires (2i, 2i+1)
        std::size_t final_depth = depth_offset;
        for (std::size_t m = n; m > 2; m >>= 1) ++final_depth;
        if (layers.size() <= final_depth) layers.resize(final_depth + 1);
        for (std::size_t i = 0; i < n; i += 2) {
            layers[final_depth].emplace_back(wires[i], wires[i + 1]);
        }
    }

    std::size_t build_bitonic_stages(const std::vector<std::size_t>& wires,
                                     std::vector<std::vector<std::pair<std::size_t, std::size_t>>>& layers,
                                     std::size_t depth_offset) {
        const std::size_t n = wires.size();
        if (n == 2) {
            build_merger_stages(wires, layers, depth_offset);
            return depth_offset + 1;
        }
        const std::size_t half = n / 2;
        std::vector<std::size_t> top(wires.begin(), wires.begin() + half);
        std::vector<std::size_t> bot(wires.begin() + half, wires.end());
        std::size_t after_top = build_bitonic_stages(top, layers, depth_offset);
        std::size_t after_bot = build_bitonic_stages(bot, layers, depth_offset);
        std::size_t merge_start = (after_top > after_bot) ? after_top : after_bot;
        build_merger_stages(wires, layers, merge_start);

        std::size_t merger_depth = 0;
        for (std::size_t m = n; m >= 2; m >>= 1) ++merger_depth;
        return merge_start + merger_depth;
    }

    void build_bitonic_topology() {
        std::vector<std::size_t> wires(kWidth);
        for (std::size_t i = 0; i < kWidth; ++i) wires[i] = i;

        std::vector<std::vector<std::pair<std::size_t, std::size_t>>> layers;
        build_bitonic_stages(wires, layers, 0);

        std::size_t total_balancers = 0;
        for (const auto& l : layers) total_balancers += l.size();
        balancers_ = std::vector<Balancer>(total_balancers);

        std::size_t next_id = 0;
        for (const auto& l : layers) {
            add_layer(l, next_id);
        }
    }
};

// ============================================================================
// 4.4 Reactive Synchronization Counter (Inspired by Lim & Agarwal - ASPLOS 1994)
// Starts in low-latency single-line atomic mode (O(1) read & write); upon observing
// sustained CAS contention, dynamically switches to cache-aligned sharded mode.
// ============================================================================
class ReactiveCounter final : public ICounter {
    static constexpr std::size_t kNumShards = 16;
    static constexpr uint32_t kEscalateThreshold = 3;

    struct alignas(kCacheLineSize) Shard {
        std::atomic<int64_t> val{0};
    };

public:
    std::string name() const override { return "Reactive_AdaptiveSync"; }
    std::string family() const override { return "4_CombiningAndNetworks"; }

    void increment() override { add(1); }
    void decrement() override { add(-1); }

    void add(int64_t delta) override {
        if (high_contention_.load(std::memory_order_relaxed)) {
            const std::size_t idx = current_thread_index() % kNumShards;
            shards_[idx].val.fetch_add(delta, std::memory_order_relaxed);
            return;
        }

        // Fast low-contention probe via bounded CAS attempts
        int64_t expected = global_.load(std::memory_order_relaxed);
        uint32_t failures = 0;
        while (!global_.compare_exchange_weak(
            expected, expected + delta,
            std::memory_order_acq_rel,
            std::memory_order_relaxed)) {
            ++failures;
            ++tls_telemetry().cas_retries;
            if (failures >= kEscalateThreshold) {
                high_contention_.store(true, std::memory_order_release);
                const std::size_t idx = current_thread_index() % kNumShards;
                shards_[idx].val.fetch_add(delta, std::memory_order_relaxed);
                return;
            }
            cpu_relax();
        }
    }

    int64_t fetch_add(int64_t delta) override {
        add(delta);
        return 0;
    }

    int64_t get() const override {
        int64_t sum = global_.load(std::memory_order_acquire);
        if (high_contention_.load(std::memory_order_acquire)) {
            for (const auto& s : shards_) {
                sum += s.val.load(std::memory_order_relaxed);
            }
        }
        return sum;
    }

    void reset() override {
        high_contention_.store(false, std::memory_order_seq_cst);
        global_.store(0, std::memory_order_seq_cst);
        for (auto& s : shards_) {
            s.val.store(0, std::memory_order_seq_cst);
        }
    }

    std::size_t memory_bytes() const override { return sizeof(*this); }

private:
    alignas(kCacheLineSize) std::atomic<bool> high_contention_{false};
    alignas(kCacheLineSize) std::atomic<int64_t> global_{0};
    std::array<Shard, kNumShards> shards_{};
};

} // namespace cc
