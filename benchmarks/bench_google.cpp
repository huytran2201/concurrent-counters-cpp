#include <benchmark/benchmark.h>
#include "counters/registry.hpp"

using namespace cc;

namespace {

void BM_ConcurrentIncrement(benchmark::State& state, std::shared_ptr<ICounter> counter) {
    for (auto _ : state) {
        counter->increment();
    }
    state.SetItemsProcessed(state.iterations());
}

void RegisterCounterBenchmarks() {
    const std::vector<int> threads = {1, 2, 4, 8, 16};

    auto reg = [&](const char* bench_name, auto factory, bool is_fifo_spin = false) {
        std::shared_ptr<ICounter> counter(factory().release());
        for (int t : threads) {
            auto* b = benchmark::RegisterBenchmark(
                bench_name, [counter](benchmark::State& st) { BM_ConcurrentIncrement(st, counter); });
            b->UseRealTime()->Unit(benchmark::kNanosecond)->Threads(t);
            if (is_fifo_spin && t > 8) {
                b->Iterations(60); // Avoid multi-minute CFS oversubscription convoy during calibration
            }
        }
    };

    reg("G1_StdMutex", [] { return std::make_unique<MutexCounter>(); });
    reg("G2_Spinlock_TAS", [] { return std::make_unique<TASSpinlockCounter>("TAS"); });
    reg("G2_Spinlock_TTAS_Backoff", [] { return std::make_unique<TTASBackoffSpinlockCounter>("TTAS_BO"); });
    reg("G2_Spinlock_MCS", [] { return std::make_unique<MCSLockCounter>(); }, true);
    reg("G3_FetchAdd_SeqCst", [] { return std::make_unique<FetchAddCounter<std::memory_order_seq_cst>>("FA_SC"); });
    reg("G3_FetchAdd_Relaxed", [] { return std::make_unique<FetchAddCounter<std::memory_order_relaxed>>("FA_RLX"); });
    reg("G3_CAS_Weak_NoBackoff", [] { return std::make_unique<CASCounter<true>>(); });
    reg("G3_CAS_ExpBackoff_CpuPause", [] { return std::make_unique<CASBackoffPauseCounter>(4, 1024); });
    reg("G4_FlatCombining", [] { return std::make_unique<FlatCombiningCounter>(); });
    reg("G4_BitonicCountingNet", [] { return std::make_unique<BitonicCountingNetworkCounter>(); });
    reg("G5_Striped_Unpadded", [] { return std::make_unique<StripedUnpaddedCounter>(); });
    reg("G5_Striped_Padded64B", [] { return std::make_unique<StripedPaddedCounter>(); });
    reg("G5_ThreadLocal_Exact", [] { return std::make_unique<ThreadLocalExactCounter>(); });
    reg("G5_Sloppy_OSTEP_S1024", [] { return std::make_unique<OSTEPSloppyCounter>(1024); });
    reg("G5_ThreadCached_Folly_S1024", [] { return std::make_unique<ThreadCachedSloppyCounter>(1024); });
}

struct AutoRegistrar {
    AutoRegistrar() { RegisterCounterBenchmarks(); }
} g_registrar;

} // namespace

BENCHMARK_MAIN();
