#pragma once

#include "common.hpp"
#include "group0_baselines.hpp"
#include "group1_blocking_locks.hpp"
#include "group2_spinlocks.hpp"
#include "group3_atomics_cas.hpp"
#include "group4_combining_networks.hpp"
#include "group5_sharded_approximate.hpp"

#include <memory>
#include <vector>

namespace cc {

// Instantiates the full catalog of thread-safe concurrent counter implementations.
inline std::vector<std::unique_ptr<ICounter>> make_all_concurrent_counters() {
    std::vector<std::unique_ptr<ICounter>> list;

    // Group 1: Blocking OS Locks
    list.push_back(std::make_unique<MutexCounter>());
    list.push_back(std::make_unique<SharedMutexCounter>());

    // Group 2: Spinlock Evolution
    list.push_back(std::make_unique<TASSpinlockCounter>("Spinlock_TAS_AtomicFlag"));
    list.push_back(std::make_unique<TTASSpinlockCounter>("Spinlock_TTAS"));
    list.push_back(std::make_unique<TTASBackoffSpinlockCounter>("Spinlock_TTAS_ExpBackoff"));
    list.push_back(std::make_unique<TicketLockCounter>("Spinlock_Ticket_FIFO"));
    list.push_back(std::make_unique<MCSLockCounter>());

    // Group 3: Non-Blocking Hardware Atomics & CAS Backoff Variants
    list.push_back(std::make_unique<FetchAddCounter<std::memory_order_seq_cst>>("Atomic_FetchAdd_SeqCst"));
    list.push_back(std::make_unique<FetchAddCounter<std::memory_order_acq_rel>>("Atomic_FetchAdd_AcqRel"));
    list.push_back(std::make_unique<FetchAddCounter<std::memory_order_relaxed>>("Atomic_FetchAdd_Relaxed"));
    list.push_back(std::make_unique<CASCounter<false>>()); // Strong
    list.push_back(std::make_unique<CASCounter<true>>());  // Weak
    list.push_back(std::make_unique<CASBackoffSleepCounter>(16, 4096));
    list.push_back(std::make_unique<CASBackoffYieldCounter>());
    list.push_back(std::make_unique<CASBackoffPauseCounter>(4, 1024));

    // Group 4: Contention Combining & Distributed Coordination
    list.push_back(std::make_unique<FlatCombiningCounter>());
    list.push_back(std::make_unique<CombiningTreeCounter>());
    list.push_back(std::make_unique<BitonicCountingNetworkCounter>());
    list.push_back(std::make_unique<ReactiveCounter>());

    // Group 5: Spatial Sharding, Thread-Local & Approximate Counting
    list.push_back(std::make_unique<StripedUnpaddedCounter>());
    list.push_back(std::make_unique<StripedPaddedCounter>());
    list.push_back(std::make_unique<ThreadLocalExactCounter>());
    list.push_back(std::make_unique<OSTEPSloppyCounter>(1024));
    list.push_back(std::make_unique<ThreadCachedSloppyCounter>(1024));
    list.push_back(std::make_unique<ProbabilisticCounter>(64));

    return list;
}

} // namespace cc
