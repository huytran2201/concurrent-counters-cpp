#!/usr/bin/env python3
"""
Generates high-resolution vector (PDF) and raster (PNG) figures plus summary Markdown/LaTeX tables
from the empirical CSV/JSON benchmark outputs of the Concurrent Counters study.
"""

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
})

PALETTE = {
    "StdMutex_Lock": ("#1f77b4", "o", "-"),
    "StdSharedMutex_RWLock": ("#6baed6", "s", "--"),
    "Spinlock_TAS_AtomicFlag": ("#d62728", "^", "-"),
    "Spinlock_TTAS": ("#ff7f0e", "v", "--"),
    "Spinlock_TTAS_ExpBackoff": ("#e6550d", "D", "-"),
    "Spinlock_Ticket_FIFO": ("#9467bd", "P", "--"),
    "Spinlock_MCS_Queue": ("#2ca02c", "s", "-"),
    "Atomic_FetchAdd_SeqCst": ("#17becf", "o", "--"),
    "Atomic_FetchAdd_AcqRel": ("#008b8b", "^", "-."),
    "Atomic_FetchAdd_Relaxed": ("#005f73", "o", "-"),
    "CAS_Strong_NoBackoff": ("#e377c2", "x", ":"),
    "CAS_Weak_NoBackoff": ("#c51b7d", "v", "--"),
    "CAS_ExpBackoff_CpuPause": ("#8c564b", "D", "-"),
    "CAS_Backoff_Yield": ("#bcbd22", "^", "--"),
    "CAS_ExpBackoff_SleepNs": ("#7f7f7f", "X", ":"),
    "FlatCombining_SPAA10": ("#393b79", "s", "-"),
    "SoftwareCombiningTree": ("#637939", "p", "--"),
    "BitonicCountingNetwork_W8": ("#8c6d31", "h", "-"),
    "Reactive_AdaptiveSync": ("#ad494a", "*", "-"),
    "StripedAtomic_Unpadded_FalseSharing": ("#d62728", "x", "--"),
    "StripedAtomic_Padded64B": ("#2ca02c", "o", "-"),
    "ThreadLocal_ExactRegistry": ("#006d2c", "D", "-"),
    "Sloppy_OSTEP_Mutex_S1024": ("#756bb1", "s", "--"),
    "ThreadCachedInt_Folly_S1024": ("#ff7f00", "*", "-"),
    "Probabilistic_Scale64": ("#1b9e77", "^", "-."),
}

SHORT_LABELS = {
    "StdMutex_Lock": "std::mutex (Futex)",
    "StdSharedMutex_RWLock": "std::shared_mutex (RW)",
    "Spinlock_TAS_AtomicFlag": "Spinlock TAS (atomic_flag)",
    "Spinlock_TTAS": "Spinlock TTAS",
    "Spinlock_TTAS_ExpBackoff": "Spinlock TTAS + Backoff",
    "Spinlock_Ticket_FIFO": "Ticket Spinlock (FIFO)",
    "Spinlock_MCS_Queue": "MCS Queue Spinlock",
    "Atomic_FetchAdd_SeqCst": "fetch_add (seq_cst)",
    "Atomic_FetchAdd_AcqRel": "fetch_add (acq_rel)",
    "Atomic_FetchAdd_Relaxed": "fetch_add (relaxed)",
    "CAS_Strong_NoBackoff": "CAS Strong (No Backoff)",
    "CAS_Weak_NoBackoff": "CAS Weak (No Backoff)",
    "CAS_ExpBackoff_CpuPause": "CAS + ExpBackoff (_mm_pause)",
    "CAS_Backoff_Yield": "CAS + Backoff (yield)",
    "CAS_ExpBackoff_SleepNs": "CAS + ExpBackoff (sleep_for ns)",
    "FlatCombining_SPAA10": "Flat Combining (SPAA'10)",
    "SoftwareCombiningTree": "Software Combining Tree",
    "BitonicCountingNetwork_W8": "Bitonic Counting Net (W=8)",
    "Reactive_AdaptiveSync": "Reactive Sync (Lim-Agarwal)",
    "StripedAtomic_Unpadded_FalseSharing": "Striped Atomic (Unpadded - False Sharing)",
    "StripedAtomic_Padded64B": "Striped Atomic (alignas(64))",
    "ThreadLocal_ExactRegistry": "Thread-Local Exact (Registry)",
    "Sloppy_OSTEP_Mutex_S1024": "Sloppy OSTEP Mutex (S=1024)",
    "ThreadCachedInt_Folly_S1024": "ThreadCachedInt Folly (S=1024)",
    "Probabilistic_Scale64": "Probabilistic Scale (K=64)",
}


def style_for(name: str):
    return PALETTE.get(name, ("#333333", "o", "-"))


def label_for(name: str):
    return SHORT_LABELS.get(name, name)


def add_hw_zones(ax):
    ax.axvline(4, color="#555555", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.axvline(8, color="#aa3333", linestyle=":", linewidth=1.0, alpha=0.7)


def save_both(fig, out_dir: Path, stem: str):
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png")
    plt.close(fig)
    print(f"  Saved {stem}.pdf / .png")


def plot_fig1_strong_scaling(df_strong: pd.DataFrame, out_dir: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    g_central = [
        "StdMutex_Lock",
        "Spinlock_TAS_AtomicFlag",
        "Spinlock_MCS_Queue",
        "Atomic_FetchAdd_Relaxed",
        "CAS_Weak_NoBackoff",
        "CAS_ExpBackoff_CpuPause",
        "CAS_ExpBackoff_SleepNs",
        "FlatCombining_SPAA10",
    ]
    for name in g_central:
        sub = df_strong[df_strong["counter_name"] == name].sort_values("threads")
        if sub.empty:
            continue
        c, m, ls = style_for(name)
        ax1.errorbar(
            sub["threads"], sub["time_mean_ms"], yerr=sub["time_std_ms"],
            label=label_for(name), color=c, marker=m, linestyle=ls,
            linewidth=1.8, markersize=5.5, capsize=2.5
        )

    add_hw_zones(ax1)
    ax1.set_yscale("log")
    ax1.set_xticks([1, 2, 4, 6, 8, 16])
    ax1.set_xlabel("Number of Concurrent Threads (N)")
    ax1.set_ylabel("Execution Time for 2.4M Ops (ms, log scale) [Lower is Better]")
    ax1.set_title("(A) Centralized Single-Counter Synchronization")
    ax1.legend(loc="best", framealpha=0.92)

    g_scalable = [
        "Atomic_FetchAdd_Relaxed",
        "FlatCombining_SPAA10",
        "BitonicCountingNetwork_W8",
        "Reactive_AdaptiveSync",
        "StripedAtomic_Unpadded_FalseSharing",
        "StripedAtomic_Padded64B",
        "ThreadLocal_ExactRegistry",
        "Sloppy_OSTEP_Mutex_S1024",
        "ThreadCachedInt_Folly_S1024",
        "Probabilistic_Scale64",
    ]
    for name in g_scalable:
        sub = df_strong[df_strong["counter_name"] == name].sort_values("threads")
        if sub.empty:
            continue
        c, m, ls = style_for(name)
        ax2.errorbar(
            sub["threads"], sub["time_mean_ms"], yerr=sub["time_std_ms"],
            label=label_for(name), color=c, marker=m, linestyle=ls,
            linewidth=1.8, markersize=5.5, capsize=2.5
        )

    add_hw_zones(ax2)
    ax2.set_yscale("log")
    ax2.set_xticks([1, 2, 4, 6, 8, 16])
    ax2.set_xlabel("Number of Concurrent Threads (N)  [ Dotted: 4 Cores | 8 SMT ]")
    ax2.set_ylabel("Execution Time for 2.4M Ops (ms, log scale) [Lower is Better]")
    ax2.set_title("(B) Distributed, Sharded & Relaxed Counters")
    ax2.legend(loc="best", framealpha=0.92, fontsize=8.0)

    fig.suptitle("Strong Scaling Execution Time (Fixed Total Work = 2,400,000 Increments on Intel Core i5-10300H)", y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_both(fig, out_dir, "fig1_strong_scaling_time")


def plot_fig2_weak_scaling(df_weak: pd.DataFrame, out_dir: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    g_central = [
        "StdMutex_Lock",
        "Spinlock_TAS_AtomicFlag",
        "Spinlock_TTAS_ExpBackoff",
        "Spinlock_MCS_Queue",
        "Atomic_FetchAdd_SeqCst",
        "Atomic_FetchAdd_Relaxed",
        "CAS_Weak_NoBackoff",
        "CAS_ExpBackoff_CpuPause",
        "FlatCombining_SPAA10",
    ]
    for name in g_central:
        sub = df_weak[df_weak["counter_name"] == name].sort_values("threads")
        if sub.empty:
            continue
        c, m, ls = style_for(name)
        ax1.errorbar(
            sub["threads"], sub["throughput_mean_mops"], yerr=sub["throughput_std_mops"],
            label=label_for(name), color=c, marker=m, linestyle=ls,
            linewidth=1.8, markersize=5.5, capsize=2.5
        )

    add_hw_zones(ax1)
    ax1.set_xticks([1, 2, 4, 6, 8, 16])
    ax1.set_xlabel("Number of Threads (N)")
    ax1.set_ylabel("Throughput (Mops/s) [Higher is Better]")
    ax1.set_title("(A) Contended Shared-State Counters (Linear Scale)")
    ax1.legend(loc="best", framealpha=0.92, fontsize=8.0)

    g_dist = [
        "Atomic_FetchAdd_Relaxed",
        "BitonicCountingNetwork_W8",
        "Reactive_AdaptiveSync",
        "StripedAtomic_Unpadded_FalseSharing",
        "StripedAtomic_Padded64B",
        "Sloppy_OSTEP_Mutex_S1024",
        "ThreadLocal_ExactRegistry",
        "ThreadCachedInt_Folly_S1024",
        "Probabilistic_Scale64",
    ]
    for name in g_dist:
        sub = df_weak[df_weak["counter_name"] == name].sort_values("threads")
        if sub.empty:
            continue
        c, m, ls = style_for(name)
        ax2.errorbar(
            sub["threads"], sub["throughput_mean_mops"], yerr=sub["throughput_std_mops"],
            label=label_for(name), color=c, marker=m, linestyle=ls,
            linewidth=1.8, markersize=5.5, capsize=2.5
        )

    add_hw_zones(ax2)
    ax2.set_xticks([1, 2, 4, 6, 8, 16])
    ax2.set_xlabel("Number of Threads (N)  [ Dotted: 4 Cores | 8 SMT ]")
    ax2.set_ylabel("Throughput (Mops/s) [Higher is Better]")
    ax2.set_title("(B) Sharded, Thread-Local & Approximate Scaling")
    ax2.legend(loc="best", framealpha=0.92, fontsize=8.0)

    fig.suptitle("Weak Scaling Throughput (500,000 Increments per Thread)", y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_both(fig, out_dir, "fig2_weak_scaling_throughput")


def plot_fig3_spinlocks_and_os_ctx(df_weak: pd.DataFrame, out_dir: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))

    locks = [
        "StdMutex_Lock",
        "StdSharedMutex_RWLock",
        "Spinlock_TAS_AtomicFlag",
        "Spinlock_TTAS",
        "Spinlock_TTAS_ExpBackoff",
        "Spinlock_Ticket_FIFO",
        "Spinlock_MCS_Queue",
    ]
    for name in locks:
        sub = df_weak[df_weak["counter_name"] == name].sort_values("threads")
        if sub.empty:
            continue
        c, m, ls = style_for(name)
        ax1.plot(
            sub["threads"], sub["mean_ns_op"],
            label=label_for(name), color=c, marker=m, linestyle=ls,
            linewidth=1.8, markersize=5.5
        )

    add_hw_zones(ax1)
    ax1.set_yscale("log")
    ax1.set_xticks([1, 2, 4, 6, 8, 16])
    ax1.set_xlabel("Number of Threads (N)")
    ax1.set_ylabel("Mean Latency per Thread-Op (ns/op, log scale)")
    ax1.set_title("(A) Blocking Locks vs Spinlock Evolution (Oversubscription at N=16)")
    ax1.legend(loc="best", framealpha=0.92, fontsize=8.0)

    # Panel B: OS Context Switches at N=8 vs N=16
    ctx_targets = [
        "StdMutex_Lock",
        "Spinlock_TAS_AtomicFlag",
        "Spinlock_MCS_Queue",
        "Atomic_FetchAdd_Relaxed",
        "CAS_Backoff_Yield",
        "CAS_ExpBackoff_SleepNs",
        "ThreadCachedInt_Folly_S1024",
    ]
    sub8 = df_weak[(df_weak["threads"] == 8) & (df_weak["counter_name"].isin(ctx_targets))].set_index("counter_name")
    sub16 = df_weak[(df_weak["threads"] == 16) & (df_weak["counter_name"].isin(ctx_targets))].set_index("counter_name")

    present = [n for n in ctx_targets if n in sub8.index and n in sub16.index]
    x = np.arange(len(present))
    w = 0.22

    vol8 = [max(0.1, sub8.loc[n, "vol_ctx_per_1m"]) for n in present]
    invol8 = [max(0.1, sub8.loc[n, "invol_ctx_per_1m"]) for n in present]
    vol16 = [max(0.1, sub16.loc[n, "vol_ctx_per_1m"]) for n in present]
    invol16 = [max(0.1, sub16.loc[n, "invol_ctx_per_1m"]) for n in present]

    ax2.bar(x - 1.5 * w, vol8, w, label="Voluntary CtxSw (N=8)", color="#1f77b4")
    ax2.bar(x - 0.5 * w, invol8, w, label="Involuntary CtxSw (N=8)", color="#aec7e8")
    ax2.bar(x + 0.5 * w, vol16, w, label="Voluntary CtxSw (N=16)", color="#d62728")
    ax2.bar(x + 1.5 * w, invol16, w, label="Involuntary CtxSw (N=16)", color="#ff9896")

    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels([label_for(n).replace(" (", "\n(") for n in present], rotation=22, ha="right", fontsize=8)
    ax2.set_ylabel("OS Context Switches per 1M Ops (log scale)")
    ax2.set_title("(B) Linux Kernel Scheduler Context Switches (getrusage)")
    ax2.legend(loc="best", fontsize=8.0)

    fig.tight_layout()
    save_both(fig, out_dir, "fig3_spinlock_evolution_and_ctx_switches")


def plot_fig4_cas_backoff(df_ablation: pd.DataFrame, out_dir: Path):
    sub = df_ablation[df_ablation["subtag"] == "4A_BackoffStrategy"].copy()
    if sub.empty:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))
    cas_styles = {
        "CAS_Strong_NoBackoff": ("#e377c2", "x", ":"),
        "CAS_Weak_NoBackoff": ("#c51b7d", "v", "--"),
        "CAS_CpuPause_Max64": ("#fd8d3c", "o", "-."),
        "CAS_CpuPause_Max512": ("#2ca02c", "D", "-"),
        "CAS_CpuPause_Max2048": ("#006d2c", "s", "--"),
        "CAS_Backoff_Yield": ("#9467bd", "^", "--"),
        "CAS_SleepNs_Max256ns": ("#7f7f7f", "P", ":"),
        "CAS_SleepNs_Max4096ns": ("#333333", "X", ":"),
    }

    for name, (c, m, ls) in cas_styles.items():
        s = sub[sub["counter_name"] == name].sort_values("threads")
        if s.empty:
            continue
        ax1.plot(s["threads"], s["throughput_mean_mops"], label=name, color=c, marker=m, linestyle=ls, linewidth=1.8)
        ax2.plot(s["threads"], s["cas_retries_per_op"], label=name, color=c, marker=m, linestyle=ls, linewidth=1.8)

    add_hw_zones(ax1)
    ax1.set_yscale("log")
    ax1.set_xticks([1, 2, 4, 6, 8, 16])
    ax1.set_xlabel("Number of Threads (N)")
    ax1.set_ylabel("Throughput (Mops/s, log scale)")
    ax1.set_title("(A) CAS Throughput Across Backoff Mechanisms")
    ax1.legend(loc="best", fontsize=8.0)

    add_hw_zones(ax2)
    ax2.set_xticks([1, 2, 4, 6, 8, 16])
    ax2.set_xlabel("Number of Threads (N)")
    ax2.set_ylabel("Failed CAS Retries per Successful Increment")
    ax2.set_title("(B) Contention Reduction: CAS Retry Rate per Op")
    ax2.legend(loc="best", fontsize=8.0)

    fig.suptitle("Anatomy of Compare-And-Swap (CAS) & Exponential Backoff Strategies", y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_both(fig, out_dir, "fig4_cas_backoff_anatomy")


def plot_fig5_tail_latency(df_weak: pd.DataFrame, out_dir: Path):
    targets = [
        "StdMutex_Lock",
        "Spinlock_TAS_AtomicFlag",
        "Spinlock_Ticket_FIFO",
        "Spinlock_MCS_Queue",
        "Atomic_FetchAdd_Relaxed",
        "CAS_Weak_NoBackoff",
        "CAS_ExpBackoff_CpuPause",
        "FlatCombining_SPAA10",
        "BitonicCountingNetwork_W8",
        "StripedAtomic_Padded64B",
        "ThreadCachedInt_Folly_S1024",
    ]
    sub = df_weak[(df_weak["threads"] == 8) & (df_weak["counter_name"].isin(targets))].set_index("counter_name")
    present = [n for n in targets if n in sub.index]
    if not present:
        return

    fig, ax = plt.subplots(figsize=(11.8, 4.8))
    x = np.arange(len(present))
    w = 0.26

    p50 = [sub.loc[n, "p50_ns"] for n in present]
    p99 = [sub.loc[n, "p99_ns"] for n in present]
    p999 = [sub.loc[n, "p999_ns"] for n in present]

    ax.bar(x - w, p50, w, label="Median Latency (P50)", color="#2b8cbe")
    ax.bar(x, p99, w, label="Tail Latency (P99)", color="#fdae6b")
    ax.bar(x + w, p999, w, label="Extreme Tail / Starvation (P99.9)", color="#de2d26")

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([label_for(n) for n in present], rotation=26, ha="right", fontsize=8.5)
    ax.set_ylabel("Latency at N=8 Threads (ns, log scale)")
    ax.set_title("Latency & Fairness Profile at N = 8 Threads (P50 vs P99 vs P99.9)")
    ax.legend(loc="best")

    fig.tight_layout()
    save_both(fig, out_dir, "fig5_tail_latency_fairness")


def plot_fig6_workloads(df_work: pd.DataFrame, df_rw: pd.DataFrame, out_dir: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0))

    # Panel A: Work Intensity W
    w_targets = [
        "StdMutex_Lock",
        "Spinlock_TAS_AtomicFlag",
        "Spinlock_MCS_Queue",
        "Atomic_FetchAdd_Relaxed",
        "CAS_Weak_NoBackoff",
        "CAS_ExpBackoff_CpuPause",
        "FlatCombining_SPAA10",
        "Reactive_AdaptiveSync",
        "StripedAtomic_Padded64B",
        "ThreadCachedInt_Folly_S1024",
    ]
    for name in w_targets:
        s = df_work[df_work["counter_name"] == name].sort_values("work_iters")
        if s.empty:
            continue
        c, m, ls = style_for(name)
        ax1.plot(s["work_iters"] + 1, s["throughput_mean_mops"], label=label_for(name),
                 color=c, marker=m, linestyle=ls, linewidth=1.8)

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks([1, 17, 65, 257, 1025])
    ax1.set_xticklabels(["W=0\n(Pure)", "W=16", "W=64", "W=256", "W=1024"])
    ax1.set_xlabel("Non-Critical Local Compute Work Between Increments (W)")
    ax1.set_ylabel("Throughput at N=8 Threads (Mops/s, log scale)")
    ax1.set_title("(A) Realistic Contention Decay & Crossover (N=8)")
    ax1.legend(loc="best", fontsize=7.6)

    # Panel B: Read-Write Mix (equally spaced categorical positions for crisp labels)
    rw_levels = [0, 50, 90, 99]
    rw_pos = {v: idx for idx, v in enumerate(rw_levels)}
    rw_targets = [
        "StdMutex_Lock",
        "StdSharedMutex_RWLock",
        "Spinlock_MCS_Queue",
        "Atomic_FetchAdd_Relaxed",
        "FlatCombining_SPAA10",
        "StripedAtomic_Padded64B",
        "ThreadLocal_ExactRegistry",
        "Sloppy_OSTEP_Mutex_S1024",
        "ThreadCachedInt_Folly_S1024",
    ]
    for name in rw_targets:
        s = df_rw[df_rw["counter_name"] == name].sort_values("read_pct")
        if s.empty:
            continue
        c, m, ls = style_for(name)
        xs = [rw_pos[int(v)] for v in s["read_pct"]]
        ax2.plot(xs, s["throughput_mean_mops"], label=label_for(name),
                 color=c, marker=m, linestyle=ls, linewidth=1.8)

    ax2.set_yscale("log")
    ax2.set_xticks([0, 1, 2, 3])
    ax2.set_xticklabels(["0% Read\n(100% Write)", "50% Read\n50% Write", "90% Read\n10% Write", "99% Read\n1% Write"])
    ax2.set_xlabel("Read Operation Percentage (%)")
    ax2.set_ylabel("Total Throughput at N=8 Threads (Mops/s, log scale)")
    ax2.set_title("(B) Read-vs-Write Duality Across Synchronization Designs (N=8)")
    ax2.legend(loc="best", fontsize=7.6)

    fig.tight_layout()
    save_both(fig, out_dir, "fig6_work_intensity_and_rw_mix")


def plot_fig7_microarch(df_ablation: pd.DataFrame, out_dir: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.7))

    # Panel A: False Sharing
    fs = df_ablation[df_ablation["subtag"] == "4C_FalseSharing"]
    for name in ["StripedAtomic_Unpadded_FalseSharing", "StripedAtomic_Padded64B"]:
        s = fs[fs["counter_name"] == name].sort_values("threads")
        if s.empty:
            continue
        c, m, ls = style_for(name)
        ax1.errorbar(s["threads"], s["throughput_mean_mops"], yerr=s["throughput_std_mops"],
                     label=label_for(name), color=c, marker=m, linestyle=ls, linewidth=2.0, capsize=3)

    add_hw_zones(ax1)
    ax1.set_xticks([1, 2, 4, 6, 8, 16])
    ax1.set_xlabel("Number of Threads (N)")
    ax1.set_ylabel("Throughput (Mops/s)")
    ax1.set_title("(A) False Sharing Impact: Packed Array vs alignas(64)")
    ax1.legend(loc="best")

    # Panel B: C++11 Memory Ordering on x86-64 TSO
    mo = df_ablation[df_ablation["subtag"] == "4B_MemoryOrder"]
    for name in ["Atomic_FetchAdd_SeqCst", "Atomic_FetchAdd_AcqRel", "Atomic_FetchAdd_Relaxed"]:
        s = mo[mo["counter_name"] == name].sort_values("threads")
        if s.empty:
            continue
        c, m, ls = style_for(name)
        ax2.errorbar(s["threads"], s["throughput_mean_mops"], yerr=s["throughput_std_mops"],
                     label=label_for(name), color=c, marker=m, linestyle=ls, linewidth=2.0, capsize=3)

    add_hw_zones(ax2)
    ax2.set_xticks([1, 2, 4, 6, 8, 16])
    ax2.set_xlabel("Number of Threads (N)")
    ax2.set_ylabel("Throughput (Mops/s)")
    ax2.set_title("(B) C++11 Memory Ordering on x86-64 TSO (LOCK XADD)")
    ax2.legend(loc="best")

    fig.tight_layout()
    save_both(fig, out_dir, "fig7_microarch_false_sharing_and_memorder")


def plot_fig8_sloppy_threshold(df_ablation: pd.DataFrame, out_dir: Path):
    sl = df_ablation[df_ablation["subtag"] == "4D_SloppyThreshold"].copy()
    if sl.empty:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))

    for name, color, marker, label, lag_label in [
        ("Sloppy_OSTEP_Mutex", "#756bb1", "s", "OSTEP Sloppy Counter (Per-Bucket Mutex)", "OSTEP Unflushed Residual Lag"),
        ("ThreadCachedInt_Folly", "#ff7f00", "o", "Folly ThreadCachedInt (TLS + Atomic Flush)", "Folly Post-Join Lag (0 via Auto TLS-Dtor Flush)"),
    ]:
        s = sl[sl["counter_name"] == name].sort_values("param_value")
        if s.empty:
            continue
        ax1.errorbar(s["param_value"], s["time_mean_ms"], yerr=s["time_std_ms"],
                     label=label, color=color, marker=marker, linewidth=2.0, capsize=3)
        ax2.plot(s["param_value"], np.maximum(1.0, s["approx_abs_lag"]),
                 label=lag_label, color=color, marker=marker, linewidth=1.9)

    s_vals = sorted(sl["param_value"].unique())
    ax2.plot(s_vals, [8 * x for x in s_vals], color="#d62728", linestyle="--", linewidth=1.6,
             label="Theoretical Max Error Bound (N * S = 8 * S)")

    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("Approximation Threshold S (log2 scale)")
    ax1.set_ylabel("Execution Time for 8M Ops at N=8 (ms) [Lower is Better]")
    ax1.set_title("(A) Execution Time vs Sloppy Threshold S (cf. OSTEP Fig. 29.6)")
    ax1.legend(loc="best", fontsize=8.5)

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xlabel("Approximation Threshold S (log2 scale)")
    ax2.set_ylabel("Absolute Value Lag |Exact - FastRead| (log scale)")
    ax2.set_title("(B) Accuracy Trade-off: Measured Lag vs Bound 8*S")
    ax2.legend(loc="best", fontsize=8.5)

    fig.tight_layout()
    save_both(fig, out_dir, "fig8_sloppy_threshold_tradeoff")


def plot_fig9_gbench(gbench_json_path: Path, out_dir: Path):
    if not gbench_json_path.exists():
        return
    with open(gbench_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for b in data.get("benchmarks", []):
        full = b.get("name", "")
        if "/threads:" not in full or "/iterations:" in full:
            continue
        parts = full.split("/")
        cname = parts[0]
        th = 1
        for p in parts:
            if p.startswith("threads:"):
                th = int(p.split(":")[1])
        ips = b.get("items_per_second", 0.0)
        rows.append({"name": cname, "threads": th, "mops": ips / 1e6})

    if not rows:
        return
    gdf = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    selected = [
        ("G1_StdMutex", "#1f77b4", "o"),
        ("G2_Spinlock_TAS", "#d62728", "^"),
        ("G2_Spinlock_MCS", "#2ca02c", "s"),
        ("G3_FetchAdd_Relaxed", "#005f73", "o"),
        ("G3_CAS_Weak_NoBackoff", "#c51b7d", "v"),
        ("G3_CAS_ExpBackoff_CpuPause", "#8c564b", "D"),
        ("G4_FlatCombining", "#393b79", "s"),
        ("G5_Striped_Unpadded", "#e6550d", "x"),
        ("G5_Striped_Padded64B", "#31a354", "P"),
        ("G5_ThreadCached_Folly_S1024", "#ff7f00", "*"),
    ]
    for name, c, m in selected:
        s = gdf[gdf["name"] == name].sort_values("threads")
        if s.empty:
            continue
        ax.plot(s["threads"], s["mops"], label=name, color=c, marker=m, linewidth=1.8)

    add_hw_zones(ax)
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 4, 8, 16])
    ax.set_xlabel("Number of Threads (N)")
    ax.set_ylabel("Google Benchmark Throughput (Mops/s, log scale)")
    ax.set_title("Independent Cross-Validation via Google Benchmark (UseRealTime)")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8.5)

    fig.tight_layout()
    save_both(fig, out_dir, "fig9_gbench_validation")


def main():
    res_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating figures from {res_dir} -> {fig_dir} ...")

    strong_p = res_dir / "exp1_strong_scaling.csv"
    weak_p = res_dir / "exp1_weak_scaling.csv"
    work_p = res_dir / "exp2_work_intensity.csv"
    rw_p = res_dir / "exp3_read_write_mix.csv"
    abl_p = res_dir / "exp4_ablations.csv"
    gb_p = res_dir / "gbench_results.json"

    if strong_p.exists():
        plot_fig1_strong_scaling(pd.read_csv(strong_p), fig_dir)
    if weak_p.exists():
        df_weak = pd.read_csv(weak_p)
        plot_fig2_weak_scaling(df_weak, fig_dir)
        plot_fig3_spinlocks_and_os_ctx(df_weak, fig_dir)
        plot_fig5_tail_latency(df_weak, fig_dir)
    if abl_p.exists():
        df_abl = pd.read_csv(abl_p)
        plot_fig4_cas_backoff(df_abl, fig_dir)
        plot_fig7_microarch(df_abl, fig_dir)
        plot_fig8_sloppy_threshold(df_abl, fig_dir)
    if work_p.exists() and rw_p.exists():
        plot_fig6_workloads(pd.read_csv(work_p), pd.read_csv(rw_p), fig_dir)
    if gb_p.exists():
        plot_fig9_gbench(gb_p, fig_dir)

    print("All plots generated successfully!")


if __name__ == "__main__":
    main()
