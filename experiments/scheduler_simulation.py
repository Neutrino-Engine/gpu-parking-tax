#!/usr/bin/env python3
"""
Proof-of-Concept Parking Tax Scheduler.

Simulates keep-warm/evict decisions using the breakeven model T* from
the paper. Compares three policies against synthetic request
traces:

  1. Always-On:  Models stay loaded forever (baseline — common practice)
  2. Fixed-TTL:  Evict after a fixed idle timeout (e.g., 5 min, 15 min)
  3. Breakeven:  Fixed TTL whose timeout is T* (our model)

Energy accounting: the GPU is in exactly one state at a time (bare, loading,
or context resident) and the states sum to the simulated duration. Every
policy starts with the model loaded. Loading replaces bare-idle time, requests
that arrive during a load wait for it, overlapping requests are served
concurrently, and the idle timer starts at the last completion. Time spent
serving is charged at context-idle power for every policy, so the comparison
isolates idle power.

Bare-idle and context power are measured. Load power and load time are assumed.

Usage:
    python experiments/scheduler_simulation.py
    python experiments/scheduler_simulation.py --output-dir figures --results-dir analysis/results
"""

import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from pathlib import Path

FIGURES_DIR = Path("figures")
RESULTS_DIR = Path("analysis/results")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ============================================================================
# GPU CONFIGURATIONS (idle power measured; load power and time assumed)
# ============================================================================
GPU_CONFIGS = {
    "H100": {
        "P_base": 71.8,        # bare idle (W)
        "P_park": 49.9,        # CUDA context overhead (W)
        "P_idle": 121.7,       # P_base + P_park
        "P_load": 300,         # assumed loading power (W)
        "t_load_pytorch": 45,  # assumed large-model load time (s)
        "t_load_fast": 10.3,   # ServerlessLLM, LLaMA-2-70B (published)
        "tdp": 700,
    },
    "A100": {
        "P_base": 53.7,
        "P_park": 26.3,
        "P_idle": 80.0,
        "P_load": 300,
        "t_load_pytorch": 45,
        "t_load_fast": 10.3,   # ServerlessLLM, LLaMA-2-70B (published)
        "tdp": 300,
    },
    "L40S": {
        "P_base": 35.6,
        "P_park": 67.2,
        "P_idle": 102.7,
        "P_load": 300,
        "t_load_pytorch": 45,
        "t_load_fast": 10.3,   # ServerlessLLM, LLaMA-2-70B (published)
        "tdp": 350,
    },
}

# Model catalog (for multi-model scenarios)
MODEL_CATALOG = {
    "llama-70b":  {"size_gb": 140, "t_load": 45, "P_load": 300},
    "llama-30b":  {"size_gb": 62,  "t_load": 25, "P_load": 300},
    "llama-8b":   {"size_gb": 16,  "t_load": 8,  "P_load": 200},
    "mistral-7b": {"size_gb": 14,  "t_load": 7,  "P_load": 200},
    "qwen-72b":   {"size_gb": 144, "t_load": 48, "P_load": 300},
}


# ============================================================================
# TRACE GENERATION
# ============================================================================
def generate_poisson_trace(
    rate_per_hour: float,
    duration_hours: float,
    n_models: int = 1,
    seed: int = 42,
) -> list[dict]:
    """Generate Poisson request arrivals for n models."""
    rng = np.random.default_rng(seed)
    trace = []

    model_names = list(MODEL_CATALOG.keys())[:n_models]

    for model_name in model_names:
        # Each model gets its own arrival rate (split evenly or weighted)
        model_rate = rate_per_hour / n_models
        n_requests = rng.poisson(model_rate * duration_hours)
        arrivals = np.sort(rng.uniform(0, duration_hours * 3600, n_requests))

        for t in arrivals:
            trace.append({
                "timestamp": float(t),
                "model": model_name,
                "duration_s": float(rng.exponential(10)),  # inference duration
            })

    trace.sort(key=lambda x: x["timestamp"])
    return trace


def generate_bursty_trace(
    base_rate: float,
    burst_rate: float,
    burst_fraction: float,
    duration_hours: float,
    n_models: int = 1,
    seed: int = 42,
) -> list[dict]:
    """Generate bursty traffic: alternating quiet and busy periods."""
    rng = np.random.default_rng(seed)
    trace = []
    model_names = list(MODEL_CATALOG.keys())[:n_models]

    total_seconds = duration_hours * 3600
    t = 0

    while t < total_seconds:
        # Decide if this period is a burst
        is_burst = rng.random() < burst_fraction
        period_duration = rng.exponential(600)  # ~10 min periods
        rate = burst_rate if is_burst else base_rate

        # Generate arrivals in this period
        period_end = min(t + period_duration, total_seconds)
        n_arrivals = rng.poisson(rate * (period_end - t) / 3600)

        for _ in range(n_arrivals):
            arrival = rng.uniform(t, period_end)
            model = rng.choice(model_names)
            trace.append({
                "timestamp": float(arrival),
                "model": model,
                "duration_s": float(rng.exponential(10)),
            })

        t = period_end

    trace.sort(key=lambda x: x["timestamp"])
    return trace


def generate_diurnal_trace(
    peak_rate: float,
    duration_hours: float,
    n_models: int = 1,
    seed: int = 42,
) -> list[dict]:
    """Generate diurnal traffic pattern (sinusoidal, peaks during business hours)."""
    rng = np.random.default_rng(seed)
    trace = []
    model_names = list(MODEL_CATALOG.keys())[:n_models]

    # Use thinning algorithm for non-homogeneous Poisson process
    total_seconds = duration_hours * 3600
    t = 0

    while t < total_seconds:
        # Rate varies sinusoidally: peak at hour 14 (2 PM), trough at hour 2 (2 AM)
        hour_of_day = (t / 3600) % 24
        rate = peak_rate * (0.2 + 0.8 * max(0, np.sin(np.pi * (hour_of_day - 6) / 12)))

        # Next candidate arrival (using peak rate as upper bound)
        dt = rng.exponential(3600 / peak_rate)
        t += dt

        if t >= total_seconds:
            break

        # Accept/reject (thinning)
        hour_of_day = (t / 3600) % 24
        current_rate = peak_rate * (0.2 + 0.8 * max(0, np.sin(np.pi * (hour_of_day - 6) / 12)))
        if rng.random() < current_rate / peak_rate:
            model = rng.choice(model_names)
            trace.append({
                "timestamp": float(t),
                "model": model,
                "duration_s": float(rng.exponential(10)),
            })

    trace.sort(key=lambda x: x["timestamp"])
    return trace


# ============================================================================
# SCHEDULER POLICIES
# ============================================================================
@dataclass
class SchedulerMetrics:
    """Track energy, time and latency for a scheduling policy."""
    total_energy_wh: float = 0.0
    total_cold_starts: int = 0          # reloads after an eviction
    total_requests: int = 0
    bare_s: float = 0.0
    loading_s: float = 0.0
    resident_s: float = 0.0             # context held, idle or serving
    total_cold_start_latency_s: float = 0.0
    delayed_requests: int = 0
    cold_start_energy_wh: float = 0.0
    idle_energy_wh: float = 0.0


def simulate_fixed_ttl(trace, gpu_config, duration_s, ttl_s, t_load=None):
    """Fixed TTL: evict the model once it has been idle for ttl_s."""
    t_load = gpu_config["t_load_pytorch"] if t_load is None else t_load
    m = SchedulerMetrics(total_requests=len(trace))

    ready = 0.0        # when the current residency starts (loaded at time 0)
    last_done = 0.0    # latest completion so far

    def close_residency(until):
        m.resident_s += max(0.0, min(until, duration_s) - min(ready, duration_s))

    for req in trace:
        t = req["timestamp"]
        if t > last_done + ttl_s:
            # Evicted: stay bare until this request, then load
            evicted = last_done + ttl_s
            close_residency(evicted)
            m.bare_s += t - evicted
            m.loading_s += min(t + t_load, duration_s) - t
            m.total_cold_starts += 1
            ready = last_done = t + t_load
        wait = max(0.0, ready - t)      # also covers arrivals during a load
        m.total_cold_start_latency_s += wait
        m.delayed_requests += wait > 0
        last_done = max(last_done, t + wait + req["duration_s"])

    close_residency(last_done + ttl_s)
    m.bare_s += max(0.0, duration_s - (last_done + ttl_s))

    assert abs(m.bare_s + m.loading_s + m.resident_s - duration_s) < 1e-6
    m.cold_start_energy_wh = gpu_config["P_load"] * m.loading_s / 3600
    m.idle_energy_wh = (gpu_config["P_base"] * m.bare_s
                        + gpu_config["P_idle"] * m.resident_s) / 3600
    m.total_energy_wh = m.cold_start_energy_wh + m.idle_energy_wh
    return m


def simulate_always_on(trace, gpu_config, duration_s):
    """Always-on policy: the model is never evicted."""
    return simulate_fixed_ttl(trace, gpu_config, duration_s, float("inf"))


def simulate_flag(trace, gpu_config, duration_s, recovery=1.0):
    """Model stays loaded; CUDA_DISABLE_PERF_BOOST recovers the idle tax between requests."""
    busy = end = 0.0
    for req in trace:
        start = max(req["timestamp"], end)
        end = max(end, min(req["timestamp"] + req["duration_s"], duration_s))
        busy += max(0.0, end - start)
    idle_w = gpu_config["P_idle"] - recovery * (gpu_config["P_idle"] - gpu_config["P_base"])
    m = SchedulerMetrics(total_requests=len(trace), resident_s=duration_s)
    m.idle_energy_wh = (gpu_config["P_idle"] * busy + idle_w * (duration_s - busy)) / 3600
    m.total_energy_wh = m.idle_energy_wh
    return m


def breakeven_time(gpu_config, t_load):
    """T* = load energy above bare idle / parking tax."""
    return (gpu_config["P_load"] - gpu_config["P_base"]) * t_load / gpu_config["P_park"]


def simulate_breakeven(trace, gpu_config, duration_s, use_fast_loader=False):
    """Breakeven policy: a fixed TTL whose timeout is T*.

    T* needs no arrival model. For Poisson arrivals no finite timeout is
    energy-optimal: evict at once below 1/T* requests per second, never above it.
    """
    t_load = gpu_config["t_load_fast"] if use_fast_loader else gpu_config["t_load_pytorch"]
    T_star = breakeven_time(gpu_config, t_load)
    return simulate_fixed_ttl(trace, gpu_config, duration_s, T_star, t_load), T_star


def make_traces(duration_hours=24, seed=42):
    """The three synthetic traffic patterns used in the paper."""
    return {
        "low": generate_poisson_trace(5, duration_hours, n_models=1, seed=seed),
        "bursty": generate_bursty_trace(base_rate=2, burst_rate=60, burst_fraction=0.3,
                                        duration_hours=duration_hours, n_models=1, seed=seed),
        "diurnal": generate_diurnal_trace(peak_rate=30, duration_hours=duration_hours,
                                          n_models=1, seed=seed),
    }


def robustness(gpu_name="H100", duration_hours=24, n_seeds=1000):
    """Breakeven savings (%) over random traces and over the assumed load power."""
    gpu, dur = GPU_CONFIGS[gpu_name], duration_hours * 3600

    def saving(trace, cfg):
        return 100 * (1 - simulate_breakeven(trace, cfg, dur)[0].total_energy_wh
                      / simulate_always_on(trace, cfg, dur).total_energy_wh)

    runs = {k: [] for k in ("low", "bursty", "diurnal")}
    for seed in range(n_seeds):
        for k, trace in make_traces(duration_hours, seed).items():
            runs[k].append(saving(trace, gpu))
    base = make_traces(duration_hours)
    return {
        "n_seeds": n_seeds,
        "savings_pct": {k: {"mean": float(np.mean(v)), "p2_5": float(np.percentile(v, 2.5)),
                            "p97_5": float(np.percentile(v, 97.5))} for k, v in runs.items()},
        "savings_pct_by_load_power": {
            str(w): {k: saving(t, {**gpu, "P_load": w}) for k, t in base.items()}
            for w in (200, 300, 400)},
        "flag_savings_pct": {
            str(f): {k: 100 * (1 - simulate_flag(t, gpu, dur, f).total_energy_wh
                               / simulate_always_on(t, gpu, dur).total_energy_wh)
                     for k, t in base.items()} for f in (0.95, 1.0)},
    }


# ============================================================================
# SIMULATION RUNNER
# ============================================================================
def run_simulation(
    trace_name: str,
    trace: list[dict],
    gpu_name: str = "H100",
    duration_hours: float = 24,
):
    """Run all policies on a trace and compare."""
    gpu = GPU_CONFIGS[gpu_name]
    duration_s = duration_hours * 3600

    print(f"\n{'=' * 70}")
    print(f"SIMULATION: {trace_name} | GPU: {gpu_name} | Duration: {duration_hours}h")
    print(f"  Requests: {len(trace)}")
    if trace:
        avg_gap = duration_s / len(trace)
        print(f"  Avg inter-arrival: {avg_gap:.1f}s ({avg_gap/60:.1f} min)")
    print(f"{'=' * 70}")

    results = {}

    # Always-on baseline
    ao = simulate_always_on(trace, gpu, duration_s)
    results["always_on"] = ao
    print(f"\n  Always-On:")
    print(f"    Energy: {ao.total_energy_wh:.1f} Wh")
    print(f"    Cold starts: {ao.total_cold_starts}")

    # Fixed TTLs
    for ttl_min in [1, 2, 5, 10, 15, 30, 60]:
        ft = simulate_fixed_ttl(trace, gpu, duration_s, ttl_min * 60)
        results[f"ttl_{ttl_min}min"] = ft
        savings_pct = (1 - ft.total_energy_wh / ao.total_energy_wh) * 100 if ao.total_energy_wh > 0 else 0
        print(f"  TTL {ttl_min:>2}min: {ft.total_energy_wh:>8.1f} Wh | "
              f"Cold starts: {ft.total_cold_starts:>4} | "
              f"Savings: {savings_pct:>5.1f}% | "
              f"Avg latency added: {ft.total_cold_start_latency_s/max(len(trace),1):.2f}s/req")

    # Breakeven (standard loader)
    be, T_star = simulate_breakeven(trace, gpu, duration_s, use_fast_loader=False)
    results["breakeven_standard"] = be
    savings_pct = (1 - be.total_energy_wh / ao.total_energy_wh) * 100 if ao.total_energy_wh > 0 else 0
    print(f"\n  Breakeven (T*={T_star:.0f}s = {T_star/60:.1f}min, standard loader):")
    print(f"    Energy: {be.total_energy_wh:.1f} Wh | Savings: {savings_pct:.1f}%")
    print(f"    Cold starts: {be.total_cold_starts} | "
          f"Avg latency: {be.total_cold_start_latency_s/max(len(trace),1):.2f}s/req")

    # Breakeven (fast loader)
    be_fast, T_star_fast = simulate_breakeven(trace, gpu, duration_s, use_fast_loader=True)
    results["breakeven_fast"] = be_fast
    savings_fast = (1 - be_fast.total_energy_wh / ao.total_energy_wh) * 100 if ao.total_energy_wh > 0 else 0
    print(f"\n  Breakeven (T*={T_star_fast:.0f}s = {T_star_fast/60:.1f}min, fast loader):")
    print(f"    Energy: {be_fast.total_energy_wh:.1f} Wh | Savings: {savings_fast:.1f}%")
    print(f"    Cold starts: {be_fast.total_cold_starts} | "
          f"Avg latency: {be_fast.total_cold_start_latency_s/max(len(trace),1):.2f}s/req")

    return results, T_star, T_star_fast


# ============================================================================
# FIGURES
# ============================================================================
def plot_energy_comparison(all_results: dict):
    """Bar chart comparing energy across policies and traffic patterns."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=False)

    for ax_idx, (trace_name, sim_results) in enumerate(all_results.items()):
        ax = axes[ax_idx]

        policies = []
        energies = []
        cold_starts = []
        colors = []

        # Always-on
        ao = sim_results["always_on"]
        policies.append("Always-On")
        energies.append(ao.total_energy_wh)
        cold_starts.append(ao.total_cold_starts)
        colors.append("#94a3b8")

        # Selected TTLs
        for ttl_min, color in [(5, "#fbbf24"), (15, "#f59e0b")]:
            key = f"ttl_{ttl_min}min"
            if key in sim_results:
                ft = sim_results[key]
                policies.append(f"TTL {ttl_min}m")
                energies.append(ft.total_energy_wh)
                cold_starts.append(ft.total_cold_starts)
                colors.append(color)

        # Breakeven
        be = sim_results["breakeven_standard"]
        policies.append("Breakeven\n(standard)")
        energies.append(be.total_energy_wh)
        cold_starts.append(be.total_cold_starts)
        colors.append("#3b82f6")

        be_fast = sim_results["breakeven_fast"]
        policies.append("Breakeven\n(fast load)")
        energies.append(be_fast.total_energy_wh)
        cold_starts.append(be_fast.total_cold_starts)
        colors.append("#06b6d4")

        x = np.arange(len(policies))
        bars = ax.bar(x, energies, color=colors, edgecolor="black", linewidth=0.5,
                      width=0.7)

        # Annotate savings vs always-on
        for i, (e, cs) in enumerate(zip(energies, cold_starts)):
            if i == 0:
                continue
            savings = (1 - e / energies[0]) * 100
            ax.text(i, e + max(energies) * 0.02,
                    f"-{savings:.0f}%\n({cs} cs)",
                    ha="center", va="bottom", fontsize=7, color="#333")

        ax.set_xticks(x)
        ax.set_xticklabels(policies, fontsize=8)
        ax.set_ylabel("Energy (Wh)" if ax_idx == 0 else "")
        ax.set_title(trace_name, fontweight="bold")

    fig.suptitle("Energy Savings: Scheduling Policies vs Always-On (H100, 24h)",
                 fontweight="bold", fontsize=12, y=1.03)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_scheduler_comparison.pdf")
    fig.savefig(FIGURES_DIR / "fig_scheduler_comparison.png")
    plt.close(fig)
    print(f"\nSaved scheduler comparison to {FIGURES_DIR / 'fig_scheduler_comparison.png'}")


def plot_rate_sweep(gpu_name="H100"):
    """Show energy savings as a function of request rate."""
    gpu = GPU_CONFIGS[gpu_name]
    duration_hours = 24
    duration_s = duration_hours * 3600

    rates = np.logspace(-1, 2, 30)  # 0.1 to 100 req/hr
    savings_standard = []
    savings_fast = []
    savings_ttl5 = []

    for rate in rates:
        trace = generate_poisson_trace(rate, duration_hours, n_models=1, seed=42)
        ao = simulate_always_on(trace, gpu, duration_s)

        be, _ = simulate_breakeven(trace, gpu, duration_s, use_fast_loader=False)
        be_f, _ = simulate_breakeven(trace, gpu, duration_s, use_fast_loader=True)
        ttl5 = simulate_fixed_ttl(trace, gpu, duration_s, 5 * 60)

        s_std = (1 - be.total_energy_wh / ao.total_energy_wh) * 100 if ao.total_energy_wh > 0 else 0
        s_fast = (1 - be_f.total_energy_wh / ao.total_energy_wh) * 100 if ao.total_energy_wh > 0 else 0
        s_ttl = (1 - ttl5.total_energy_wh / ao.total_energy_wh) * 100 if ao.total_energy_wh > 0 else 0

        savings_standard.append(s_std)
        savings_fast.append(s_fast)
        savings_ttl5.append(s_ttl)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogx(rates, savings_standard, "o-", color="#3b82f6", label="Breakeven (standard loader)", markersize=4)
    ax.semilogx(rates, savings_fast, "s-", color="#06b6d4", label="Breakeven (fast loader)", markersize=4)
    ax.semilogx(rates, savings_ttl5, "^--", color="#f59e0b", label="Fixed TTL (5 min)", markersize=4, alpha=0.7)

    # Mark the critical rate λ*
    lambda_star = 3600 / breakeven_time(gpu, gpu["t_load_pytorch"])
    ax.axvline(lambda_star, color="#ef4444", linestyle=":", linewidth=1.5,
               label=f"$\\lambda^*$ = {lambda_star:.1f} req/hr")

    ax.set_xlabel("Request Rate (req/hr)")
    ax.set_ylabel("Energy Savings vs Always-On (%)")
    ax.set_title(f"Breakeven Scheduler: Energy Savings by Traffic Rate ({gpu_name})",
                 fontweight="bold")
    ax.legend(fontsize=8)
    ax.set_ylim(-5, 100)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_scheduler_rate_sweep.pdf")
    fig.savefig(FIGURES_DIR / "fig_scheduler_rate_sweep.png")
    plt.close(fig)
    print(f"Saved rate sweep to {FIGURES_DIR / 'fig_scheduler_rate_sweep.png'}")


def plot_cross_architecture():
    """Compare breakeven savings across GPU architectures."""
    rates = np.logspace(-1, 2, 25)
    duration_hours = 24
    duration_s = duration_hours * 3600

    fig, ax = plt.subplots(figsize=(7, 4.5))
    gpu_colors = {"H100": "#3b82f6", "A100": "#10b981", "L40S": "#f59e0b"}

    for gpu_name, color in gpu_colors.items():
        gpu = GPU_CONFIGS[gpu_name]
        savings = []
        for rate in rates:
            trace = generate_poisson_trace(rate, duration_hours, n_models=1, seed=42)
            ao = simulate_always_on(trace, gpu, duration_s)
            be, _ = simulate_breakeven(trace, gpu, duration_s, use_fast_loader=False)
            s = (1 - be.total_energy_wh / ao.total_energy_wh) * 100 if ao.total_energy_wh > 0 else 0
            savings.append(s)

        lambda_star = 3600 / breakeven_time(gpu, gpu["t_load_pytorch"])
        ax.semilogx(rates, savings, "o-", color=color, markersize=4,
                     label=f"{gpu_name} ($\\lambda^*$={lambda_star:.1f}/hr)")

    ax.set_xlabel("Request Rate (req/hr)")
    ax.set_ylabel("Energy Savings vs Always-On (%)")
    ax.set_title("Breakeven Scheduler Savings Across GPU Architectures",
                 fontweight="bold")
    ax.legend(fontsize=8)
    ax.set_ylim(-5, 100)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_scheduler_cross_arch.pdf")
    fig.savefig(FIGURES_DIR / "fig_scheduler_cross_arch.png")
    plt.close(fig)
    print(f"Saved cross-architecture comparison to {FIGURES_DIR / 'fig_scheduler_cross_arch.png'}")


# ============================================================================
# MAIN
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Parking Tax Scheduler Simulator")
    parser.add_argument("--gpu", type=str, default="H100", choices=list(GPU_CONFIGS.keys()))
    parser.add_argument("--duration", type=float, default=24, help="Simulation duration in hours")
    parser.add_argument("--output-dir", type=str, default="figures")
    parser.add_argument("--results-dir", type=str, default="analysis/results")
    parser.add_argument("--seeds", type=int, default=1000, help="Random traces for the robustness check")
    args = parser.parse_args()

    global FIGURES_DIR
    FIGURES_DIR = Path(args.output_dir)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PARKING TAX SCHEDULER — PROOF OF CONCEPT")
    print("=" * 70)

    all_results = {}

    # Scenario 1: Steady low traffic (5 req/hr — below λ* for most GPUs)
    traces = make_traces(args.duration)
    trace_low = traces["low"]
    results_low, T_star, T_star_fast = run_simulation(
        "Low Traffic (5 req/hr)", trace_low, args.gpu, args.duration
    )
    all_results["Low Traffic\n(5 req/hr)"] = results_low

    # Scenario 2: Bursty traffic
    trace_bursty = traces["bursty"]
    results_bursty, _, _ = run_simulation(
        "Bursty Traffic", trace_bursty, args.gpu, args.duration
    )
    all_results["Bursty Traffic\n(2/60 req/hr)"] = results_bursty

    # Scenario 3: Diurnal pattern
    trace_diurnal = traces["diurnal"]
    results_diurnal, _, _ = run_simulation(
        "Diurnal Pattern (peak 30 req/hr)", trace_diurnal, args.gpu, args.duration
    )
    all_results["Diurnal Pattern\n(peak 30 req/hr)"] = results_diurnal

    # Generate figures
    print(f"\n{'=' * 70}")
    print("GENERATING FIGURES")
    print(f"{'=' * 70}")

    plot_energy_comparison(all_results)
    plot_rate_sweep(args.gpu)
    plot_cross_architecture()

    # Save numerical results
    def metrics_to_dict(m):
        return {
            "total_energy_wh": m.total_energy_wh,
            "cold_starts": m.total_cold_starts,
            "requests": m.total_requests,
            "cold_start_energy_wh": m.cold_start_energy_wh,
            "idle_energy_wh": m.idle_energy_wh,
            "avg_cold_start_latency_s": m.total_cold_start_latency_s / max(m.total_requests, 1),
            "delayed_requests": m.delayed_requests,
            "bare_s": m.bare_s,
            "loading_s": m.loading_s,
            "resident_s": m.resident_s,
        }

    json_results = {}
    for trace_name, sim_results in all_results.items():
        trace_key = trace_name.replace("\n", " ").strip()
        json_results[trace_key] = {
            policy: metrics_to_dict(m) if isinstance(m, SchedulerMetrics) else {
                "metrics": metrics_to_dict(m[0]) if isinstance(m, tuple) else metrics_to_dict(m)
            }
            for policy, m in sim_results.items()
        }

    json_results["breakeven_times"] = {
        "T_star_standard_s": T_star,
        "T_star_fast_s": T_star_fast,
        "T_star_standard_min": T_star / 60,
        "T_star_fast_min": T_star_fast / 60,
    }

    json_results["robustness"] = robustness(args.gpu, args.duration, args.seeds)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    output_file = results_dir / "scheduler_results.json"
    with open(output_file, "w") as f:
        json.dump(json_results, f, indent=2, default=str)
    print(f"\nResults saved to {output_file}")

    # Print paper-ready summary
    print(f"\n{'=' * 70}")
    print("PAPER-READY SUMMARY")
    print(f"{'=' * 70}")
    print(f"  Breakeven time T* (standard): {T_star:.0f}s ({T_star/60:.1f} min)")
    print(f"  Breakeven time T* (fast):     {T_star_fast:.0f}s ({T_star_fast/60:.1f} min)")

    for trace_name, sim_results in all_results.items():
        ao_energy = sim_results["always_on"].total_energy_wh
        be_energy = sim_results["breakeven_standard"].total_energy_wh
        savings = (1 - be_energy / ao_energy) * 100 if ao_energy > 0 else 0
        cs = sim_results["breakeven_standard"].total_cold_starts
        print(f"\n  {trace_name.replace(chr(10), ' ')}:")
        print(f"    Always-on: {ao_energy:.0f} Wh | Breakeven: {be_energy:.0f} Wh")
        print(f"    Savings: {savings:.1f}% | Cold starts: {cs}")


if __name__ == "__main__":
    main()
