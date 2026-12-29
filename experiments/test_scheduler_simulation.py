"""Accounting checks for the scheduler simulation. Run: python experiments/test_scheduler_simulation.py"""
import math

import numpy as np

from scheduler_simulation import (breakeven_time, make_traces, simulate_always_on,
                                  simulate_fixed_ttl)

GPU = {"P_base": 70, "P_park": 50, "P_idle": 120, "P_load": 300, "t_load_pytorch": 45}
DAY = 86400


def states(reqs, ttl, dur=1000):
    m = simulate_fixed_ttl([{"timestamp": t, "duration_s": d} for t, d in reqs], GPU, dur, ttl)
    return m.bare_s, m.loading_s, m.resident_s, m.total_cold_starts, m.total_cold_start_latency_s


def test_hand_computed():
    assert states([], 100) == (900, 0, 100, 0, 0)                          # no requests
    assert states([(50, 10)], 100) == (840, 0, 160, 0, 0)                  # warm request
    assert states([(200, 10)], 100) == (100 + 645, 45, 100 + 110, 1, 45)   # one reload
    assert states([(100, 10)], 100)[3] == 0                                # exactly at the timeout
    assert states([(101, 10)], 100)[3] == 1                                # just after it
    assert states([(200, 10), (220, 10)], 100)[3:] == (1, 45 + 25)         # second waits for the load
    assert states([(50, 100), (60, 5)], 100) == (750, 0, 250, 0, 0)        # overlap: last completion counts
    assert states([(980, 10)], 100) == (880, 20, 100, 1, 45)               # load cut off by the horizon


def brute_force(trace, ttl, dur):
    """1 s time-step reference for integer traces."""
    state, left, idle, active, waiting, e, loads = "on", 0, 0, [], [], 0, 0
    arrivals = {}
    for r in trace:
        arrivals.setdefault(int(r["timestamp"]), []).append(int(r["duration_s"]))
    for t in range(dur):
        if state == "load" and left == 0:
            state, active, waiting, idle = "on", waiting, [], 0
        new = arrivals.get(t, [])
        if state == "on" and not active and idle >= ttl and not (new and idle == ttl):
            state = "bare"
        if new and state == "bare":
            state, left, loads = "load", GPU["t_load_pytorch"], loads + 1
        if state == "load":
            waiting += new
            left -= 1
        elif state == "on":
            active += new
            idle = 0 if active else idle + 1
            active = [d - 1 for d in active if d > 1]
        e += GPU[{"on": "P_idle", "load": "P_load", "bare": "P_base"}[state]]
    return e / 3600, loads


def test_against_time_stepping():
    rng = np.random.default_rng(0)
    for _ in range(200):
        dur = 5000
        trace = [{"timestamp": int(t), "duration_s": int(d)} for t, d in
                 zip(sorted(rng.integers(1, dur, rng.integers(0, 40))), rng.integers(1, 90, 40))]
        ttl = int(rng.integers(1, 400))
        m = simulate_fixed_ttl(trace, GPU, dur, ttl)
        e, loads = brute_force(trace, ttl, dur)
        assert math.isclose(m.total_energy_wh, e, abs_tol=1e-6) and m.total_cold_starts == loads


def test_invariants():
    assert breakeven_time(GPU, 45) == (300 - 70) * 45 / 50
    for trace in make_traces().values():
        on = simulate_always_on(trace, GPU, DAY)
        assert on.total_cold_starts == 0 and math.isclose(on.total_energy_wh, 120 * 24)
        assert simulate_fixed_ttl(trace, GPU, DAY, 60).total_energy_wh >= 70 * 24


if __name__ == "__main__":
    test_hand_computed()
    test_against_time_stepping()
    test_invariants()
    print("ok")
