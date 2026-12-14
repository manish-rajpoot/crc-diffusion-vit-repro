"""Best-effort hardware telemetry: GPU temperature/clock/power (nvidia-smi) and CPU load (Windows API).

Sensors must never kill a run: every reader returns ``{}``/``None`` on failure.
"""
from __future__ import annotations

import ctypes
import subprocess
import sys
import threading
import time

SMI_FIELDS = {
    "temp_c": "temperature.gpu", "power_w": "power.draw", "clock_gr_mhz": "clocks.gr", "clock_mem_mhz": "clocks.mem",
    "util_pct": "utilization.gpu", "mem_used_mib": "memory.used",
    "hw_thermal_slowdown": "clocks_event_reasons.hw_thermal_slowdown",
    "sw_thermal_slowdown": "clocks_event_reasons.sw_thermal_slowdown",
    "sw_power_cap": "clocks_event_reasons.sw_power_cap",
}


def gpu_sample() -> dict:
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(SMI_FIELDS.values())}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
    except Exception:
        return {}
    rec = {}
    for k, v in zip(SMI_FIELDS, [x.strip() for x in out.split(",")]):
        try:
            rec[k] = float(v)
        except ValueError:
            rec[k] = v
    return rec


def _cpu_times():
    """(idle, total) CPU time in 100 ns units over all cores, or None if unavailable."""
    if sys.platform != "win32":
        return None
    try:
        idle, kernel, user = ctypes.c_ulonglong(), ctypes.c_ulonglong(), ctypes.c_ulonglong()
        if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            return None
        return idle.value, kernel.value + user.value  # kernel time includes idle time
    except Exception:
        return None


class Sampler:
    """Background thread sampling GPU and CPU every ``interval`` seconds; ``summary()`` aggregates."""

    def __init__(self, interval: float = 5.0):
        self.interval, self.samples = interval, []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        prev = _cpu_times()
        while not self._stop.wait(self.interval):
            rec, now = gpu_sample(), _cpu_times()
            if prev and now and now[1] > prev[1]:
                rec["cpu_load_pct"] = round(100.0 * (1.0 - (now[0] - prev[0]) / (now[1] - prev[1])), 1)
            prev = now
            rec["t"] = round(time.time(), 1)
            self.samples.append(rec)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._thread.join(timeout=15)
        return False

    def summary(self) -> dict:
        def col(k):
            return [s[k] for s in self.samples if isinstance(s.get(k), (int, float))]

        out = {"n_samples": len(self.samples), "interval_s": self.interval}
        for k in ("temp_c", "power_w", "clock_gr_mhz", "util_pct", "cpu_load_pct"):
            v = col(k)
            if v:
                out[k] = {"min": min(v), "mean": round(sum(v) / len(v), 1), "max": max(v)}
        for k in ("hw_thermal_slowdown", "sw_thermal_slowdown", "sw_power_cap"):
            vals = {str(s.get(k)) for s in self.samples if k in s}
            out[k + "_seen"] = sorted(vals)
        return out
