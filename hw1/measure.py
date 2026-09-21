"""Measure latency, peak memory, energy and cuDNN kernels over the (S, B) grid.

    python measure.py --out results

Resumable: configurations already in <out>/measurements.csv are skipped, so a
Colab disconnect only costs the configuration that was running.
"""
import argparse
import csv
import gc
import json
import os
import platform
import statistics
import threading
import time

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile, record_function

from models import build_model

BASE_S = [32, 64, 128, 224, 256, 384, 512]
BASE_B = [1, 2, 4, 8, 16, 32, 64, 128, 256]

MEAS_FIELDS = ["S", "B", "is_validation", "status", "latency_s", "latency_p10_s",
               "latency_p90_s", "n_iter", "memory_bytes", "memory_before_bytes",
               "energy_j", "power_w", "energy_iters", "sm_clock_mhz", "temp_c"]
KERNEL_FIELDS = ["S", "B", "layer_idx", "layer", "kernel", "duration_us"]


# ---------------------------------------------------------------- setup
def set_flags():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def make_grid(seed=0):
    rng = np.random.default_rng(seed)
    s_pool = [s for s in range(32, 513, 16) if s not in BASE_S]
    b_pool = [b for b in range(1, 257) if b & (b - 1)]  # not powers of two
    rand_s = sorted(int(s) for s in rng.choice(s_pool, 4, replace=False))
    rand_b = sorted(int(b) for b in rng.choice(b_pool, 3, replace=False))
    return {"seed": seed, "random_S": rand_s, "random_B": rand_b,
            "S": sorted(BASE_S + rand_s), "B": sorted(BASE_B + rand_b)}


def env_info():
    import pynvml
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
    props = torch.cuda.get_device_properties(0)
    return {
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_memory_bytes": props.total_memory,
        "sm_count": props.multi_processor_count,
        "driver": pynvml.nvmlSystemGetDriverVersion(),
        "power_limit_w": pynvml.nvmlDeviceGetPowerManagementLimit(h) / 1000,
        "max_sm_clock_mhz": pynvml.nvmlDeviceGetMaxClockInfo(h, pynvml.NVML_CLOCK_SM),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


# ---------------------------------------------------------------- energy
class EnergyMeter:
    """Whole-GPU energy via NVML. Uses the hardware energy counter (Volta+);
    falls back to integrating sampled power if the counter is unsupported."""

    def __init__(self, index=0):
        import pynvml
        self.nv = pynvml
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(index)
        try:
            pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h)
            self.counter = True
        except pynvml.NVMLError:
            self.counter = False

    def start(self):
        if self.counter:
            self._e0 = self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h)
            return
        self._samples, self._stop = [], threading.Event()

        def loop():
            while not self._stop.is_set():
                self._samples.append((time.perf_counter(),
                                      self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000))
                time.sleep(0.005)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self):
        """Joules since start()."""
        if self.counter:
            return (self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h) - self._e0) / 1000
        self._stop.set()
        self._thread.join()
        t, p = map(np.array, zip(*self._samples))
        trapz = getattr(np, "trapezoid", None) or np.trapz
        return float(trapz(p, t))

    def clock_and_temp(self):
        return (self.nv.nvmlDeviceGetClockInfo(self.h, self.nv.NVML_CLOCK_SM),
                self.nv.nvmlDeviceGetTemperature(self.h, self.nv.NVML_TEMPERATURE_GPU))

    def idle_power(self, seconds=3.0):
        torch.cuda.synchronize()
        time.sleep(0.5)
        t0 = time.perf_counter()
        self.start()
        time.sleep(seconds)
        return self.stop() / (time.perf_counter() - t0)


# ---------------------------------------------------------------- one config
LABEL = "hw1/"


def forward_by_layer(model, x, sync=False):
    """Same as model(x), with every child wrapped in a profiler range."""
    for i, mod in enumerate(model):
        with record_function(f"{LABEL}{i:02d}/{type(mod).__name__}"):
            x = mod(x)
            if sync:
                torch.cuda.synchronize()
    return x


def _layer_of(evt):
    """Walk up the CPU call stack to the hw1/<idx>/<Module> range."""
    while evt is not None:
        if evt.name.startswith(LABEL):
            _, idx, layer = evt.name.split("/")
            return idx, layer
        evt = evt.cpu_parent
    return "?", "unknown"


def kernels_per_layer(model, x):
    """CUDA kernels launched by each layer in one forward pass.

    The profiler links every kernel to the CPU op that launched it (CUPTI
    correlation id); that op sits inside the layer's record_function range.
    One untimed warm-up step comes first, because the very first profiled
    kernels are sometimes lost while CUPTI initialises."""
    sched = torch.profiler.schedule(wait=0, warmup=1, active=1, repeat=1)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 schedule=sched) as prof:
        for _ in range(2):
            forward_by_layer(model, x, sync=True)
            prof.step()
    rows = []
    for e in prof.events():
        # the layer ranges themselves own only their GPU-side annotation
        if (e.device_type != torch.autograd.DeviceType.CPU or not e.kernels
                or e.name.startswith(LABEL)):
            continue
        idx, layer = _layer_of(e)
        for j, kern in enumerate(e.kernels):
            rows.append({"layer_idx": idx, "layer": layer, "kernel": kern.name,
                         "duration_us": round(kern.duration, 2),
                         "_order": (e.time_range.start, j)})
    rows.sort(key=lambda r: r.pop("_order"))
    return rows


def run_config(model, S, B, meter, warmup=5, min_iter=10, max_iter=200,
               target_s=0.5, energy_s=1.0):
    x = torch.randn(B, 3, S, S, device="cuda")
    with torch.inference_mode():
        for _ in range(warmup):
            y = model(x)
        del y
        torch.cuda.synchronize()

        # peak memory of exactly one forward pass
        mem_before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        y = model(x)
        torch.cuda.synchronize()
        mem_peak = torch.cuda.max_memory_allocated()
        del y

        # latency: median over n timed passes
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        model(x)
        end.record()
        torch.cuda.synchronize()
        one = start.elapsed_time(end) / 1000
        n = int(np.clip(target_s / max(one, 1e-6), min_iter, max_iter))
        times = []
        for _ in range(n):
            start.record()
            model(x)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) / 1000)

        # energy: back-to-back passes for >= energy_s, whole GPU
        n_e = int(max(3, np.ceil(energy_s / statistics.median(times))))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        meter.start()
        for _ in range(n_e):
            model(x)
        torch.cuda.synchronize()
        e_total = meter.stop()
        wall = time.perf_counter() - t0
        clock, temp = meter.clock_and_temp()

        kernels = kernels_per_layer(model, x)

    q = np.percentile(times, [10, 50, 90])
    return {
        "status": "ok", "latency_s": q[1], "latency_p10_s": q[0], "latency_p90_s": q[2],
        "n_iter": n, "memory_bytes": mem_peak, "memory_before_bytes": mem_before,
        "energy_j": e_total / n_e, "power_w": e_total / wall, "energy_iters": n_e,
        "sm_clock_mhz": clock, "temp_c": temp,
    }, kernels


def free_cuda():
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- main
def append_rows(path, fields, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows(rows)


def profile_kernels_only(out, grid, use_bn=True):
    """Re-profile every configuration and rewrite kernels.csv (no timing)."""
    kern_path = os.path.join(out, "kernels.csv")
    tmp_path = kern_path + ".tmp"
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    model = build_model(use_bn=use_bn).cuda().eval()
    configs = [(S, B) for S in grid["S"] for B in grid["B"]]
    for k, (S, B) in enumerate(configs):
        try:
            x = torch.randn(B, 3, S, S, device="cuda")
            with torch.inference_mode():
                model(x)
                rows = kernels_per_layer(model, x)
            del x
        except torch.cuda.OutOfMemoryError:
            rows = []
        free_cuda()
        append_rows(tmp_path, KERNEL_FIELDS, [{"S": S, "B": B, **r} for r in rows])
        unknown = sum(r["layer"] == "unknown" for r in rows)
        print(f"[{k + 1}/{len(configs)}] S={S:3d} B={B:3d}  kernels={len(rows):4d}  unknown={unknown}",
              flush=True)
    os.replace(tmp_path, kern_path)


def main(out="results", seed=0, use_bn=True, kernels_only=False, **run_kw):
    assert torch.cuda.is_available(), "needs a CUDA GPU"
    set_flags()
    os.makedirs(out, exist_ok=True)
    meas_path = os.path.join(out, "measurements.csv")
    kern_path = os.path.join(out, "kernels.csv")

    grid_path = os.path.join(out, "grid.json")
    if os.path.exists(grid_path):
        grid = json.load(open(grid_path))
    else:
        grid = make_grid(seed)
        json.dump(grid, open(grid_path, "w"), indent=2)

    if kernels_only:
        return profile_kernels_only(out, grid, use_bn)

    meter = EnergyMeter(torch.cuda.current_device())
    env_path = os.path.join(out, "env.json")
    if not os.path.exists(env_path):
        env = env_info()
        env["energy_counter"] = meter.counter
        env["idle_power_w"] = meter.idle_power()
        json.dump(env, open(env_path, "w"), indent=2)
    print(json.load(open(env_path)))

    done = set()
    if os.path.exists(meas_path):
        with open(meas_path) as f:
            done = {(int(r["S"]), int(r["B"])) for r in csv.DictReader(f)}

    model = build_model(use_bn=use_bn).cuda().eval()
    configs = [(S, B) for S in grid["S"] for B in grid["B"]]
    for k, (S, B) in enumerate(configs):
        if (S, B) in done:
            continue
        is_val = S in grid["random_S"] or B in grid["random_B"]
        row = {"S": S, "B": B, "is_validation": is_val}
        kernels = []
        try:
            res, kernels = run_config(model, S, B, meter, **run_kw)
            row.update(res)
        except torch.cuda.OutOfMemoryError:
            row.update(status="OOM", memory_bytes="OOM")
        free_cuda()
        append_rows(meas_path, MEAS_FIELDS, [row])
        append_rows(kern_path, KERNEL_FIELDS, [{"S": S, "B": B, **r} for r in kernels])
        if row["status"] == "ok":
            print(f"[{k + 1}/{len(configs)}] S={S:3d} B={B:3d}  "
                  f"lat={row['latency_s'] * 1e3:8.3f} ms  mem={row['memory_bytes'] / 2**20:8.1f} MiB  "
                  f"E={row['energy_j'] * 1e3:8.3f} mJ  P={row['power_w']:5.1f} W  "
                  f"{row['sm_clock_mhz']} MHz {row['temp_c']} C", flush=True)
        else:
            print(f"[{k + 1}/{len(configs)}] S={S:3d} B={B:3d}  OOM", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-bn", action="store_true")
    p.add_argument("--kernels-only", action="store_true",
                   help="only re-profile kernels and rewrite kernels.csv")
    a = p.parse_args()
    main(a.out, a.seed, use_bn=not a.no_bn, kernels_only=a.kernels_only)
