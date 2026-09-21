"""Where exactly does cuDNN switch conv1 to FFT, and is it a heuristic choice?

    python probe_fft.py --out results

1. threshold: conv1 alone for B = 60..132, S in {64, 224}: which kernels run
   and how long they take (default heuristics, cudnn.benchmark = False).
2. benchmark: the whole network at a few (S, B) with cudnn.benchmark False vs
   True. If the step disappears with the autotuner, the slow FFT is a choice of
   cuDNN's heuristic, not a property of the hardware.

Writes <out>/fft_threshold.csv and <out>/fft_benchmark.csv.
"""
import argparse
import csv
import os
import statistics

import torch
from torch.profiler import ProfilerActivity, profile

from measure import free_cuda, set_flags
from models import build_model


def algo_of(kernel_names):
    names = " ".join(kernel_names)
    if "fft" in names:
        return "FFT"
    if "winograd" in names:
        return "Winograd"
    if "sgemm" in names or "scudnn" in names or "gemm" in names:
        return "GEMM"
    return "other"


def time_ms(fn, x, n=20):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(n):
        start.record()
        fn(x)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def kernels(fn, x):
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn(x)
        torch.cuda.synchronize()
    return [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(out="results"):
    set_flags()
    model = build_model().cuda().eval()
    conv1 = model[0]
    rows = []
    with torch.inference_mode():
        for S in [64, 224]:
            for B in range(60, 133):
                x = torch.randn(B, 3, S, S, device="cuda")
                conv1(x)
                algo = algo_of(kernels(conv1, x))
                ms = time_ms(conv1, x)
                rows.append({"S": S, "B": B, "algo": algo, "conv1_ms": ms, "conv1_us_per_image": 1000 * ms / B})
                del x
            free_cuda()
            print(f"S={S}: FFT from B =",
                  min((r["B"] for r in rows if r["S"] == S and r["algo"] == "FFT"), default=None))
    write(os.path.join(out, "fft_threshold.csv"), rows)

    rows = []
    with torch.inference_mode():
        for S in [64, 224, 512]:
            for B in [64, 128, 256]:
                row = {"S": S, "B": B}
                for bench in [False, True]:
                    torch.backends.cudnn.benchmark = bench
                    x = torch.randn(B, 3, S, S, device="cuda")
                    for _ in range(3):  # benchmark=True autotunes on the first call
                        model(x)
                    tag = "autotune" if bench else "default"
                    row[f"latency_ms_{tag}"] = time_ms(model, x, n=10)
                    row[f"conv1_algo_{tag}"] = algo_of(kernels(conv1, x))
                    del x
                    free_cuda()
                rows.append(row)
                print(row)
    torch.backends.cudnn.benchmark = False
    write(os.path.join(out, "fft_benchmark.csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results")
    main(p.parse_args().out)
