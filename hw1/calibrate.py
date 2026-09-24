"""Fit theta, validate on the random (S, B) points, draw figures.

    python calibrate.py --results results

Calibration in two steps, both on the base grid only (is_validation == False):
  1. Hardware ceilings from the per-layer kernel times in kernels.csv:
       bandwidth   = sum(bytes) / sum(time) over BN, ReLU, MaxPool, GAP
       peak_flops  = sum(FLOPs) / sum(time) over convolutions (GEMM-like algos)
       fft_flops   = the same for conv1 where cuDNN picked FFT
       fft_min_batch = smallest B at which conv1 runs an FFT kernel
  2. Launch overheads t0, t_launch from the end-to-end latencies
     (least squares on log-latency, ceilings from step 1 fixed).
  3. Energy: non-negative least squares for p_static, e_flop, e_byte.

Writes <results>/theta.json, <results>/summary.md and <results>/figures/*.png.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, nnls

import equations as eq

MEMORY_KINDS = ["bn", "relu", "maxpool", "gap"]
MIN_KERNEL_S = 20e-6  # shorter layers are launch-dominated, not used for ceilings
KIND_COLORS = {"conv": "tab:red", "bn": "tab:green", "relu": "tab:olive",
               "maxpool": "tab:cyan", "gap": "tab:blue", "linear": "tab:purple"}


# ---------------------------------------------------------------- data
def module_ops(use_bn=eq.USE_BN):
    """Op name of every child of the nn.Sequential, in order (None = Flatten)."""
    names = []
    for i, _ in enumerate(eq.CONV_SPECS):
        names += [f"conv{i + 1}"] + ([f"bn{i + 1}"] if use_bn else []) + [f"relu{i + 1}"]
        if i in eq.POOL_AFTER:
            names.append(f"maxpool{i + 1}")
    names += ["gap", None]
    for j, _ in enumerate(eq.HEAD_SPECS):
        names.append(f"fc{j + 1}")
        if j < len(eq.HEAD_SPECS) - 1:
            names.append(f"relu_fc{j + 1}")
    return names


def kernel_family(name):
    n = str(name)
    for key, fam in [("fft", "FFT"), ("flip_filter", "FFT"), ("gcgemm", "FFT"),
                     ("winograd", "Winograd"), ("implicit_convolve_sgemm", "implicit GEMM"),
                     ("scudnn", "implicit GEMM"), ("sgemm", "GEMM"), ("gemm", "GEMM")]:
        if key in n:
            return fam
    return None  # layout transforms, offsets, memsets...


def load(results):
    m = pd.read_csv(os.path.join(results, "measurements.csv"))
    m["is_validation"] = m["is_validation"].astype(str).str.lower() == "true"
    ok = m[m["status"] == "ok"].copy()
    for c in ["latency_s", "memory_bytes", "energy_j", "power_w"]:
        ok[c] = ok[c].astype(float)
    k = pd.read_csv(os.path.join(results, "kernels.csv"))
    env = json.load(open(os.path.join(results, "env.json")))
    return m, ok.reset_index(drop=True), k, env


def per_op_times(k, ok):
    """GPU time of every op for every configuration, joined with its FLOPs/bytes."""
    names = module_ops()
    k = k[pd.to_numeric(k["layer_idx"], errors="coerce").notna()].copy()
    k["op"] = [names[int(i)] for i in k["layer_idx"]]
    k = k[k["op"].notna()]
    t = k.groupby(["S", "B", "op"])["duration_us"].sum().reset_index()
    rows = []
    for (S, B), g in t.groupby(["S", "B"]):
        ops = {o["name"]: o for o in eq.layers(S, B)}
        for r in g.itertuples():
            o = ops[r.op]
            rows.append(dict(S=S, B=B, op=r.op, kind=o["kind"], t=r.duration_us * 1e-6,
                             flops=float(o["flops"]), bytes=float(o["bytes"])))
    d = pd.DataFrame(rows)
    return d.merge(ok[["S", "B", "is_validation"]], on=["S", "B"])


def conv1_algorithms(k):
    names = module_ops()
    k = k[pd.to_numeric(k["layer_idx"], errors="coerce").notna()].copy()
    k = k[[names[int(i)] == "conv1" for i in k["layer_idx"]]]
    k["family"] = k["kernel"].map(kernel_family)
    fam = k.dropna(subset=["family"]).groupby(["S", "B"])["family"]
    return fam.agg(lambda s: "FFT" if "FFT" in set(s) else s.mode()[0])


# ---------------------------------------------------------------- fitting
def fit_ceilings(ops, algo):
    tr = ops[~ops["is_validation"] & (ops["t"] > MIN_KERNEL_S)]
    fft_b = algo[algo == "FFT"].index.get_level_values("B")
    fft_min_batch = int(fft_b.min()) if len(fft_b) else 10**9
    is_fft = (tr["op"] == "conv1") & (tr["B"] >= fft_min_batch)
    mem = tr[tr["kind"].isin(MEMORY_KINDS)]
    conv = tr[(tr["kind"] == "conv") & ~is_fft]
    fft = tr[is_fft]
    return {
        "bandwidth": mem["bytes"].sum() / mem["t"].sum(),
        "peak_flops": conv["flops"].sum() / conv["t"].sum(),
        "fft_flops": fft["flops"].sum() / fft["t"].sum() if len(fft) else eq.T4_THETA["fft_flops"],
        "fft_min_batch": fft_min_batch,
    }


def fit_launch(train, ceilings):
    S, B, y = train["S"].values, train["B"].values, train["latency_s"].values

    def theta(z):
        return {"t0": float(np.exp(z[0])), "t_launch": float(np.exp(z[1])), **ceilings}

    res = least_squares(lambda z: np.log(eq.latency(S, B, theta(z))) - np.log(y),
                        np.log([eq.T4_THETA["t0"], eq.T4_THETA["t_launch"]]),
                        loss="soft_l1", f_scale=0.1)
    return theta(res.x)


def fit_energy(train, theta_lat):
    """E = p_static * t + e_flop * F + e_byte * Bytes: linear in the parameters,
    non-negative least squares on relative error."""
    S, B, y = train["S"].values, train["B"].values, train["energy_j"].values
    A = np.stack([eq.latency(S, B, theta_lat), eq.flops(S, B), eq.bytes_moved(S, B)], axis=1)
    scale = A.max(axis=0)
    coef, _ = nnls(A / scale / y[:, None], np.ones_like(y))
    p_static, e_flop, e_byte = coef / scale
    return {"p_static": p_static, "e_flop": e_flop, "e_byte": e_byte, "latency": theta_lat}


def predict(df, theta):
    S, B = df["S"].values, df["B"].values
    return pd.DataFrame({
        "latency_s": eq.latency(S, B, theta["latency"]),
        "memory_bytes": eq.memory(S, B),
        "energy_j": eq.energy(S, B, theta["energy"]),
    }, index=df.index)


def error_table(ok, pred):
    rows = []
    for c, label in [("latency_s", "Latency"), ("memory_bytes", "Memory"), ("energy_j", "Energy")]:
        for split, mask in [("fit", ~ok["is_validation"]), ("validation", ok["is_validation"])]:
            rel = 100 * (pred.loc[mask, c] - ok.loc[mask, c]) / ok.loc[mask, c]
            rows.append({"quantity": label, "split": split, "n": int(mask.sum()),
                         "MAPE_%": rel.abs().mean(), "median_%": rel.median(),
                         "worst_%": rel.loc[rel.abs().idxmax()]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def _save(fig, figdir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, name), dpi=130)
    plt.close(fig)


def plot_panels(ok, fn, col, ylabel, title, name, figdir, by="S", scale=1.0, fft_b=None):
    """One small panel per S (x = B) or per B (x = S): measured points and the
    equation, with the mean absolute error of that panel in its title."""
    x = "B" if by == "S" else "S"
    keys = sorted(ok[by].unique())
    ncols = 4
    nrows = int(np.ceil(len(keys) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.3 * nrows), sharex=True, sharey=True)
    axes = axes.ravel()
    grid = np.geomspace(1, 256, 400) if x == "B" else np.linspace(32, 512, 400)
    for ax, key in zip(axes, keys):
        d = ok[ok[by] == key]
        y = np.array(fn(key, grid) if by == "S" else fn(grid, key), dtype=float) * scale
        if x == "B" and fft_b:
            y[np.searchsorted(grid, fft_b)] = np.nan  # no fake vertical line at the switch
            ax.axvspan(fft_b, 256, color="tab:red", alpha=0.07)
        ax.plot(grid, y, "k-", lw=1.2)
        for val, mk, c in [(False, "o", "tab:blue"), (True, "x", "tab:orange")]:
            dd = d[d["is_validation"] == val]
            ax.scatter(dd[x], dd[col] * scale, marker=mk, color=c, s=26, zorder=3)
        pred = np.asarray(fn(d["S"].values, d["B"].values), dtype=float) * scale
        mape = 100 * np.mean(np.abs(pred / (d[col].values * scale) - 1))
        ax.set_title(f"{by} = {key}   error {mape:.0f}%", fontsize=10)
        ax.set(xscale="log", yscale="log")
        ax.grid(True, which="both", alpha=0.3)
    for ax in axes[len(keys):]:
        ax.axis("off")
    handles = [matplotlib.lines.Line2D([], [], color="k", label="equation"),
               matplotlib.lines.Line2D([], [], color="tab:blue", marker="o", ls="", label="measured, fit"),
               matplotlib.lines.Line2D([], [], color="tab:orange", marker="x", ls="", label="measured, validation")]
    if x == "B" and fft_b:
        handles.append(matplotlib.patches.Patch(color="tab:red", alpha=0.15, label=f"B ≥ {fft_b}: conv1 runs FFT"))
    fig.legend(handles=handles, loc="upper right", ncol=len(handles), fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13)
    fig.supxlabel("batch size B" if x == "B" else "image size S, px")
    fig.supylabel(ylabel)
    _save(fig, figdir, name)


def plot_parity(ok, pred, figdir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (c, label, unit, sc) in zip(axes, [("latency_s", "Latency", "ms", 1e3),
                                               ("memory_bytes", "Memory", "MiB", 2**-20),
                                               ("energy_j", "Energy", "mJ", 1e3)]):
        for val, mk, lab in [(False, "o", "fit"), (True, "x", "validation")]:
            msk = ok["is_validation"] == val
            ax.scatter(ok.loc[msk, c] * sc, pred.loc[msk, c] * sc, marker=mk, s=18, label=lab)
        lo, hi = (ok[c] * sc).min() / 1.5, (ok[c] * sc).max() * 1.5
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="ideal")
        ax.set(xscale="log", yscale="log", xlabel=f"measured, {unit}",
               ylabel=f"predicted, {unit}", title=label)
        ax.legend()
        ax.grid(True, which="both", alpha=0.3)
    _save(fig, figdir, "parity.png")


def plot_error_map(ok, pred, figdir):
    rel = 100 * (pred["latency_s"] - ok["latency_s"]) / ok["latency_s"]
    t = pd.DataFrame({"S": ok["S"], "B": ok["B"], "e": rel}).pivot(index="S", columns="B", values="e")
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(t.values, cmap="RdBu_r", vmin=-50, vmax=50, aspect="auto", origin="lower")
    ax.set_xticks(range(len(t.columns)), t.columns)
    ax.set_yticks(range(len(t.index)), t.index)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            if np.isfinite(t.values[i, j]):
                ax.text(j, i, f"{t.values[i, j]:.0f}", ha="center", va="center", fontsize=7)
    ax.set(xlabel="batch size B", ylabel="image size S, px",
           title="Latency error, %: (predicted − measured) / measured\n"
                 "red = equation too slow, blue = equation too fast")
    fig.colorbar(im, ax=ax, label="%")
    _save(fig, figdir, "latency_error_map.png")


def plot_regimes(ok, theta, figdir):
    lt = theta["latency"]
    colors = ["#9ecae1", "#a1d99b", "#fc9272"]
    labels = ["launch-bound", "memory-bound", "compute-bound"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    ss, bb = np.meshgrid(np.linspace(32, 512, 200), np.geomspace(1, 256, 200))
    r = eq.regime(ss, bb, lt)
    dominant = np.argmax(np.stack([r["launch"], r["memory"], r["compute"]]), axis=0)
    cmap = matplotlib.colors.ListedColormap(colors)
    ax.pcolormesh(ss, bb, dominant, cmap=cmap, vmin=-0.5, vmax=2.5, shading="auto")
    cs = ax.contour(ss, bb, r["launch"], levels=[0.25, 0.5, 0.75], colors="k", linewidths=0.8)
    ax.clabel(cs, fmt=lambda v: f"launch {v:.0%}", fontsize=7)
    ax.scatter(ok["S"], ok["B"], c="k", s=6)
    ax.axhline(lt["fft_min_batch"], color="k", ls="--", lw=1)
    ax.legend(handles=[matplotlib.patches.Patch(color=c, label=l) for c, l in zip(colors, labels)],
              loc="lower right", fontsize=8)
    ax.set(yscale="log", xlabel="image size S, px", ylabel="batch size B",
           title="Largest share of predicted time\ncontours: launch share; dashed: conv1 → FFT")

    b = np.geomspace(1, 256, 300)
    for S, ls in [(64, ":"), (224, "-"), (512, "--")]:
        rs = eq.regime(S, b, lt)
        for key, c in zip(["launch", "memory", "compute"], ["tab:blue", "tab:green", "tab:red"]):
            ax2.plot(b, rs[key], color=c, ls=ls, label=f"{key}, S={S}")
    ax2.axvline(lt["fft_min_batch"], color="gray", ls="--", lw=1)
    ax2.set(xscale="log", ylim=(0, 1), xlabel="batch size B", ylabel="share of predicted latency",
            title="Share of time by regime (colour = regime, line style = S)")
    ax2.legend(fontsize=7, ncol=3)
    ax2.grid(True, which="both", alpha=0.3)
    _save(fig, figdir, "regime_map.png")


def plot_op_roofline(ops, theta, figdir):
    lt = theta["latency"]
    d = ops[ops["t"] > MIN_KERNEL_S]
    ai, perf = d["flops"] / d["bytes"], d["flops"] / d["t"]
    x = np.geomspace(ai.min() / 2, ai.max() * 2, 200)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(x, np.minimum(lt["peak_flops"], lt["bandwidth"] * x) / 1e12, "k-", lw=2,
            label=f"fitted roof: {lt['peak_flops'] / 1e12:.2f} TFLOP/s, "
                  f"{lt['bandwidth'] / 1e9:.0f} GB/s")
    ax.plot(x, np.minimum(8.1e12, 320e9 * x) / 1e12, "k:", lw=1,
            label="T4 datasheet: 8.1 TFLOP/s, 320 GB/s")
    ax.axhline(lt["fft_flops"] / 1e12, color="tab:red", ls="--", lw=1,
               label=f"conv1 FFT: {lt['fft_flops'] / 1e12:.2f} TFLOP/s")
    for kind, c in KIND_COLORS.items():
        msk = d["kind"] == kind
        ax.scatter(ai[msk], perf[msk] / 1e12, s=10, color=c, alpha=0.6, label=kind)
    ax.set(xscale="log", yscale="log", xlabel="arithmetic intensity, FLOP/byte",
           ylabel="achieved, TFLOP/s",
           title="Roofline per layer (profiler kernel times, all (S, B))")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    _save(fig, figdir, "roofline_per_layer.png")


def plot_conv1(ops, algo, ok, figdir):
    c1 = ops[ops["op"] == "conv1"].set_index(["S", "B"])["t"]
    share = (c1 / ok.set_index(["S", "B"])["latency_s"]).rename("share").reset_index()
    t = share.pivot(index="S", columns="B", values="share")
    a = algo.reset_index().pivot(index="S", columns="B", values="family").reindex_like(t)
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(t.values, cmap="Reds", vmin=0, vmax=1, aspect="auto", origin="lower")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            lab = {"FFT": "FFT", "implicit GEMM": "iG", "GEMM": "G", "Winograd": "W"}.get(a.values[i, j], "")
            ax.text(j, i, lab, ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(t.columns)), t.columns)
    ax.set_yticks(range(len(t.index)), t.index)
    ax.set(xlabel="batch size B", ylabel="image size S, px",
           title="conv1 (7×7, 3→32): share of total latency and cuDNN algorithm\n"
                 "iG = implicit GEMM, G = GEMM, FFT = FFT")
    fig.colorbar(im, ax=ax, label="conv1 time / latency")
    _save(fig, figdir, "conv1_algorithm.png")


def load_probe(results):
    paths = [os.path.join(results, f) for f in ("fft_threshold.csv", "fft_benchmark.csv")]
    if not all(os.path.exists(p) for p in paths):
        return None, None
    return pd.read_csv(paths[0]), pd.read_csv(paths[1])


def plot_fft_switch(thr, bench, figdir):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
    for S, c in zip(sorted(thr["S"].unique()), ["tab:blue", "tab:green"]):
        d = thr[thr["S"] == S]
        ax.plot(d["B"], d["conv1_us_per_image"], color=c, lw=1, alpha=0.6)
        for algo, mk in [("GEMM", "o"), ("FFT", "^"), ("Winograd", "s"), ("other", "d")]:
            dd = d[d["algo"] == algo]
            if len(dd):
                ax.scatter(dd["B"], dd["conv1_us_per_image"], color=c, marker=mk, s=22,
                           label=f"S={S}, {algo}")
    ax.set(yscale="log", xlabel="batch size B", ylabel="conv1 time per image, µs",
           title="conv1 alone, B = 60…132: where cuDNN switches algorithm")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)

    lab = [f"S={r.S}\nB={r.B}" for r in bench.itertuples()]
    xs = np.arange(len(bench))
    ax2.bar(xs - 0.2, bench["latency_ms_default"], 0.4, label="cudnn.benchmark = False (default heuristic)")
    ax2.bar(xs + 0.2, bench["latency_ms_autotune"], 0.4, label="cudnn.benchmark = True (autotuner)")
    for i, r in enumerate(bench.itertuples()):
        ax2.text(i - 0.2, r.latency_ms_default, r.conv1_algo_default, ha="center", va="bottom", fontsize=7, rotation=90)
        ax2.text(i + 0.2, r.latency_ms_autotune, r.conv1_algo_autotune, ha="center", va="bottom", fontsize=7, rotation=90)
    ax2.set_xticks(xs, lab, fontsize=8)
    ax2.set(yscale="log", ylabel="whole-network latency, ms",
            title="Same network with the cuDNN autotuner (labels: conv1 algorithm)")
    ax2.legend(fontsize=8)
    ax2.grid(True, axis="y", which="both", alpha=0.3)
    _save(fig, figdir, "fft_switch.png")


def plot_power(ok, env, figdir):
    fig, ax = plt.subplots(figsize=(8, 5))
    sc = ax.scatter(ok["latency_s"] * 1e3, ok["power_w"], c=ok["sm_clock_mhz"], cmap="coolwarm", s=18)
    ax.axhline(env["power_limit_w"], color="k", ls="--", lw=1, label=f"power limit {env['power_limit_w']:.0f} W")
    ax.axhline(env["idle_power_w"], color="gray", ls=":", lw=1, label=f"idle {env['idle_power_w']:.0f} W")
    fig.colorbar(sc, ax=ax, label="SM clock, MHz")
    ax.set(xscale="log", xlabel="latency, ms", ylabel="average GPU power, W",
           title="Power and clock under load: the T4 hits its 70 W cap and throttles")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    _save(fig, figdir, "power_clock.png")


# ---------------------------------------------------------------- summary
def write_summary(path, theta, errors, m, ok, env, algo, thr=None, bench=None):
    lt, et = theta["latency"], theta["energy"]
    total = env["gpu_total_memory_bytes"]
    pred_all = eq.memory(m["S"].values, m["B"].values)
    b = np.arange(1, 8193)
    max_b = int(b[eq.memory(512, b) < total].max())
    fft = algo[algo == "FFT"].reset_index()
    lines = [
        "# Calibration summary", "",
        f"GPU: {env['gpu']}, {total / 2**30:.1f} GiB, power limit {env['power_limit_w']:.0f} W, "
        f"idle {env['idle_power_w']:.0f} W; torch {env['torch']}, CUDA {env['cuda']}, cuDNN {env['cudnn']}.", "",
        "## Fitted parameters", "",
        "| parameter | value | meaning |", "|---|---|---|",
        f"| peak_flops | {lt['peak_flops'] / 1e12:.2f} TFLOP/s | convolution throughput ({lt['peak_flops'] / 8.1e12:.0%} of 8.1 datasheet) |",
        f"| bandwidth | {lt['bandwidth'] / 1e9:.0f} GB/s | BN/ReLU/pool DRAM throughput ({lt['bandwidth'] / 320e9:.0%} of 320 datasheet) |",
        f"| fft_flops | {lt['fft_flops'] / 1e12:.2f} TFLOP/s | useful throughput of conv1 when cuDNN uses FFT |",
        f"| fft_min_batch | {lt['fft_min_batch']} | batch from which cuDNN picks FFT for conv1 |",
        f"| t0 | {lt['t0'] * 1e6:.0f} µs | fixed cost per forward pass |",
        f"| t_launch | {lt['t_launch'] * 1e6:.1f} µs | minimum time of one op (CPU dispatch + launch) |",
        f"| p_static | {et['p_static']:.1f} W | power while the forward pass runs |",
        f"| e_flop | {et['e_flop'] * 1e12:.2f} pJ/FLOP | dynamic energy per FLOP |",
        f"| e_byte | {et['e_byte'] * 1e12:.2f} pJ/byte | dynamic energy per DRAM byte |", "",
        "## Prediction error", "",
        errors.round(1).to_markdown(index=False), "",
        "## Memory and OOM", "",
        f"* measured OOM configurations: {int((m['status'] == 'OOM').sum())}",
        f"* largest predicted peak on the grid: {pred_all.max() / 2**30:.2f} GiB "
        f"(measured {ok['memory_bytes'].max() / 2**30:.2f} GiB) of {total / 2**30:.1f} GiB",
        f"* predicted largest batch that fits at S=512: B = {max_b}", "",
        "## cuDNN switches conv1 to FFT", "",
        f"FFT used for conv1 at {len(fft)} grid configurations, B ∈ {sorted(fft['B'].unique().tolist())}.", "",
        *probe_lines(thr, bench), "",
        "## Clocks and power", "",
        f"SM clock {ok['sm_clock_mhz'].min()}–{ok['sm_clock_mhz'].max()} MHz, "
        f"power {ok['power_w'].min():.0f}–{ok['power_w'].max():.0f} W.",
    ]
    open(path, "w").write("\n".join(lines) + "\n")


def probe_lines(thr, bench):
    if thr is None:
        return ["(run probe_fft.py for the exact threshold and the autotuner comparison)"]
    out = []
    for S, d in thr.groupby("S"):
        first = d[d["algo"] == "FFT"]["B"].min()
        before = d[d["B"] < first]["conv1_us_per_image"].median()
        after = d[d["B"] >= first]["conv1_us_per_image"].median()
        out.append(f"* S={S}: FFT from B = {first}; conv1 per image {before:.1f} → {after:.1f} µs "
                   f"(×{after / before:.1f})")
    out += ["", "| S | B | latency default, ms | conv1 algo | latency autotuner, ms | conv1 algo |",
            "|---|---|---|---|---|---|"]
    for r in bench.itertuples():
        out.append(f"| {r.S} | {r.B} | {r.latency_ms_default:.1f} | {r.conv1_algo_default} | "
                   f"{r.latency_ms_autotune:.1f} | {r.conv1_algo_autotune} |")
    return out


# ---------------------------------------------------------------- main
def main(results="results"):
    m, ok, k, env = load(results)
    figdir = os.path.join(results, "figures")
    os.makedirs(figdir, exist_ok=True)
    for f in os.listdir(figdir):  # drop figures left over from older versions
        if f.endswith(".png"):
            os.remove(os.path.join(figdir, f))

    ops = per_op_times(k, ok)
    algo = conv1_algorithms(k)
    train = ok[~ok["is_validation"]]
    thr, bench = load_probe(results)
    ceilings = fit_ceilings(ops, algo)
    if thr is not None and (thr["algo"] == "FFT").any():
        # exact switch point from the B = 60..132 sweep instead of the coarse grid
        ceilings["fft_min_batch"] = int(thr[thr["algo"] == "FFT"].groupby("S")["B"].min().min())
    theta_lat = fit_launch(train, ceilings)
    theta = {"latency": theta_lat, "energy": fit_energy(train, theta_lat)}

    pred = predict(ok, theta)
    errors = error_table(ok, pred)
    json.dump({**theta, "errors": errors.to_dict(orient="records")},
              open(os.path.join(results, "theta.json"), "w"), indent=2, default=float)
    write_summary(os.path.join(results, "summary.md"), theta, errors, m, ok, env, algo, thr, bench)

    lt, et = theta["latency"], theta["energy"]
    fb = lt["fft_min_batch"]
    plot_panels(ok, lambda s, b: eq.latency(s, b, lt), "latency_s", "latency, ms",
                "Latency vs batch, one panel per image size", "latency_vs_batch.png", figdir,
                "S", 1e3, fb)
    plot_panels(ok, lambda s, b: eq.latency(s, b, lt), "latency_s", "latency, ms",
                "Latency vs image size, one panel per batch", "latency_vs_size.png", figdir,
                "B", 1e3)
    plot_panels(ok, eq.memory, "memory_bytes", "peak memory, MiB",
                "Peak memory vs batch, one panel per image size", "memory_vs_batch.png", figdir,
                "S", 2**-20, fb)
    plot_panels(ok, lambda s, b: eq.energy(s, b, et), "energy_j", "energy, mJ",
                "Energy per forward pass vs batch, one panel per image size", "energy_vs_batch.png",
                figdir, "S", 1e3, fb)
    if thr is not None:
        plot_fft_switch(thr, bench, figdir)
    plot_parity(ok, pred, figdir)
    plot_error_map(ok, pred, figdir)
    plot_regimes(ok, theta, figdir)
    plot_op_roofline(ops, theta, figdir)
    plot_conv1(ops, algo, ok, figdir)
    plot_power(ok, env, figdir)

    print(open(os.path.join(results, "summary.md")).read())
    return theta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    main(p.parse_args().results)
