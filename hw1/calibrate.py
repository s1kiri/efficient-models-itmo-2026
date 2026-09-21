"""Fit theta on the base grid, validate on the random points, draw figures.

    python calibrate.py --results results

Writes <results>/theta.json and <results>/figures/*.png.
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

LAT_KEYS = ["t0", "t_launch", "peak_flops", "bandwidth"]
KIND_OF = {"Conv2d": "conv", "BatchNorm2d": "bn", "ReLU": "relu", "MaxPool2d": "maxpool",
           "AdaptiveAvgPool2d": "gap", "Linear": "linear"}


# ---------------------------------------------------------------- data
def load(results):
    m = pd.read_csv(os.path.join(results, "measurements.csv"))
    m["is_validation"] = m["is_validation"].astype(str).str.lower() == "true"
    ok = m[m["status"] == "ok"].copy()
    for c in ["latency_s", "memory_bytes", "energy_j", "power_w"]:
        ok[c] = ok[c].astype(float)
    kpath = os.path.join(results, "kernels.csv")
    k = pd.read_csv(kpath) if os.path.exists(kpath) else None
    env = json.load(open(os.path.join(results, "env.json")))
    return m, ok, k, env


def kernel_counts(k):
    """Median number of kernels per op kind (over layers and configurations)."""
    if k is None or k.empty:
        return {}
    k = k[k["layer"].isin(KIND_OF)]
    per_layer = k.groupby(["S", "B", "layer_idx", "layer"]).size().reset_index(name="n")
    per_layer["kind"] = per_layer["layer"].map(KIND_OF)
    return {kind: float(g["n"].median()) for kind, g in per_layer.groupby("kind")}


# ---------------------------------------------------------------- fitting
def fit_latency(train, n_kernels):
    S, B, y = train["S"].values, train["B"].values, train["latency_s"].values

    def unpack(z):
        return {**dict(zip(LAT_KEYS, np.exp(z))), "n_kernels": n_kernels}

    def resid(z):  # relative error in log space: small and large configs weigh the same
        return np.log(eq.latency(S, B, unpack(z))) - np.log(y)

    z0 = np.log([eq.T4_THETA[k] for k in LAT_KEYS])
    res = least_squares(resid, z0, method="trf", loss="soft_l1", f_scale=0.1)
    return unpack(res.x)


def fit_energy(train, theta_lat):
    """E = p_static * t + e_flop * F + e_byte * Bytes, linear in the parameters.
    Non-negative least squares on relative error."""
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


def errors(ok, pred):
    out = {}
    for split, mask in [("train", ~ok["is_validation"]), ("validation", ok["is_validation"])]:
        for c in ["latency_s", "memory_bytes", "energy_j"]:
            rel = (pred.loc[mask, c] - ok.loc[mask, c]) / ok.loc[mask, c]
            out[f"{c}_{split}"] = {"MAPE_%": 100 * rel.abs().mean(),
                                   "max_abs_%": 100 * rel.abs().max(),
                                   "median_%": 100 * rel.median()}
    return out


# ---------------------------------------------------------------- figures
def _save(fig, figdir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, name), dpi=130)
    plt.close(fig)


def plot_vs_batch(ok, theta, figdir, col, fn, ylabel, name, scale=1.0):
    Ss = sorted(ok["S"].unique())
    cmap = plt.get_cmap("viridis", len(Ss))
    bb = np.geomspace(1, 256, 200)
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, S in enumerate(Ss):
        d = ok[ok["S"] == S]
        ax.plot(bb, fn(S, bb) * scale, color=cmap(i), lw=1.2, label=f"S={S}")
        for val, mk in [(False, "o"), (True, "x")]:
            dd = d[d["is_validation"] == val]
            ax.scatter(dd["B"], dd[col] * scale, color=cmap(i), marker=mk, s=22)
    ax.set(xscale="log", yscale="log", xlabel="batch size B", ylabel=ylabel,
           title=f"{ylabel}: measured (o fit, x validation) vs predicted (lines)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, which="both", alpha=0.3)
    _save(fig, figdir, name)


def plot_vs_size(ok, theta, figdir, col, fn, ylabel, name, scale=1.0):
    Bs = sorted(ok["B"].unique())
    cmap = plt.get_cmap("plasma", len(Bs))
    ss = np.linspace(32, 512, 200)
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, B in enumerate(Bs):
        d = ok[ok["B"] == B]
        ax.plot(ss, fn(ss, B) * scale, color=cmap(i), lw=1.2, label=f"B={B}")
        for val, mk in [(False, "o"), (True, "x")]:
            dd = d[d["is_validation"] == val]
            ax.scatter(dd["S"], dd[col] * scale, color=cmap(i), marker=mk, s=22)
    ax.set(xscale="log", yscale="log", xlabel="image size S, px", ylabel=ylabel,
           title=f"{ylabel} vs image size (o fit, x validation)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, which="both", alpha=0.3)
    _save(fig, figdir, name)


def plot_parity(ok, pred, figdir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (c, unit, sc) in zip(axes, [("latency_s", "ms", 1e3), ("memory_bytes", "MiB", 2**-20),
                                        ("energy_j", "mJ", 1e3)]):
        for val, mk, lab in [(False, "o", "fit"), (True, "x", "validation")]:
            m = ok["is_validation"] == val
            ax.scatter(ok.loc[m, c] * sc, pred.loc[m, c] * sc, marker=mk, s=18, label=lab)
        lo, hi = (ok[c] * sc).min() / 1.5, (ok[c] * sc).max() * 1.5
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set(xscale="log", yscale="log", xlabel=f"measured, {unit}",
               ylabel=f"predicted, {unit}", title=c)
        ax.legend()
        ax.grid(True, which="both", alpha=0.3)
    _save(fig, figdir, "parity.png")


def plot_surface(ok, theta, figdir):
    ss, bb = np.meshgrid(np.linspace(32, 512, 40), np.geomspace(1, 256, 40))
    zz = np.log10(eq.latency(ss, bb, theta["latency"]) * 1e3)
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(ss, np.log2(bb), zz, cmap="viridis", alpha=0.6)
    ax.scatter(ok["S"], np.log2(ok["B"]), np.log10(ok["latency_s"] * 1e3),
               c=np.where(ok["is_validation"], "red", "black"), s=12)
    ax.set(xlabel="S, px", ylabel="log2 B", zlabel="log10 latency, ms",
           title="Latency surface (predicted) and measurements (black fit, red validation)")
    _save(fig, figdir, "latency_surface.png")


def plot_error_map(ok, pred, figdir):
    rel = 100 * (pred["latency_s"] - ok["latency_s"]) / ok["latency_s"]
    t = pd.DataFrame({"S": ok["S"], "B": ok["B"], "e": rel}).pivot(index="S", columns="B", values="e")
    fig, ax = plt.subplots(figsize=(10, 6))
    lim = np.nanmax(np.abs(t.values))
    im = ax.imshow(t.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto", origin="lower")
    ax.set_xticks(range(len(t.columns)), t.columns)
    ax.set_yticks(range(len(t.index)), t.index)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            if np.isfinite(t.values[i, j]):
                ax.text(j, i, f"{t.values[i, j]:.0f}", ha="center", va="center", fontsize=7)
    ax.set(xlabel="batch size B", ylabel="image size S, px",
           title="Latency error, % ((predicted - measured) / measured)")
    fig.colorbar(im, ax=ax, label="%")
    _save(fig, figdir, "latency_error_map.png")


def plot_regimes(ok, theta, figdir):
    ss, bb = np.meshgrid(np.linspace(32, 512, 120), np.geomspace(1, 256, 120))
    r = eq.regime(ss, bb, theta["latency"])
    rgb = np.stack([r["compute"], r["memory"], r["launch"]], axis=-1)  # R G B
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(rgb, origin="lower", aspect="auto", extent=[32, 512, 0, 8])
    ax.scatter(ok["S"], np.log2(ok["B"]), c="white", edgecolors="k", s=15)
    ax.set(xlabel="image size S, px", ylabel="log2 B",
           title="Predicted time share: red=compute, green=memory, blue=launch")
    _save(fig, figdir, "regime_map.png")


def plot_roofline(ok, theta, figdir):
    lt = theta["latency"]
    S, B = ok["S"].values, ok["B"].values
    F, Q = eq.flops(S, B), eq.bytes_moved(S, B)
    ai, perf = F / Q, F / ok["latency_s"].values
    x = np.geomspace(ai.min() / 2, ai.max() * 2, 100)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(x, np.minimum(lt["peak_flops"], lt["bandwidth"] * x) / 1e12, "k-",
            label=f"fitted roof: P={lt['peak_flops'] / 1e12:.2f} TFLOP/s, "
                  f"BW={lt['bandwidth'] / 1e9:.0f} GB/s")
    sc = ax.scatter(ai, perf / 1e12, c=np.log2(B), cmap="viridis", s=20)
    fig.colorbar(sc, ax=ax, label="log2 B")
    ax.set(xscale="log", yscale="log", xlabel="arithmetic intensity, FLOP/byte",
           ylabel="achieved, TFLOP/s", title="Roofline: whole network, one point per (S, B)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    _save(fig, figdir, "roofline.png")


def plot_oom(m, env, figdir):
    Ss, Bs = sorted(m["S"].unique()), sorted(m["B"].unique())
    ss, bb = np.meshgrid(Ss, Bs, indexing="ij")
    pred = eq.memory(ss, bb) / 2**30
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(pred, origin="lower", aspect="auto", cmap="magma")
    fig.colorbar(im, ax=ax, label="predicted peak memory, GiB")
    oom = set(zip(m.loc[m["status"] == "OOM", "S"], m.loc[m["status"] == "OOM", "B"]))
    limit = env["gpu_total_memory_bytes"] / 2**30
    for i, S in enumerate(Ss):
        for j, B in enumerate(Bs):
            mark = "OOM" if (S, B) in oom else ""
            mark += "*" if pred[i, j] > limit else ""
            if mark:
                ax.text(j, i, mark, ha="center", va="center", color="cyan", fontsize=7)
    ax.set_xticks(range(len(Bs)), Bs)
    ax.set_yticks(range(len(Ss)), Ss)
    ax.set(xlabel="batch size B", ylabel="image size S, px",
           title=f"Memory: OOM = measured, * = predicted > {limit:.1f} GiB")
    _save(fig, figdir, "memory_oom_map.png")


# ---------------------------------------------------------------- main
def main(results="results"):
    m, ok, k, env = load(results)
    figdir = os.path.join(results, "figures")
    os.makedirs(figdir, exist_ok=True)

    n_kernels = kernel_counts(k)
    train = ok[~ok["is_validation"]]
    theta_lat = fit_latency(train, n_kernels)
    theta = {"latency": theta_lat, "energy": fit_energy(train, theta_lat)}

    pred = predict(ok, theta)
    theta["metrics"] = errors(ok, pred)
    theta["n_train"], theta["n_validation"] = int(len(train)), int(ok["is_validation"].sum())
    theta["n_oom"] = int((m["status"] == "OOM").sum())
    json.dump(theta, open(os.path.join(results, "theta.json"), "w"), indent=2, default=float)

    lt, et = theta["latency"], theta["energy"]
    plot_vs_batch(ok, theta, figdir, "latency_s", lambda s, b: eq.latency(s, b, lt),
                  "latency, ms", "latency_vs_batch.png", 1e3)
    plot_vs_size(ok, theta, figdir, "latency_s", lambda s, b: eq.latency(s, b, lt),
                 "latency, ms", "latency_vs_size.png", 1e3)
    plot_vs_batch(ok, theta, figdir, "memory_bytes", eq.memory,
                  "peak memory, MiB", "memory_vs_batch.png", 2**-20)
    plot_vs_size(ok, theta, figdir, "memory_bytes", eq.memory,
                 "peak memory, MiB", "memory_vs_size.png", 2**-20)
    plot_vs_batch(ok, theta, figdir, "energy_j", lambda s, b: eq.energy(s, b, et),
                  "energy, mJ", "energy_vs_batch.png", 1e3)
    plot_vs_size(ok, theta, figdir, "energy_j", lambda s, b: eq.energy(s, b, et),
                 "energy, mJ", "energy_vs_size.png", 1e3)
    plot_parity(ok, pred, figdir)
    plot_surface(ok, theta, figdir)
    plot_error_map(ok, pred, figdir)
    plot_regimes(ok, theta, figdir)
    plot_roofline(ok, theta, figdir)
    plot_oom(m, env, figdir)

    print(json.dumps({k: v for k, v in theta.items() if k != "energy"}, indent=2, default=float))
    print("energy:", {k: v for k, v in et.items() if k != "latency"})
    return theta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    main(p.parse_args().results)
