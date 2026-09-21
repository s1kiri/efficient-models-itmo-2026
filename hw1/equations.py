"""Analytical cost model of the HW1 CNN.

All public functions take numbers or NumPy arrays for `image_size` (S) and
`batch` (B) and broadcast, so a whole (S, B) surface is one call.

Conventions (FP32, eval(), torch.inference_mode()):
  * FLOPs: 1 multiply-accumulate = 2 FLOPs.
      conv          2 * Cin * k^2 * Cout * Ho * Wo * B
      BatchNorm     2 per element  (y = x * scale + shift, stats folded)
      ReLU          1 per element  (one comparison)
      MaxPool k x k k^2 - 1 per output element (comparisons)
      GlobalAvgPool 1 per input element
      Linear        2 * in * out + out (bias) per sample
  * Bytes moved: every kernel reads its input and weights once and writes its
    output once (ideal caching). In-place ReLU reads and writes one tensor.
  * Memory: torch.cuda.max_memory_allocated() during one forward pass. Counted:
    weights + BN buffers, the input tensor (held by the caller), and at every
    op its input + output (+ temporaries such as MaxPool indices). Sequential
    frees the previous activation as soon as the next op returns. Every
    allocation is rounded up to 512 bytes like the PyTorch caching allocator.
  * Latency: every op is limited by the slowest of three ceilings
    (roofline + launch overhead):
      t_op = max(n_kernels * t_launch, FLOPs / P, Bytes / BW)
      Latency = t0 + sum over ops of t_op
    theta = {t0, t_launch, peak_flops (P), bandwidth (BW)}, fitted on the GPU;
    theta may also carry n_kernels per op kind, counted by the profiler.
  * Energy: static power while the pass runs + dynamic cost of work:
      Energy = p_static * Latency + e_flop * FLOPs + e_byte * Bytes
    theta_energy = {p_static, e_flop, e_byte, latency: theta}.
"""
import numpy as np

# ---------------------------------------------------------------- architecture
# (Cin, Cout, kernel, stride); MaxPool 3x3 s2 p1 follows the first conv.
CONV_SPECS = [
    (3, 32, 7, 2),
    (32, 64, 5, 1),
    (64, 128, 3, 2),
    (128, 256, 1, 1),
    (256, 256, 3, 2),
    (256, 512, 1, 1),
]
POOL_AFTER = {0}
POOL_K, POOL_S = 3, 2
HEAD_SPECS = [(512, 256), (256, 100)]  # Linear layers, ReLU between them
USE_BN = True  # the task text mentions BatchNorm, the layer table does not

DTYPE_BYTES = 4
INDEX_BYTES = 8
ALLOC_ROUND = 512
# On CUDA, torch.max_pool2d goes through max_pool2d_with_indices and throws the
# int64 indices away, so they exist during the op. Verify on the GPU.
MAXPOOL_INDICES = True

# Kernel launches per op. Refine from results/kernels.csv.
N_KERNELS = {"conv": 1, "bn": 1, "relu": 1, "maxpool": 1, "gap": 1, "linear": 1}

T4_THETA = {  # datasheet-level starting point for the fit
    "t0": 20e-6,
    "t_launch": 10e-6,
    "peak_flops": 8.1e12,
    "bandwidth": 320e9,
}


def _round_alloc(nbytes):
    return np.ceil(np.asarray(nbytes, dtype=float) / ALLOC_ROUND) * ALLOC_ROUND


def layers(image_size, batch, use_bn=USE_BN, n_kernels=None):
    """Per-op table. Each op is a dict with array-valued fields:
    flops, in_el, out_el, param_el, bytes, tmp_bytes, inplace, n_kernels."""
    n_kernels = {**N_KERNELS, **(n_kernels or {})}
    S = np.asarray(image_size, dtype=float)
    B = np.asarray(batch, dtype=float)
    ops = []

    def add(name, kind, flops, in_el, out_el, param_el=0, tmp_bytes=0, inplace=False):
        if inplace:
            moved = 2 * in_el * DTYPE_BYTES
        else:
            moved = (in_el + out_el + param_el) * DTYPE_BYTES + tmp_bytes
        ops.append(dict(name=name, kind=kind, flops=flops, in_el=in_el,
                        out_el=out_el, param_el=param_el, bytes=moved,
                        tmp_bytes=tmp_bytes, inplace=inplace,
                        n_kernels=n_kernels[kind]))

    h = S
    for i, (cin, cout, k, s) in enumerate(CONV_SPECS):
        ho = h / s
        n_in = B * cin * h * h
        n_out = B * cout * ho * ho
        add(f"conv{i + 1}", "conv", 2 * cin * k * k * n_out, n_in, n_out,
            param_el=cin * cout * k * k)
        if use_bn:
            add(f"bn{i + 1}", "bn", 2 * n_out, n_out, n_out, param_el=4 * cout)
        add(f"relu{i + 1}", "relu", n_out, n_out, n_out, inplace=True)
        h = ho
        if i in POOL_AFTER:
            ho = h / POOL_S
            n_in, n_pool = n_out, B * cout * ho * ho
            tmp = _round_alloc(n_pool * INDEX_BYTES) if MAXPOOL_INDICES else 0
            add(f"maxpool{i + 1}", "maxpool", (POOL_K ** 2 - 1) * n_pool,
                n_in, n_pool, tmp_bytes=tmp)
            h = ho

    c = CONV_SPECS[-1][1]
    add("gap", "gap", B * c * h * h, B * c * h * h, B * c)
    for j, (fin, fout) in enumerate(HEAD_SPECS):
        add(f"fc{j + 1}", "linear", B * (2 * fin * fout + fout), B * fin, B * fout,
            param_el=fin * fout + fout)
        if j < len(HEAD_SPECS) - 1:
            add(f"relu_fc{j + 1}", "relu", B * fout, B * fout, B * fout, inplace=True)
    return ops


def param_bytes(use_bn=USE_BN):
    """Weights and buffers as the allocator sees them (one block per tensor)."""
    total = 0.0
    for cin, cout, k, _ in CONV_SPECS:
        total += _round_alloc(cin * cout * k * k * DTYPE_BYTES)
        if use_bn:  # weight, bias, running_mean, running_var, num_batches_tracked
            total += 4 * _round_alloc(cout * DTYPE_BYTES) + _round_alloc(INDEX_BYTES)
    for fin, fout in HEAD_SPECS:
        total += _round_alloc(fin * fout * DTYPE_BYTES) + _round_alloc(fout * DTYPE_BYTES)
    return float(total)


# ---------------------------------------------------------------- public API
def flops(image_size, batch, use_bn=USE_BN):
    """FLOPs of one forward pass."""
    return sum(op["flops"] for op in layers(image_size, batch, use_bn))


def bytes_moved(image_size, batch, use_bn=USE_BN):
    """DRAM traffic of one forward pass, bytes."""
    return sum(op["bytes"] for op in layers(image_size, batch, use_bn))


def memory(image_size, batch, use_bn=USE_BN, workspace=0.0):
    """Peak torch.cuda.max_memory_allocated() of one forward pass, bytes.

    `workspace` is an optional constant for cuDNN/cuBLAS workspaces, which the
    architecture alone does not determine."""
    S = np.asarray(image_size, dtype=float)
    B = np.asarray(batch, dtype=float)
    persistent = param_bytes(use_bn) + _round_alloc(B * 3 * S * S * DTYPE_BYTES)
    cur = 0.0  # live activation that is not the caller-held input
    peak = persistent + 0 * S * B
    for op in layers(S, B, use_bn):
        if op["inplace"]:
            live = persistent + cur
        else:
            out = _round_alloc(op["out_el"] * DTYPE_BYTES)
            live = persistent + cur + out + op["tmp_bytes"]
            cur = out
        peak = np.maximum(peak, live)
    return peak + workspace


def latency(image_size, batch, theta=T4_THETA, use_bn=USE_BN):
    """Time of one forward pass, seconds."""
    t = theta["t0"]
    for op in layers(image_size, batch, use_bn, theta.get("n_kernels")):
        t = t + np.maximum.reduce([
            op["n_kernels"] * theta["t_launch"] + 0 * op["flops"],
            op["flops"] / theta["peak_flops"],
            op["bytes"] / theta["bandwidth"],
        ])
    return t


def regime(image_size, batch, theta=T4_THETA, use_bn=USE_BN):
    """Share of predicted time spent launch-, memory- and compute-bound."""
    parts = {"launch": 0.0, "memory": 0.0, "compute": 0.0}
    for op in layers(image_size, batch, use_bn, theta.get("n_kernels")):
        cand = np.stack(np.broadcast_arrays(
            op["n_kernels"] * theta["t_launch"] + 0 * op["flops"],
            op["bytes"] / theta["bandwidth"],
            op["flops"] / theta["peak_flops"],
        ))
        winner = cand.argmax(axis=0)
        for idx, key in enumerate(parts):
            parts[key] = parts[key] + np.where(winner == idx, cand.max(axis=0), 0.0)
    total = sum(parts.values())
    return {k: v / total for k, v in parts.items()}


def energy(image_size, batch, theta_energy, use_bn=USE_BN):
    """Energy of one forward pass on the whole GPU, joules."""
    t = latency(image_size, batch, theta_energy["latency"], use_bn)
    return (theta_energy["p_static"] * t
            + theta_energy["e_flop"] * flops(image_size, batch, use_bn)
            + theta_energy["e_byte"] * bytes_moved(image_size, batch, use_bn))
