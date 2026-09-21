# Calibration summary

GPU: Tesla T4, 14.6 GiB, power limit 70 W, idle 30 W; torch 2.11.0+cu128, CUDA 12.8, cuDNN 91900.

## Fitted parameters

| parameter | value | meaning |
|---|---|---|
| peak_flops | 4.64 TFLOP/s | convolution throughput (57% of 8.1 datasheet) |
| bandwidth | 230 GB/s | BN/ReLU/pool DRAM throughput (72% of 320 datasheet) |
| fft_flops | 0.55 TFLOP/s | useful throughput of conv1 when cuDNN uses FFT |
| fft_min_batch | 128 | batch from which cuDNN picks FFT for conv1 |
| t0 | 323 µs | fixed cost per forward pass |
| t_launch | 28.4 µs | minimum time of one op (CPU dispatch + launch) |
| p_static | 46.6 W | power while the forward pass runs |
| e_flop | 8.03 pJ/FLOP | dynamic energy per FLOP |
| e_byte | 0.00 pJ/byte | dynamic energy per DRAM byte |

## Prediction error

| quantity   | split      |   n |   MAPE_% |   median_% |   worst_% |
|:-----------|:-----------|----:|---------:|-----------:|----------:|
| Latency    | fit        |  63 |     10.2 |       -2.2 |      40.4 |
| Latency    | validation |  69 |      9.2 |       -5.9 |     -37.3 |
| Memory     | fit        |  63 |     14.7 |      -14.8 |     -67.5 |
| Memory     | validation |  69 |     12.9 |      -11.8 |     -66.2 |
| Energy     | fit        |  63 |     11.4 |       -2.1 |      58.4 |
| Energy     | validation |  69 |      7.3 |       -4.3 |     -44.8 |

## Memory and OOM

* measured OOM configurations: 0
* largest predicted peak on the grid: 4.76 GiB (measured 5.75 GiB) of 14.6 GiB
* predicted largest batch that fits at S=512: B = 784

## cuDNN switches conv1 to FFT

FFT used for conv1 at 33 grid configurations, B ∈ [128, 209, 256].

(run probe_fft.py for the exact threshold and the autotuner comparison)

## Clocks and power

SM clock 585–1590 MHz, power 40–72 W.
