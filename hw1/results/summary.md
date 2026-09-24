# Calibration summary

GPU: Tesla T4, 14.6 GiB, power limit 70 W, idle 30 W; torch 2.11.0+cu128, CUDA 12.8, cuDNN 91900.

## Fitted parameters

| parameter | value | meaning |
|---|---|---|
| peak_flops | 5.24 TFLOP/s | convolution throughput (65% of 8.1 datasheet) |
| bandwidth | 232 GB/s | BN/ReLU/pool DRAM throughput (72% of 320 datasheet) |
| fft_flops | 0.57 TFLOP/s | useful throughput of conv1 when cuDNN uses FFT |
| fft_min_batch | 69 | batch from which cuDNN picks FFT for conv1 |
| t0 | 569 µs | fixed cost per forward pass |
| t_launch | 17.5 µs | minimum time of one op (CPU dispatch + launch) |
| p_static | 45.8 W | power while the forward pass runs |
| e_flop | 8.90 pJ/FLOP | dynamic energy per FLOP |
| e_byte | 0.00 pJ/byte | dynamic energy per DRAM byte |

## Prediction error

| quantity   | split      |   n |   MAPE_% |   median_% |   worst_% |
|:-----------|:-----------|----:|---------:|-----------:|----------:|
| Latency    | fit        |  63 |     12   |       -5   |      44.5 |
| Latency    | validation |  69 |     12.7 |       -9   |     -37   |
| Memory     | fit        |  63 |     14.7 |      -14.8 |     -67.5 |
| Memory     | validation |  69 |     12.9 |      -11.8 |     -66.2 |
| Energy     | fit        |  63 |     12.4 |       -3.2 |      55.2 |
| Energy     | validation |  69 |      8.8 |       -5.7 |     -44.1 |

## Memory and OOM

* measured OOM configurations: 0
* largest predicted peak on the grid: 4.76 GiB (measured 5.75 GiB) of 14.6 GiB
* predicted largest batch that fits at S=512: B = 784

## cuDNN switches conv1 to FFT

FFT used for conv1 at 33 grid configurations, B ∈ [128, 209, 256].

* S=64: FFT from B = 69; conv1 per image 4.4 → 18.2 µs (×4.2)
* S=224: FFT from B = 69; conv1 per image 37.3 → 181.0 µs (×4.8)

| S | B | latency default, ms | conv1 algo | latency autotuner, ms | conv1 algo |
|---|---|---|---|---|---|
| 64 | 64 | 1.6 | GEMM | 1.5 | GEMM |
| 64 | 128 | 5.0 | FFT | 5.2 | FFT |
| 64 | 256 | 10.6 | FFT | 10.6 | FFT |
| 224 | 64 | 19.0 | GEMM | 19.3 | GEMM |
| 224 | 128 | 54.5 | FFT | 54.5 | FFT |
| 224 | 256 | 113.5 | FFT | 113.4 | FFT |
| 512 | 64 | 94.0 | GEMM | 94.4 | GEMM |
| 512 | 128 | 280.2 | FFT | 283.1 | FFT |
| 512 | 256 | 577.0 | FFT | 583.8 | FFT |

## Clocks and power

SM clock 585–1590 MHz, power 40–72 W.
