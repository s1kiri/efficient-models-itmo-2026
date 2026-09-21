# HW1 — Analytical performance model of a small CNN

## Environment
- GPU: TODO
- Driver / CUDA: TODO
- PyTorch: TODO

## How to reproduce
End to end on Colab (T4): open [hw1_colab.ipynb](hw1_colab.ipynb) → Runtime → Run all.

Locally with an NVIDIA GPU:
```bash
pip install -r requirements.txt
python measure.py      # -> results/measurements.csv, results/kernels.csv
python calibrate.py    # -> results/theta.json, results/figures/*.png
```

## Results summary
TODO

## Discussion
TODO: launch-bound -> memory-bound -> compute-bound
