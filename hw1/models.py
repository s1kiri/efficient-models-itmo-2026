"""HW1 network: sequential CNN, input 3 x S x S, 100 classes.

The layer list is shared with equations.py so the model and the cost model
cannot drift apart.
"""
import torch.nn as nn

from equations import CONV_SPECS, HEAD_SPECS, POOL_AFTER, POOL_K, POOL_S, USE_BN


def build_model(use_bn=USE_BN, num_classes=HEAD_SPECS[-1][1]):
    features = []
    for i, (cin, cout, k, s) in enumerate(CONV_SPECS):
        features.append(nn.Conv2d(cin, cout, k, stride=s, padding=k // 2, bias=False))
        if use_bn:
            features.append(nn.BatchNorm2d(cout))
        features.append(nn.ReLU(inplace=True))
        if i in POOL_AFTER:
            features.append(nn.MaxPool2d(POOL_K, stride=POOL_S, padding=POOL_K // 2))

    head = [nn.AdaptiveAvgPool2d(1), nn.Flatten()]
    for j, (fin, fout) in enumerate(HEAD_SPECS):
        if j == len(HEAD_SPECS) - 1:
            fout = num_classes
        head.append(nn.Linear(fin, fout))
        if j < len(HEAD_SPECS) - 1:
            head.append(nn.ReLU(inplace=True))

    return nn.Sequential(*features, *head)


if __name__ == "__main__":
    import torch

    model = build_model().eval()
    print(model)
    print("params:", sum(p.numel() for p in model.parameters()))
    with torch.inference_mode():
        print("out:", tuple(model(torch.randn(2, 3, 224, 224)).shape))
