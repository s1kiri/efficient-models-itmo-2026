"""AnimeGANv2 generator compatible with bryandlee's PyTorch checkpoints."""

from torch import nn
from torch.nn import functional as F


def conv_norm(in_channels, out_channels, kernel=3, stride=1, pad=1, groups=1, bias=False):
    return nn.Sequential(
        nn.ReflectionPad2d(pad),
        nn.Conv2d(in_channels, out_channels, kernel, stride, groups=groups, bias=bias),
        nn.GroupNorm(1, out_channels),
        nn.LeakyReLU(0.2),
    )


class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        expanded = 2 * in_channels
        self.skip = in_channels == out_channels
        self.layers = nn.Sequential(
            conv_norm(in_channels, expanded, kernel=1, pad=0),
            conv_norm(expanded, expanded, groups=expanded, bias=True),
            nn.Conv2d(expanded, out_channels, 1, bias=False),
            nn.GroupNorm(1, out_channels),
        )

    def forward(self, image):
        result = self.layers(image)
        return image + result if self.skip else result


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.block_a = nn.Sequential(
            conv_norm(3, 32, kernel=7, pad=3),
            conv_norm(32, 64, stride=2, pad=(0, 1, 0, 1)),
            conv_norm(64, 64),
        )
        self.block_b = nn.Sequential(
            conv_norm(64, 128, stride=2, pad=(0, 1, 0, 1)),
            conv_norm(128, 128),
        )
        self.block_c = nn.Sequential(
            conv_norm(128, 128),
            InvertedResidual(128, 256),
            InvertedResidual(256, 256),
            InvertedResidual(256, 256),
            InvertedResidual(256, 256),
            conv_norm(256, 128),
        )
        self.block_d = nn.Sequential(conv_norm(128, 128), conv_norm(128, 128))
        self.block_e = nn.Sequential(
            conv_norm(128, 64),
            conv_norm(64, 64),
            conv_norm(64, 32, kernel=7, pad=3),
        )
        self.out_layer = nn.Sequential(nn.Conv2d(32, 3, 1, bias=False), nn.Tanh())

    def forward(self, image):
        half = self.block_a(image)
        features = self.block_c(self.block_b(half))
        features = F.interpolate(features, size=half.shape[-2:], mode="bilinear", align_corners=True)
        features = self.block_d(features)
        features = F.interpolate(features, size=image.shape[-2:], mode="bilinear", align_corners=True)
        return self.out_layer(self.block_e(features))
