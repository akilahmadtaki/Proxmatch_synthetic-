"""Wide ResNet (Zagoruyko & Komodakis, 2016).

Used as both teacher (widen_factor=10) and student (widen_factor=2) backbone
to avoid implementation-confound between the two.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, in_planes: int, out_planes: int, stride: int, dropout: float = 0.0):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_planes)
        self.conv2 = nn.Conv2d(out_planes, out_planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.equal_in_out = (in_planes == out_planes and stride == 1)
        self.shortcut = (None if self.equal_in_out else
                         nn.Conv2d(in_planes, out_planes, kernel_size=1,
                                   stride=stride, padding=0, bias=False))

    def forward(self, x):
        if not self.equal_in_out:
            x = F.relu(self.bn1(x), inplace=True)
            out = self.conv1(x)
        else:
            out = F.relu(self.bn1(x), inplace=True)
            out = self.conv1(out)
        out = F.relu(self.bn2(out), inplace=True)
        out = self.dropout(out)
        out = self.conv2(out)
        return out + (x if self.equal_in_out else self.shortcut(x))


class WideResNet(nn.Module):
    def __init__(self, depth: int = 28, widen_factor: int = 10,
                 num_classes: int = 100, dropout: float = 0.0):
        super().__init__()
        assert (depth - 4) % 6 == 0, "depth must satisfy (depth - 4) % 6 == 0"
        n = (depth - 4) // 6
        channels = [16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor]

        self.conv1 = nn.Conv2d(3, channels[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.block1 = self._make_layer(n, channels[0], channels[1], 1, dropout)
        self.block2 = self._make_layer(n, channels[1], channels[2], 2, dropout)
        self.block3 = self._make_layer(n, channels[2], channels[3], 2, dropout)
        self.bn = nn.BatchNorm2d(channels[3])
        self.fc = nn.Linear(channels[3], num_classes)
        self.feature_dim = channels[3]

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, n_blocks, in_planes, out_planes, stride, dropout):
        layers = []
        for i in range(n_blocks):
            layers.append(BasicBlock(
                in_planes=in_planes if i == 0 else out_planes,
                out_planes=out_planes,
                stride=stride if i == 0 else 1,
                dropout=dropout,
            ))
        return nn.Sequential(*layers)

    def forward(self, x, return_features: bool = False):
        out = self.conv1(x)
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = F.relu(self.bn(out), inplace=True)
        feat = F.adaptive_avg_pool2d(out, 1).flatten(1)
        logits = self.fc(feat)
        if return_features:
            return logits, feat
        return logits
