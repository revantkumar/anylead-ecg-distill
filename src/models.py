"""resnet1d_wang ported to plain PyTorch (plan: Models and training settings).

Ported from the PTB-XL benchmark's code/models/resnet1d.py and basic_conv1d.py (Copyright (C) 2020
Patrick Wagner; GPL-3.0, so this repo is GPL-3.0 too; see LICENSE), with the settings its
fastai_model.py uses: kernel_size=5 (each block uses 5 then 3), ps_head=0.5, one 128-unit hidden layer.
Modified in 2026: rewritten in plain PyTorch without fastai, with the same layers, head and
initialization.

Check the shapes on a fake batch:
    python src/models.py
"""
import torch
import torch.nn as nn


class BasicBlock1d(nn.Module):
    """Two convolutions (kernels 5 and 3), batch norm after each, plus a shortcut."""

    def __init__(self, inplanes, planes, stride=1, kernel_size=(5, 3)):
        super().__init__()
        k1, k2 = kernel_size
        self.conv1 = nn.Conv1d(inplanes, planes, k1, stride=stride, padding=(k1 - 1) // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        self.conv2 = nn.Conv1d(planes, planes, k2, padding=(k2 - 1) // 2, bias=False)
        self.bn2 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU(inplace=True)
        # Blocks 2 and 3 halve the time axis; their shortcut is a 1x1 conv with stride 2 plus batch norm.
        self.downsample = None
        if stride != 1 or inplanes != planes:
            self.downsample = nn.Sequential(nn.Conv1d(inplanes, planes, 1, stride=stride, bias=False),
                                            nn.BatchNorm1d(planes))

    def forward(self, x):
        shortcut = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + shortcut)


class AdaptiveConcatPool1d(nn.Module):
    """Max and average pooling over time, concatenated (the benchmark's order: max, then average)."""

    def forward(self, x):
        return torch.cat([torch.amax(x, dim=-1, keepdim=True), x.mean(dim=-1, keepdim=True)], dim=1)


class ResNet1dWang(nn.Sequential):
    def __init__(self, input_channels=12, num_classes=5, planes=128):
        super().__init__(
            # stem: kernel 7, 128 filters, stride 1, no pooling
            nn.Conv1d(input_channels, planes, 7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(planes), nn.ReLU(inplace=True),
            # three residual blocks; the second and third use stride 2
            BasicBlock1d(planes, planes, stride=1), BasicBlock1d(planes, planes, stride=2),
            BasicBlock1d(planes, planes, stride=2),
            # head: concat pooling, BN, dropout 0.25, 128 units + ReLU, BN, dropout 0.5, 5 outputs
            AdaptiveConcatPool1d(), nn.Flatten(),
            nn.BatchNorm1d(2 * planes), nn.Dropout(0.25), nn.Linear(2 * planes, 128), nn.ReLU(inplace=True),
            nn.BatchNorm1d(128), nn.Dropout(0.5), nn.Linear(128, num_classes),
        )


def weight_init(m):
    """The benchmark's init: kaiming-normal weights and zero biases for Conv1d and Linear."""
    if isinstance(m, (nn.Conv1d, nn.Linear)):
        nn.init.kaiming_normal_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    if isinstance(m, nn.BatchNorm1d):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


def resnet1d_wang(input_channels):
    """12 input channels for the teacher (and E6), 24 (12 signals + 12 mask) for every student."""
    model = ResNet1dWang(input_channels=input_channels)
    model.apply(weight_init)
    return model


if __name__ == "__main__":
    expected = {12: 473_349, 24: 484_101}   # the benchmark model's count, and ours with 12 mask channels added
    for channels in (12, 24):
        model = resnet1d_wang(channels).eval()
        out = model(torch.randn(4, channels, 1000))
        n = sum(p.numel() for p in model.parameters())
        ok = tuple(out.shape) == (4, 5) and n == expected[channels]
        print(f"{'OK      ' if ok else 'MISMATCH'} {channels} channels: output {tuple(out.shape)}, "
              f"{n:,} parameters (expected: {expected[channels]:,})")
