"""U-Net: a segmentation network with skip connections (Ronneberger et al., 2015)."""

import torch
import torch.nn as nn


def two_convolutions(inputs, outputs):
    """Two 3 x 3 convolutions, each with batch normalization and ReLU."""
    layers = []
    for channels in (inputs, outputs):
        layers += [
            nn.Conv2d(channels, outputs, 3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(inplace=True),
        ]
    return nn.Sequential(*layers)


class UNet(nn.Module):
    """Input: batch x 3 x H x W, with H and W divisible by 16. Output: one value per pixel."""

    def __init__(self, inputs=3, outputs=1, widths=(64, 128, 256, 512, 1024)):
        super().__init__()
        pairs = list(zip(widths[:-1], widths[1:]))
        self.first = two_convolutions(inputs, widths[0])
        self.encoder = nn.ModuleList(two_convolutions(a, b) for a, b in pairs)
        self.shrink = nn.MaxPool2d(2)
        self.enlarge = nn.ModuleList(nn.ConvTranspose2d(b, a, 2, stride=2) for a, b in pairs[::-1])
        self.decoder = nn.ModuleList(two_convolutions(b, a) for a, b in pairs[::-1])
        self.last = nn.Conv2d(widths[0], outputs, 1)

    def forward(self, x):
        x = self.first(x)
        skipped = []
        for block in self.encoder:
            skipped.append(x)
            x = block(self.shrink(x))
        for enlarge, block in zip(self.enlarge, self.decoder):
            # Join the enlarged features with those of the same size from the encoder
            x = block(torch.cat([skipped.pop(), enlarge(x)], dim=1))
        return self.last(x)
