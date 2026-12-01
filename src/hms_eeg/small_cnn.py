"""Tien's randomly initialized four-channel spectrogram baseline."""
import torch
from torch import nn


class SmallCNN(nn.Module):
    """Three Conv/GroupNorm/ReLU/Pool blocks, global pooling, six logits.

    No resizing, pretrained weights, input normalization or softmax inside the model.
    The common Dataset supplies (B,4,100,300); the classifier returns (B,6).
    """

    def __init__(self):
        super().__init__()
        blocks = []
        channels = (4, 16, 32, 64)
        for cin, cout in zip(channels[:-1], channels[1:]):
            blocks.extend([
                nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(4, cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ])
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(64, 6)

    def forward(self, inputs):
        if inputs.ndim != 4 or inputs.shape[1] != 4:
            raise ValueError("SmallCNN expects (B,4,F,T) spectrogram inputs")
        return self.classifier(self.pool(self.features(inputs)).flatten(1))
