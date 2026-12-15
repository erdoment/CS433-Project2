import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from utils import MSE
import logging

logger: logging.Logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG)

# The freqency net was made to have a finer granularity on the frequency spectrum
class FreqNet(nn.Module):
    def __init__(self, n_frames=25, n_out=25, ch=96, p=0.2, n_bins=161):
        super().__init__()
        self.register_buffer("coord", torch.linspace(-1, 1, n_bins).view(1, 1, -1)) # This normalizes the shape of the batch by telling us how far along the frequency axis we are, set as an attribute so that backprop doesn't touch it
        def blk(i, o, d=1):
            return [nn.Conv1d(i, o, 5, padding=2*d, dilation=d),
                    nn.BatchNorm1d(o), nn.GELU()]
        self.conv = nn.Sequential(
            *blk(n_frames + 1, ch), *blk(ch, ch, 2), *blk(ch, ch, 4),
            nn.MaxPool1d(2),                       # 161 -> 80 bins (~100 Hz each)
            *blk(ch, ch),
        )
        with torch.no_grad():
            n = self.conv(torch.zeros(2, n_frames + 1, n_bins)).numel() // 2
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(p), nn.Linear(n, 256),
                                  nn.GELU(), nn.Dropout(p), nn.Linear(256, n_out))

    def forward(self, x):                   # (B, 1, 161, 25)
        x = x.squeeze(1).transpose(1, 2)           # (B, 25, 161)
        x = torch.cat([x, self.coord.expand(x.size(0), -1, -1)], dim=1)
        return self.head(self.conv(x))
