import torch
import torch.nn as nn


class PointwiseMLP(nn.Sequential):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Treat point-neighbor pairs as samples so BatchNorm1d and SyncBatchNorm
        # both see channels on dimension 1 without changing the module keys.
        return super().forward(x.flatten(0, 1)).unflatten(0, x.shape[:2])
