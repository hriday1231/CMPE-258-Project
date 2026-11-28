"""Depth-wise and TIES merge baselines for E2, each following the Method interface in merge.py."""
import torch

from .components import layer_index
from .merge import GRID, Method

# TIES keeps this share of the largest-magnitude entries of each task vector tensor.
TIES_DENSITY = (0.1, 0.2, 0.3, 0.5, 0.8)
NUM_LAYERS = 36


class Lines(Method):
    name, k = "depth_lines", 2

    def merge_tensor(self, name, base, deltas, scalars):
        layer = layer_index(name)
        alpha, beta = scalars
        coeff = alpha + (beta - alpha) * (layer / (NUM_LAYERS - 1))
        return base + coeff * sum(deltas)


class DepthBlocks(Method):
    name, k = "depth_blocks", 3

    def merge_tensor(self, name, base, deltas, scalars):
        block = layer_index(name) // (NUM_LAYERS // 3)
        return base + scalars[block] * sum(deltas)


class Ties(Method):
    name, k = "ties", 2

    def values(self):
        return [TIES_DENSITY, GRID]

    def merge_tensor(self, name, base, deltas, scalars):
        density, scale = scalars
        trimmed = []
        for delta in deltas:
            n = delta.numel()
            k_keep = max(1, int(round(density * n)))
            if k_keep >= n:
                trimmed.append(delta)
            else:
                abs_d = delta.abs()
                thresh = abs_d.reshape(-1).kthvalue(n - k_keep + 1).values
                trimmed.append(torch.where(abs_d >= thresh, delta, torch.zeros_like(delta)))
        stacked = torch.stack(trimmed, dim=0)
        elected = torch.sign(stacked.sum(dim=0))
        agree = (stacked * elected.unsqueeze(0)) > 0
        count = agree.sum(dim=0).clamp(min=1)
        merged = (stacked * agree.to(stacked.dtype)).sum(dim=0) / count
        return base + scale * merged
