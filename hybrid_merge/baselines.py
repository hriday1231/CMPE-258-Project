"""Depth-wise and TIES merge baselines for E2, each following the Method interface in merge.py."""
from .merge import GRID, Method

# TIES keeps this share of the largest-magnitude entries of each task vector tensor.
TIES_DENSITY = (0.1, 0.2, 0.3, 0.5, 0.8)


class Lines(Method):
    name, k = "depth_lines", 2

    def merge_tensor(self, name, base, deltas, scalars):
        raise NotImplementedError("E2")


class DepthBlocks(Method):
    name, k = "depth_blocks", 3

    def merge_tensor(self, name, base, deltas, scalars):
        raise NotImplementedError("E2")


class Ties(Method):
    name, k = "ties", 2

    def values(self):
        return [TIES_DENSITY, GRID]

    def merge_tensor(self, name, base, deltas, scalars):
        raise NotImplementedError("E2")
