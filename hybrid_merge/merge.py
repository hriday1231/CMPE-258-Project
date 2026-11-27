"""Merge methods, each of which turns k tuned numbers into merged weights for the 36 decoder layers."""
import itertools

import torch

from .components import component

# Every coefficient is searched over these five values, so two methods with the same k get the same search.
GRID = (0.25, 0.5, 0.75, 1.0, 1.25)


class Method:
    """A merge method with k free scalars, tuned on the validation split.

    values() gives the values tried for each scalar, and every combination is evaluated, so a method with k scalars
    is tried at 5^k settings. merge_tensor(name, base, deltas, scalars) returns the merged float32 weight of one
    decoder-layer tensor. base is the base model's weight, and deltas holds that tensor's task vector (fine-tuned
    minus base weight) from each expert, all float32 on the GPU. Names look like
    "model.layers.12.mamba.in_proj.weight", and components.layer_index() and components.component() read them.
    """

    name = ""
    k = 0

    def values(self):
        return [GRID] * self.k

    def settings(self):
        return list(itertools.product(*self.values()))

    def merge_tensor(self, name, base, deltas, scalars):
        raise NotImplementedError


class Global(Method):
    name, k = "global", 1

    def merge_tensor(self, name, base, deltas, scalars):
        return base + scalars[0] * sum(deltas)


class Component(Method):
    # With k = 2, attention gets one coefficient and the rest of the layer another. With k = 3, the SSM and the
    # MLP are also split, and the norms (0.02 percent of the weights) go with the MLP.
    GROUPS = {2: {"attention": 0, "ssm": 1, "mlp": 1, "norm": 1},
              3: {"attention": 0, "ssm": 1, "mlp": 2, "norm": 2}}

    def __init__(self, k):
        self.k, self.name, self.group = k, f"component{k}", self.GROUPS[k]

    def merge_tensor(self, name, base, deltas, scalars):
        return base + scalars[self.group[component(name)]] * sum(deltas)


@torch.no_grad()
def apply(params, base, vectors, method, scalars):
    for name, param in params.items():
        param.copy_(method.merge_tensor(name, base[name], [v[name].float() for v in vectors], scalars))


def methods():
    from .baselines import DepthBlocks, Lines, Ties
    return {m.name: m for m in (Global(), Component(2), Component(3), Lines(), DepthBlocks(), Ties())}
