"""Sorts the weights of Falcon-H1's decoder layers into attention, SSM (Mamba-2), MLP and norm."""
import re

COMPONENTS = ("attention", "ssm", "mlp", "norm")
# Each Falcon-H1 decoder layer holds an attention block and a Mamba-2 block side by side, under self_attn
# and mamba, so the submodule name decides the component exactly.
_SUBMODULES = {"self_attn": "attention", "mamba": "ssm", "feed_forward": "mlp",
               "input_layernorm": "norm", "pre_ff_layernorm": "norm"}
_LAYER = re.compile(r"^model\.layers\.(\d+)\.(\w+)\.")


def layer_index(name):
    m = _LAYER.match(name)
    return int(m.group(1)) if m else None


def component(name):
    m = _LAYER.match(name)
    if m is None:
        return None
    if m.group(2) not in _SUBMODULES:
        raise ValueError(f"unknown submodule in {name}")
    return _SUBMODULES[m.group(2)]


def sizes(shapes):
    out = dict.fromkeys(COMPONENTS, 0)
    for name, shape in shapes.items():
        n = 1
        for d in shape:
            n *= d
        out[component(name)] += n
    return out
