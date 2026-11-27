"""Loads Falcon-H1-0.5B-Base and moves task vectors in and out of its decoder layers."""
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import ssd
from .components import layer_index

MODEL = "tiiuae/Falcon-H1-0.5B-Base"
REVISION = "59fb76e8c5d3fc7441b062be638e1ba0afd5c687"


def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    # The tokenizer ships without a pad token. Token 0 is <|pad|>, the pad id in the model config.
    tok.pad_token = "<|pad|>"
    return tok


def load_model(dtype=torch.bfloat16, device="cuda"):
    ssd.apply()
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=dtype).to(device)
    ssd.force_torch_path()
    return model


def layer_params(model):
    return {n: p for n, p in model.named_parameters() if layer_index(n) is not None}


def snapshot(model):
    return {n: p.detach().float().clone() for n, p in layer_params(model).items()}


def save_vector(vector, path):
    save_file({n: t.to(torch.bfloat16).contiguous().cpu() for n, t in vector.items()}, path)


def load_vector(path, device="cuda"):
    return load_file(path, device=device)
