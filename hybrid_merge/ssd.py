"""Makes the pure-PyTorch Mamba-2 scan in Falcon-H1 fit in GPU memory by computing its sums with einsum."""
import inspect
import textwrap

from transformers.models.falcon_h1 import modeling_falcon_h1 as falcon

# The fallback scan multiplies before it sums, so one batch of eight 1,000-token prompts builds a
# (batch, chunks, 128, 128, heads, 128) float32 tensor of about 14 GB. Each swap below computes the same sum
# with einsum. In float32, the patched model's logits match the original to within 6e-5.
_SWAPS = [
    ("C[:, :, :, None, :, :] * B[:, :, None, :, :, :]", 'torch.einsum("bclhn,bcshn->bclsh", C, B)'),
    ("G_intermediate.sum(dim=-1)", "G_intermediate"),
    ("(M[..., None] * hidden_states[:, :, None]).sum(dim=3)", 'torch.einsum("bclsh,bcshd->bclhd", M, hidden_states)'),
    ("(B_decay[..., None, :] * hidden_states[..., None]).sum(dim=2)",
     'torch.einsum("bclhn,bclhd->bchdn", B_decay, hidden_states)'),
    ("(decay_chunk[..., None, None] * states[:, :, None, ...]).sum(dim=1)",
     'torch.einsum("bczh,bchdn->bzhdn", decay_chunk, states)'),
    ("(C[..., None, :] * states[:, :, None, ...])", 'torch.einsum("bclhn,bchdn->bclhd", C, states)'),
    ("C_times_states.sum(-1)", "C_times_states"),
]
_ORIGINAL = falcon.FalconH1Mixer.torch_forward


def apply():
    if falcon.FalconH1Mixer.torch_forward is not _ORIGINAL:
        return
    source = textwrap.dedent(inspect.getsource(_ORIGINAL))
    for old, new in _SWAPS:
        if source.count(old) != 1:
            raise RuntimeError(f"expected one '{old}' in FalconH1Mixer.torch_forward, check the transformers version")
        source = source.replace(old, new)
    namespace = {}
    exec(compile(source, falcon.__file__, "exec"), falcon.__dict__, namespace)
    falcon.FalconH1Mixer.torch_forward = namespace["torch_forward"]


def force_torch_path():
    # Each mixer sets this flag when it is built, and it turns on when mamba-ssm kernels are installed or fetched
    # from the Hugging Face hub. Turning it off afterwards keeps every machine on the same patched scan.
    falcon.is_fast_path_available = False
