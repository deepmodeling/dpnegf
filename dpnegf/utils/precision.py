"""Keep DeePTB's implicit tensor creation local to model operations."""

from contextlib import contextmanager


@contextmanager
def torch_default_dtype(dtype):
    """Restore the caller's process-wide default, including on inference errors."""
    import torch

    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def build_negf_model(checkpoint, common_options):
    """Build DeePTB layers under a predictable default without overriding a checkpoint."""
    import torch
    from dptb.nn.build import build_model

    # Scripted MLPs and plain tensors such as NNSK.r_map use the ambient
    # precision. DeePTB resolves the model dtype from the checkpoint if omitted.
    dtype = common_options.get("dtype") or "float32"
    if dtype not in ("float32", "float64"):
        raise ValueError("NEGF model dtype must be float32 or float64")
    with torch_default_dtype(getattr(torch, dtype)):
        return build_model(checkpoint=checkpoint, common_options=common_options)
