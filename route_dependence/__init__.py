"""Read-only transformer route measurements, separate from training code."""

import os


def prepare_transformers() -> None:
    """Select PyTorch without optional TensorFlow or quantization backends."""
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_FLAX", "0")
    import transformers.utils.import_utils as import_utils

    # All experiment weights are unquantized. An installed, incompatible torchao
    # otherwise imports Triton and probes devices during CPU test collection.
    import_utils._torchao_available = False
