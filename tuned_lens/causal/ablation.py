"""Provides tools for ablating layers of a transformer model."""
from contextlib import contextmanager
from typing import Literal

import torch as th

from ..model_surgery import get_transformer_layers
from .utils import derange


@contextmanager
def ablate_layer(
    model: th.nn.Module,
    layer_index: int,
    method: Literal["resample", "mean", "zero"],
    *,
    mode: Literal["batch", "token"] = "batch",
):
    """Replace residual outputs of the specified layer with dummy values.

    If the method is "resample", the residuals are replaced with corresponding
    residuals from a randomly sampled sequence in the batch. If the method is "mean",
    the residuals are replaced with their minibatch means. If the method is "zero",
    all residuals are replaced with the zero vector.

    Args:
        model: The model to modify.
        layer_index: The index of the layer to modify.
        method: How to ablate the layer see above.
        mode: Whether to compute the mean only over the batch dimension or over the
            batch and token dimensions.
    """
    pass
