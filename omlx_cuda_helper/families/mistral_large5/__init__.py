# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 NemoChonk (mistral_large5): the GPU-free part.

A cut sends the three residual streams (and the top-k of the last indexer when
an attention layer without one follows), and every layer keeps its own state,
so a stage can start at any layer. Vision and the MTP head never load.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ... import checkpoint

CONTRACT = 1
FIRST_STAGE_MIN = 1

ROOT = "language_model.model."


def owner(tensor: str) -> int | None | bool:
    """Layer of a tensor a stage loads, None for the embedding, else False."""
    if not tensor.startswith(ROOT):
        return False
    if tensor.startswith(ROOT + "embed_tokens."):
        return None
    layer = checkpoint.layer_of(tensor)
    return False if layer is None else layer


def resident(tensor: str) -> bool:
    return owner(tensor) is not False


def text_config(config: dict[str, Any]) -> dict[str, Any]:
    return config.get("text_config") or config


def _dense_extra(config: dict[str, Any], index: dict[str, Any], name: str) -> int:
    """Bytes an affine linear gains when a stage unpacks it to 16 bits.

    Routed expert banks and the embedding stay packed.
    """
    base = name.removesuffix(".weight")
    if base == name or ".switch_mlp." in name or "embed_tokens" in name:
        return 0
    scales = index.get(f"{base}.scales")
    if scales is None:
        return 0
    quant = checkpoint.quantization(config, base)
    if quant is None or quant.get("mode", "affine") != "affine":
        return 0
    weight = index[name]
    dense = weight.shape[0] * (weight.shape[1] * 32 // quant["bits"]) * 2
    biases = index.get(f"{base}.biases")
    return dense - weight.nbytes - scales.nbytes - (biases.nbytes if biases else 0)


def plan(model_dir: str | Path) -> tuple[int, list[int]]:
    """(bytes outside the layers, bytes per layer) a helper holds."""
    config = checkpoint.load_config(model_dir)
    index = checkpoint.tensors(model_dir)
    count = text_config(config)["num_hidden_layers"]
    shared, layers = 0, [0] * count
    for name, tensor in index.items():
        layer = owner(name)
        if layer is False:
            continue
        size = tensor.nbytes + _dense_extra(config, index, name)
        if layer is None:
            shared += size
        elif layer < count:
            layers[layer] += size
    return shared, layers
