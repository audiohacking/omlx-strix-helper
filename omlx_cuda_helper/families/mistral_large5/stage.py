# SPDX-License-Identifier: Apache-2.0
"""One GPU stage of Mistral 5 NemoChonk: layers ``[first, last)``.

The boundary of every cut is the three residual streams ``s`` [1, L, 3,
hidden], plus ``t``, the top-k of the last indexer, when the stage before
produced one. A GDP layer's state is its conv window and recurrent state, sent
whole; a sparse layer's state is the K/V and indexer rows the chunk appended.
"""

from __future__ import annotations

import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from ... import checkpoint
from ...tensors import from_host, load, peak_bytes, to_host, unpack
from ...wire import HostArray
from . import ROOT, owner, text_config
from .layers import Config, GDPCache, KVCache, Layer, Weights

Arrays = dict[str, HostArray]


class Stage:
    def __init__(self, model_dir: str | Path, first: int, last: int):
        config = checkpoint.load_config(model_dir)
        self.cfg = Config.from_text(text_config(config))
        self.first, self.last = first, last
        info = mx.device_info()
        self.device = str(info.get("device_name") or info.get("architecture") or "")
        names: dict[int | None, list[str]] = {}
        for name in checkpoint.tensors(model_dir):
            layer = owner(name)
            if layer is not False:
                names.setdefault(layer, []).append(name)

        def load_layer(i: int) -> Layer:
            prefix = f"{ROOT}layers.{i}."
            raw = {
                n[len(prefix) :]: v for n, v in load(model_dir, names[i]).items()
            }
            layer = Layer(Weights(raw, config, prefix), self.cfg, i)
            mx.eval(layer.parameters())
            # The packed tensors of unpacked linears are no longer needed.
            del raw
            mx.clear_cache()
            return layer

        self._load_layer = load_layer
        self.layers = [load_layer(i) for i in range(first, last)]
        self.embedding = None
        if first == 0:
            prefix = ROOT + "embed_tokens."
            raw = load(model_dir, names[None])
            self.embedding = {n[len(prefix) :]: v for n, v in raw.items()}
            self.embedding_quant = checkpoint.quantization(
                config, ROOT + "embed_tokens"
            )
            mx.eval(list(self.embedding.values()))
        self.dtype = self.layers[0].input_norm.dtype

    def _embed(self, tokens: mx.array) -> mx.array:
        parts = {name: part[tokens] for name, part in self.embedding.items()}
        rows = parts["weight"]
        if "scales" in parts:
            rows = unpack(
                rows, parts["scales"], parts.get("biases"), self.embedding_quant
            )
        return rows

    def memory_bytes(self) -> int:
        return mx.get_active_memory()

    def peak_bytes(self) -> int:
        return peak_bytes()

    def drop_layer(self) -> None:
        """Free the weights of the last layer held."""
        self.layers.pop()
        self.last -= 1
        mx.clear_cache()

    def add_layer(self) -> None:
        """Load the layer after the last one held, as the stage loaded it."""
        layer = self._load_layer(self.last)
        layer.enable_kernels()
        self.layers.append(layer)
        self.last += 1

    def new_job(self, layers: int) -> list:
        return [layer.new_cache() for layer in self.layers[:layers]]

    def trim(self, job: list, layers: int) -> None:
        del job[layers:]

    def load_prefix(self, job: list, state: Arrays) -> None:
        for j, cache in enumerate(job):
            name = f"{self.first + j}."
            if isinstance(cache, GDPCache):
                for slot in range(2):
                    if f"{name}{slot}" in state:
                        cache.slots[slot] = from_host(state[f"{name}{slot}"])
            elif name + "k" in state:
                index = state.get(name + "ik")
                cache.append(
                    from_host(state[name + "k"]),
                    from_host(state[name + "v"]),
                    None if index is None else from_host(index),
                )
        mx.eval([a for cache in job for a in cache.arrays()])

    def enable_kernels(self) -> None:
        """Take the kernels whose results match the plain-ops reference."""
        for layer in self.layers:
            layer.enable_kernels()

    def _forward(self, job: list, streams: mx.array, top: mx.array | None):
        state: dict[str, mx.array] = {}
        for j, cache in enumerate(job):
            index = self.first + j
            streams, top = self.layers[j](streams, cache, top)
            if isinstance(cache, GDPCache):
                state.update({f"{index}.{s}": a for s, a in enumerate(cache.slots)})
            else:
                state.update({f"{index}.{n}": a for n, a in cache.appended.items()})
            # Bound the lazy graph (and its temporaries) to one layer.
            mx.eval(streams, *state.values(), *cache.arrays())
        return streams, top, state

    def _streams(self, h: mx.array) -> mx.array:
        return mx.contiguous(
            mx.broadcast_to(h[..., None, :], (*h.shape[:2], self.cfg.streams, h.shape[2]))
        )

    def warm(self, tokens: int) -> float:
        self.enable_kernels()
        ids = mx.arange(tokens, dtype=mx.int32) % (self.cfg.vocab - 3) + 3
        if self.first:
            shape = (1, tokens, self.cfg.streams, self.cfg.hidden)
            streams = mx.random.normal(shape).astype(self.dtype)
        else:
            streams = self._streams(self._embed(ids)[None])
        mx.eval(streams)
        seconds = 0.0
        # The first pass compiles kernels; the second one is the pace.
        for _ in range(2):
            began = time.perf_counter()
            self._forward(self.new_job(len(self.layers)), streams, None)
            mx.synchronize()
            seconds = time.perf_counter() - began
        mx.clear_cache()
        return seconds

    def run(
        self,
        job: list,
        *,
        start: int,
        tokens: np.ndarray,
        boundary: Arrays | None,
        inputs: Arrays,
        following: int,
        capture: dict | None,
    ) -> tuple[Arrays, Arrays]:
        top = None
        if boundary is None:
            ids = mx.array(np.asarray(tokens, dtype=np.int32))
            streams = self._streams(self._embed(ids)[None])
        else:
            streams = from_host(boundary["s"])
            if "t" in boundary:
                top = from_host(boundary["t"])
        streams, top, state = self._forward(job, streams, top)
        out = {"s": to_host(streams)}
        if top is not None and self._shares_top_k():
            out["t"] = to_host(top)
        return out, {name: to_host(a) for name, a in state.items()}

    def _shares_top_k(self) -> bool:
        """Whether an attention layer reads the top-k of an indexer before it."""
        cfg = self.cfg
        return any(
            not linear and not indexer
            for linear, indexer in zip(cfg.linear_kinds, cfg.indexers)
        )


def load_stage(model_dir: str | Path, first: int, last: int) -> Stage:
    return Stage(model_dir, first, last)
