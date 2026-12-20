# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 NemoChonk decoder layers on MLX ops.

Each block mirrors oMLX's ``omlx/patches/mistral_large5`` modules: the same
rounding points as their plain-ops paths, without the Metal kernels.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ... import checkpoint
from ...tensors import Linear
from ..qwen4_exp import kernels as qwen4_kernels
from . import kernels

logger = logging.getLogger(__name__)

# Query rows a sparse attention or indexer step holds at once: the selected
# keys of 128 rows are 128 MB at a top-k of 2048 and head dimension 256.
_ROWS = 128
# Query rows an indexer step scores with the kernels: their bf16 head dots at a
# 128K-token past are 0.5 GB.
_INDEX_ROWS = 512


@dataclass(frozen=True)
class Config:
    hidden: int
    vocab: int
    eps: float
    streams: int
    max_forget: float
    heads: int
    head_dim: int
    v_head_dim: int
    linear_kinds: tuple[bool, ...]
    ffn_kinds: tuple[str, ...]
    indexers: tuple[bool, ...]
    k_heads: int
    v_heads: int
    k_dim: int
    v_dim: int
    conv: int
    householder: int
    decay_floor: float | None
    top_k: int
    scaling: float
    sigmoid: bool
    normalize: bool
    bias_on_logits: bool
    clamp: float
    index_top_k: int | None
    index_heads: int
    index_dim: int
    index_eps: float

    @classmethod
    def from_text(cls, text: dict[str, Any]) -> "Config":
        kinds = text["layer_types"]
        pattern = text.get("index_topk_pattern") or [
            "F" if kind == "full_attention" else "D" for kind in kinds
        ]
        top_k = text.get("index_topk")
        indexers = tuple(
            kind == "full_attention"
            and top_k is not None
            and (pattern[i] == "F" if i < len(pattern) else True)
            for i, kind in enumerate(kinds)
        )
        return cls(
            hidden=text["hidden_size"],
            vocab=text["vocab_size"],
            eps=text["rms_norm_eps"],
            streams=text.get("num_residual_streams", 3),
            max_forget=float(text.get("wide_residual_max_forget", 0.1)),
            heads=text["num_attention_heads"],
            head_dim=text["head_dim"],
            v_head_dim=text.get("v_head_dim") or text["head_dim"],
            linear_kinds=tuple(kind == "linear_attention" for kind in kinds),
            ffn_kinds=tuple(text["ffn_layer_types"]),
            indexers=indexers,
            k_heads=text["linear_num_key_heads"],
            v_heads=text["linear_num_value_heads"],
            k_dim=text["linear_key_head_dim"],
            v_dim=text["linear_value_head_dim"],
            conv=text["linear_conv_kernel_dim"],
            householder=text["linear_num_householder"],
            decay_floor=text.get("linear_decay_lower_bound"),
            top_k=text["num_experts_per_tok"],
            scaling=float(text["routed_scaling_factor"]),
            sigmoid=text.get("scoring_func", "sigmoid") == "sigmoid",
            normalize=bool(text.get("norm_topk_prob", True)),
            bias_on_logits=text.get("router_bias_space", "score") == "logit",
            clamp=float(text.get("activation_tanh_clamp_scale", 16.0)),
            index_top_k=top_k,
            index_heads=text.get("index_n_heads", 4),
            index_dim=text.get("index_head_dim", 128),
            index_eps=text.get("indexer_norm_eps", 1e-6),
        )


class Weights:
    """One layer's tensors by local name, with their checkpoint quantization."""

    def __init__(self, raw: dict[str, mx.array], config: dict[str, Any], path: str):
        self.raw, self.config, self.path = raw, config, path

    def __getitem__(self, name: str) -> mx.array:
        return self.raw[name]

    def get(self, name: str) -> mx.array | None:
        return self.raw.get(name)

    def at(self, prefix: str) -> "Weights":
        """The tensors under ``prefix.`` by their names below it."""
        cut = len(prefix) + 1
        raw = {n[cut:]: v for n, v in self.raw.items() if n.startswith(prefix + ".")}
        return Weights(raw, self.config, f"{self.path}{prefix}.")

    def linear(self, name: str, dtype: mx.Dtype | None = None) -> Linear:
        quant = checkpoint.quantization(self.config, self.path + name)
        return Linear(self.raw, name, quant, dtype=dtype)

    def bank(self, name: str) -> tuple[mx.array, mx.array | None, dict | None]:
        """A routed expert bank as stored: (weight, scales, quantization)."""
        quant = checkpoint.quantization(self.config, self.path + name)
        return self.raw[f"{name}.weight"], self.raw.get(f"{name}.scales"), quant


def clamped_relu2(x: mx.array, clamp: float) -> mx.array:
    clamped = (clamp * mx.tanh(x.astype(mx.float32) / clamp)).astype(x.dtype)
    relu = mx.maximum(clamped, 0)
    return relu * relu


def wide_read(streams: mx.array, logit: mx.array, weight: mx.array, eps: float):
    """The streams mixed by their read gates, then RMS normalized."""
    factors = mx.sigmoid(logit.astype(mx.float32)).astype(streams.dtype)
    mix = mx.sum(
        streams.astype(mx.float32) * factors.astype(mx.float32)[None, None, :, None],
        axis=-2,
    ).astype(streams.dtype)
    return mx.fast.rms_norm(mix, weight, eps)


def wide_write(
    streams: mx.array, update: mx.array, gates: tuple[mx.array, mx.array]
) -> mx.array:
    write, retention = gates
    out = (
        streams.astype(mx.float32) * retention[None, None, :, None]
        + update.astype(mx.float32)[:, :, None, :] * write[None, None, :, None]
    )
    return out.astype(streams.dtype)


def _write_gates(w: Weights, name: str, max_forget: float):
    write = 2.0 * mx.sigmoid(w[f"{name}.write_logit"].astype(mx.float32))
    retention = 1.0 - max_forget * mx.sigmoid(
        -w[f"{name}.retention_logit"].astype(mx.float32)
    )
    return write, retention


class GDPCache:
    """A GDP layer's conv window and recurrent state."""

    def __init__(self):
        self.slots: list[mx.array | None] = [None, None]

    def arrays(self) -> list[mx.array]:
        return [a for a in self.slots if a is not None]


class KVCache:
    """A sparse layer's keys, values and indexer keys; ``appended`` holds the
    rows the last chunk added."""

    def __init__(self):
        self.keys = self.values = self.index = None
        self.appended: dict[str, mx.array] = {}

    @staticmethod
    def _join(old: mx.array | None, new: mx.array) -> mx.array:
        return new if old is None else mx.concatenate([old, new], axis=2)

    def append(self, keys: mx.array, values: mx.array, index: mx.array | None):
        self.keys = self._join(self.keys, keys)
        self.values = self._join(self.values, values)
        self.appended = {"k": keys, "v": values}
        if index is not None:
            self.index = self._join(self.index, index)
            self.appended["ik"] = index

    def arrays(self) -> list[mx.array]:
        return [a for a in (self.keys, self.values, self.index) if a is not None]


def gdp_inputs(q, k):
    """q and k as the recurrence reads them: unit rows in float32, q scaled."""
    q, k = q.astype(mx.float32), k.astype(mx.float32)
    q = q * mx.rsqrt(mx.sum(q * q, axis=-1, keepdims=True) + 1e-6) * q.shape[-1] ** -0.5
    k = k * mx.rsqrt(mx.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    return q, k


def gdp_recurrence(q, k, v, g, beta, state):
    """The Gated DeltaProduct recurrence, one token at a time in float32.

    q [B, L, H, Dk] and k [B, L, H, M, Dk] from ``gdp_inputs``, v [B, L, H, M,
    Dv], g [B, L, H], beta [B, L, H, M]; ``state`` [B, H, Dv, Dk]. Returns
    (y float32, state).
    """
    batch, length, heads, head_k = q.shape
    steps, head_v = k.shape[3], v.shape[-1]
    s = (
        mx.zeros((batch, heads, head_v, head_k), mx.float32)
        if state is None
        else state.astype(mx.float32)
    )
    v, g, beta = (a.astype(mx.float32) for a in (v, g, beta))
    out = []
    for t in range(length):
        s = s * g[:, t, :, None, None]
        for m in range(steps):
            km = k[:, t, :, m, :]
            pred = mx.sum(s * km[:, :, None, :], axis=-1)
            delta = beta[:, t, :, m][:, :, None] * (v[:, t, :, m, :] - pred)
            s = s + delta[:, :, :, None] * km[:, :, None, :]
        out.append(mx.sum(s * q[:, t, :, None, :], axis=-1))
    return mx.stack(out, axis=1), s


class GDP:
    """Gated DeltaProduct linear attention."""

    def __init__(self, w: Weights, cfg: Config):
        self.cfg = cfg
        self.q_dim = cfg.k_heads * cfg.k_dim
        self.k_dim = cfg.k_heads * cfg.householder * cfg.k_dim
        self.v_dim = cfg.v_heads * cfg.householder * cfg.v_dim
        self.conv_dim = self.q_dim + self.k_dim + self.v_dim
        self.out_dim = cfg.v_heads * cfg.v_dim
        self.qkv_gate = w.linear("wqkv_gate")
        self.decay_beta = w.linear("w_decay_beta")
        self.conv_weight = w["conv1d.weight"]
        self.a_log = w["A_log"].astype(mx.float32)
        self.dt_bias = w["dt_bias"].astype(mx.float32)
        self.norm_weight = w["o_norm.weight"]
        self.out = w.linear("o_proj")
        self.recurrence = gdp_recurrence
        self.fused_pre = False

    def enable_kernels(self) -> None:
        """Take the HIP conv, norms and recurrence if they reproduce the ops."""
        cfg = self.cfg
        if not kernels.available() or not kernels.gdp_fits(cfg.k_dim, cfg.v_dim):
            return
        keys = mx.random.split(mx.random.key(7), 2)
        width = self.conv_dim + self.out_dim
        proj = mx.random.normal((1, 37, width), key=keys[0]).astype(self.conv_weight.dtype)
        window = mx.random.normal((1, cfg.conv - 1, self.conv_dim), key=keys[1]).astype(proj.dtype)
        conv_input = mx.concatenate([window, proj[..., : self.conv_dim]], axis=1)
        want = self._prework(proj, window, conv_input)
        self.fused_pre = True
        got = self._prework(proj, window, conv_input)
        self.fused_pre = all(
            qwen4_kernels.close(a, b, "GDP prework") for a, b in zip(got, want)
        )
        keys = mx.random.split(mx.random.key(5), 6)
        shape = (1, 9, cfg.v_heads)
        q, k = gdp_inputs(
            mx.random.normal((*shape, cfg.k_dim), key=keys[0]),
            mx.random.normal((*shape, cfg.householder, cfg.k_dim), key=keys[1]),
        )
        v = mx.random.normal((*shape, cfg.householder, cfg.v_dim), key=keys[2])
        g = mx.random.uniform(0.5, 1.0, shape, key=keys[3])
        beta = mx.random.uniform(0.0, 1.0, (*shape, cfg.householder), key=keys[4])
        state = 0.1 * mx.random.normal((1, cfg.v_heads, cfg.v_dim, cfg.k_dim), key=keys[5])
        want = gdp_recurrence(q, k, v, g, beta, state)
        got = kernels.gdp(q, k, v, g, beta, state)
        if all(mx.allclose(a, b, rtol=1e-4, atol=1e-5).item() for a, b in zip(got, want)):
            self.recurrence = kernels.gdp
        else:
            logger.warning("GDP kernel differs from the reference; using the reference")

    def parameters(self) -> list[mx.array]:
        own = [self.conv_weight, self.a_log, self.dt_bias, self.norm_weight]
        return own + [
            a for lin in (self.qkv_gate, self.decay_beta, self.out) for a in lin.parameters()
        ]

    def _gated_norm(self, y: mx.array, gate: mx.array) -> mx.array:
        shape = y.shape
        yf = y.astype(mx.float32) * nn.silu(gate.astype(mx.float32))
        groups = yf.reshape(*shape[:-1], -1, self.cfg.v_dim)
        var = mx.mean(groups * groups, axis=-1, keepdims=True)
        normed = (groups * mx.rsqrt(var + self.cfg.eps)).reshape(shape)
        return (normed * self.norm_weight.astype(mx.float32)).astype(y.dtype)

    def _prework(self, qkv_gate, window, conv_input):
        """(q, k) as the recurrence reads them and v, from the projection."""
        cfg = self.cfg
        batch, length, _ = qkv_gate.shape
        if self.fused_pre:
            act = kernels.gdp_conv(qkv_gate, window, self.conv_weight, self.conv_dim)
            q, k = kernels.gdp_norm(act, cfg.k_heads, cfg.k_heads * cfg.householder, cfg.k_dim)
            k = k.reshape(batch, length, cfg.k_heads, cfg.householder, cfg.k_dim)
        else:
            act = nn.silu(mx.conv1d(conv_input, self.conv_weight, groups=self.conv_dim))
            q, k = gdp_inputs(
                act[..., : self.q_dim].reshape(batch, length, cfg.k_heads, cfg.k_dim),
                act[..., self.q_dim : self.q_dim + self.k_dim].reshape(
                    batch, length, cfg.k_heads, cfg.householder, cfg.k_dim
                ),
            )
        v = act[..., self.q_dim + self.k_dim :].reshape(
            batch, length, cfg.v_heads, cfg.householder, cfg.v_dim
        )
        return mx.contiguous(q), mx.contiguous(k), mx.contiguous(v)

    def __call__(self, x: mx.array, cache: GDPCache) -> mx.array:
        cfg = self.cfg
        batch, length, _ = x.shape
        qkv_gate = self.qkv_gate(x)
        mixed, gate = qkv_gate[..., : self.conv_dim], qkv_gate[..., self.conv_dim :]
        decay_beta = self.decay_beta(x)
        decay = decay_beta[..., : cfg.v_heads]
        beta_logits = decay_beta[..., cfg.v_heads :].reshape(
            batch, length, cfg.v_heads, cfg.householder
        )
        window = cache.slots[0]
        if window is None:
            window = mx.zeros((batch, cfg.conv - 1, self.conv_dim), x.dtype)
        keep = cfg.conv - 1
        conv_input = None
        if not self.fused_pre or length < keep:
            conv_input = mx.concatenate([window, mixed], axis=1)
            cache.slots[0] = mx.contiguous(conv_input[:, -keep:, :])
        else:
            cache.slots[0] = mx.contiguous(mixed[:, -keep:, :])
        q, k, v = self._prework(qkv_gate, window, conv_input)
        log_decay = -mx.exp(self.a_log) * nn.softplus(
            decay.astype(mx.float32) + self.dt_bias
        )
        if cfg.decay_floor is not None:
            log_decay = mx.maximum(log_decay, cfg.decay_floor)
        g = mx.exp(log_decay)
        beta = mx.sigmoid(beta_logits.astype(mx.float32))
        y, cache.slots[1] = self.recurrence(q, k, v, g, beta, cache.slots[1])
        y = y.astype(x.dtype).reshape(batch, length, self.out_dim)
        return self.out(self._gated_norm(y, gate))


class Indexer:
    """The lightning indexer: each query row's top-k keys by ReLU-weighted scores."""

    def __init__(self, w: Weights, cfg: Config):
        self.cfg = cfg
        self.q_norm = (w["indexer.q_input_norm.weight"], w.get("indexer.q_input_norm.bias"))
        self.k_norm = (w["indexer.k_norm.weight"], w.get("indexer.k_norm.bias"))
        self.wq = w.linear("indexer.wq_b")
        self.wk = w.linear("indexer.wk")
        self.weights_proj = w.linear("indexer.weights_proj")
        self.scale = (cfg.index_dim**-0.5) * (cfg.index_heads**-0.5)
        self.fused = False

    def enable_kernels(self) -> None:
        """Take the fused score kernel if it gives the reference's scores."""
        if not kernels.available():
            return
        keys = mx.random.split(mx.random.key(3), 3)
        heads, dim = self.cfg.index_heads, self.cfg.index_dim
        q = mx.random.normal((1, heads, 37, dim), key=keys[0]).astype(mx.bfloat16)
        k = mx.random.normal((1, 1, 300, dim), key=keys[1]).astype(mx.bfloat16)
        w = mx.random.normal((1, 37, heads), key=keys[2])
        want = self._scores(q, k, w, 263, fused=False)
        got = self._scores(q, k, w, 263, fused=True)
        # Keys past a row are -inf in both; the rest compare as values.
        seen = mx.isfinite(want)
        if not (
            mx.array_equal(seen, mx.isfinite(got)).item()
            and qwen4_kernels.close(
                mx.where(seen, got, 0), mx.where(seen, want, 0), "Indexer score"
            )
        ):
            return
        # The selection: the scores it keeps, as a sorted list, are the
        # reference's (ties at the cut may pick other keys of equal score).
        top_k = min(self.cfg.index_top_k, 64)
        scores = want
        mine = kernels.top_k(scores, top_k)
        theirs = mx.argpartition(-scores, kth=top_k - 1, axis=-1)[..., :top_k]
        kept = [mx.sort(mx.take_along_axis(scores, p, axis=-1), axis=-1) for p in (mine, theirs)]
        self.fused = mx.array_equal(*kept).item() and mx.array_equal(
            mine, mx.sort(mine, axis=-1)
        ).item()
        if not self.fused:
            logger.warning("Indexer top-k kernel differs from argpartition; using the ops")

    def parameters(self) -> list[mx.array]:
        norms = [a for a in (*self.q_norm, *self.k_norm) if a is not None]
        return norms + [
            a for lin in (self.wq, self.wk, self.weights_proj) for a in lin.parameters()
        ]

    def keys(self, x: mx.array) -> mx.array:
        batch, length, _ = x.shape
        keys = mx.fast.layer_norm(self.wk(x), *self.k_norm, self.cfg.index_eps)
        return keys.reshape(batch, 1, length, self.cfg.index_dim)

    def __call__(self, x: mx.array, keys: mx.array) -> mx.array | None:
        cfg = self.cfg
        batch, length, _ = x.shape
        total = keys.shape[2]
        if cfg.index_top_k >= total:
            return None
        q = self.wq(mx.fast.layer_norm(x, *self.q_norm, cfg.index_eps))
        q = q.reshape(batch, length, cfg.index_heads, cfg.index_dim).transpose(0, 2, 1, 3)
        weights = self.weights_proj(x).astype(mx.float32) * self.scale
        offset = total - length
        picks = []
        # The kernels select each row in its own workgroup: give them more rows.
        step = _INDEX_ROWS if self.fused else _ROWS
        for lo in range(0, length, step):
            hi = min(length, lo + step)
            scores = self._scores(
                q[:, :, lo:hi], keys, weights[:, lo:hi], offset + lo, self.fused
            )
            if self.fused:
                picks.append(kernels.top_k(scores, cfg.index_top_k)[None])
            else:
                top = mx.argpartition(-scores, kth=cfg.index_top_k - 1, axis=-1)
                picks.append(top[None, :, : cfg.index_top_k].astype(mx.int32))
            mx.eval(picks[-1])
        return picks[0] if len(picks) == 1 else mx.concatenate(picks, axis=1)

    def _scores(self, q, keys, weights, first: int, fused: bool) -> mx.array:
        """Scores [rows, keys] of query rows that see keys up to ``first + row``.

        As the host: head dots in the input dtype, their ReLU weighted and
        summed in float32, and a 16-bit model selects from scores rounded
        to bf16 at the top-k sizes of the host's native selection.
        """
        dots = q @ keys.swapaxes(-1, -2)
        if fused:
            return kernels.index_scores(dots, weights, first)
        total = keys.shape[2]
        scores = mx.sum(
            mx.maximum(dots[0].astype(mx.float32), 0.0)
            * weights[0].transpose(1, 0)[..., None],
            axis=0,
        )
        rows = mx.arange(first, first + q.shape[2], dtype=mx.int32)[:, None]
        scores = mx.where(
            mx.arange(total, dtype=mx.int32)[None, :] <= rows, scores, -mx.inf
        )
        if q.dtype in (mx.bfloat16, mx.float16) and self.cfg.index_top_k in (512, 2048):
            scores = scores.astype(mx.bfloat16)
        return scores


class Attention:
    """NoPE multi-query attention, over each row's top-k keys when it has them."""

    def __init__(self, w: Weights, cfg: Config, indexer: bool):
        self.cfg = cfg
        self.qkv = w.linear("qkv_proj")
        self.out = w.linear("o_proj")
        self.indexer = Indexer(w, cfg) if indexer else None
        self.q_size = cfg.heads * cfg.head_dim
        self.k_size = cfg.head_dim
        self.scale = cfg.head_dim**-0.5
        self.fused = False

    def enable_kernels(self) -> None:
        """Take the sparse attention kernel if it gives the reference's rows."""
        cfg = self.cfg
        if self.indexer is not None:
            self.indexer.enable_kernels()
        if not (
            kernels.available()
            and cfg.index_top_k is not None
            and kernels.sparse_fits(cfg.heads, cfg.head_dim, cfg.v_head_dim, cfg.index_top_k)
        ):
            return
        keys = mx.random.split(mx.random.key(9), 4)
        total, rows, top_k = cfg.index_top_k + 300, 37, cfg.index_top_k
        q = mx.random.normal((1, cfg.heads, rows, cfg.head_dim), key=keys[0]).astype(mx.bfloat16)
        k = mx.random.normal((1, 1, total, cfg.head_dim), key=keys[1]).astype(mx.bfloat16)
        v = mx.random.normal((1, 1, total, cfg.head_dim), key=keys[2]).astype(mx.bfloat16)
        # Picks past a row's position occur when a prompt starts below top_k.
        top = mx.argsort(mx.random.uniform(shape=(1, rows, total), key=keys[3]), axis=-1)
        top = top[..., :top_k].astype(mx.int32)
        want = self._sparse(q, k, v, top)
        got = kernels.sparse_attention(q, k, v, top, total - rows, self.scale)
        self.fused = qwen4_kernels.close(got, want, "Sparse attention")

    def parameters(self) -> list[mx.array]:
        own = [a for lin in (self.qkv, self.out) for a in lin.parameters()]
        return own + (self.indexer.parameters() if self.indexer else [])

    def _sparse(self, q, keys, values, top):
        """q [B, H, L, D] over keys [B, 1, T, D] at ``top`` [B, L, K]."""
        batch, _, length, _ = q.shape
        total = keys.shape[2]
        rows = mx.arange(total - length, total, dtype=mx.int32)[None, :, None]
        valid = top <= rows
        flat_k, flat_v = keys[0, 0], values[0, 0]
        outs = []
        for lo in range(0, length, _ROWS):
            hi = min(length, lo + _ROWS)
            idx = top[0, lo:hi]
            k_sel, v_sel = flat_k[idx], flat_v[idx]
            q_c = q[0, :, lo:hi].transpose(1, 0, 2)
            scores = (q_c @ k_sel.swapaxes(-1, -2)).astype(mx.float32) * self.scale
            scores = mx.where(valid[0, lo:hi][:, None, :], scores, -mx.inf)
            probs = mx.softmax(scores, axis=-1).astype(v_sel.dtype)
            outs.append((probs @ v_sel).transpose(1, 0, 2)[None])
        return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)

    def __call__(self, x: mx.array, cache: KVCache, shared: mx.array | None):
        cfg = self.cfg
        batch, length, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = mx.split(qkv, [self.q_size, self.q_size + self.k_size], axis=-1)
        q = q.reshape(batch, length, cfg.heads, cfg.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(batch, length, 1, cfg.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(batch, length, 1, cfg.v_head_dim).transpose(0, 2, 1, 3)
        index_keys = self.indexer.keys(x) if self.indexer else None
        cache.append(k, v, index_keys)
        top = shared
        if self.indexer is not None:
            top = self.indexer(x, cache.index)
        if top is not None and self.fused:
            total = cache.keys.shape[2]
            out = kernels.sparse_attention(
                q, cache.keys, cache.values, top, total - length, self.scale
            )
        elif top is not None:
            out = self._sparse(q, cache.keys, cache.values, top)
        else:
            out = mx.fast.scaled_dot_product_attention(
                q,
                cache.keys,
                cache.values,
                scale=self.scale,
                mask="causal" if length > 1 else None,
            )
        out = out.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self.out(out), top


class Dense:
    """Non-gated FFN with the tanh-clamped squared ReLU."""

    def __init__(self, w: Weights, cfg: Config, prefix: str):
        self.clamp = cfg.clamp
        self.w1, self.w2 = w.linear(f"{prefix}.w1"), w.linear(f"{prefix}.w2")
        self.act = clamped_relu2

    def enable_kernels(self) -> None:
        """Take the fused activation if it gives the ops' bits."""
        if not kernels.available() or self.w1.dtype != mx.bfloat16:
            return
        x = (4 * mx.random.normal((1, 37, 512), key=mx.random.key(17))).astype(mx.bfloat16)
        if mx.array_equal(kernels.clamped_relu2(x, self.clamp), clamped_relu2(x, self.clamp)).item():
            self.act = kernels.clamped_relu2
        else:
            logger.warning("Clamped ReLU2 kernel differs from the ops; using the ops")

    def parameters(self) -> list[mx.array]:
        return self.w1.parameters() + self.w2.parameters()

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(self.act(self.w1(x), self.clamp))


class LatentMoE:
    """Routed experts in a latent space, plus a shared expert on the FFN input."""

    def __init__(self, w: Weights, cfg: Config):
        self.cfg = cfg
        self.gate = w.linear("mlp.gate", dtype=None)
        self.router_bias = w.get("mlp.router_biases")
        self.down = w.linear("mlp.routed_expert_down_proj")
        self.norm = w["mlp.routed_expert_norm.weight"]
        self.up = w.linear("mlp.routed_expert_up_proj")
        self.banks = [w.bank(f"mlp.switch_mlp.{n}") for n in ("w1", "w2")]
        self.fp4: tuple | None = None
        self.shared = Dense(w, cfg, "mlp.shared_experts")

    def enable_kernels(self) -> None:
        """Take the HIP MXFP4 expert kernel if it gives what gather_qmm gives.

        The banks are then held only in the order that kernel reads them.
        """
        first, second = self.banks
        latent, inner = first[0].shape[2] * 8, second[0].shape[2] * 8
        if not (
            kernels.available()
            and kernels.fp4_fits(first, latent)
            and kernels.fp4_fits(second, inner)
        ):
            return
        rows, count = 256, first[0].shape[0]
        keys = mx.random.split(mx.random.key(11), 3)
        x = mx.random.normal((1, rows, latent), key=keys[0]).astype(mx.bfloat16)
        # One expert with more routes than a workgroup takes at once, the others few.
        others = mx.random.randint(1, count, (1, rows, self.cfg.top_k - 1), key=keys[1])
        chosen = mx.concatenate([mx.zeros((1, rows, 1), mx.int32), others], -1)
        weights = mx.random.uniform(0.0, 1.0, chosen.shape, key=keys[2])
        want = self.experts(x, chosen, weights)
        self.fp4 = (kernels.fp4_bank(first), kernels.fp4_bank(second))
        got = self.experts(x, chosen, weights)
        mx.eval(want, got)
        if qwen4_kernels.close(got, want, "MXFP4 expert"):
            self.banks = None
            mx.clear_cache()
        else:
            self.fp4 = None

    def parameters(self) -> list[mx.array]:
        own = [self.norm] + ([self.router_bias] if self.router_bias is not None else [])
        held = self.fp4 if self.banks is None else [bank[:2] for bank in self.banks]
        banks = [a for bank in held for a in bank if a is not None]
        lins = [a for lin in (self.gate, self.down, self.up) for a in lin.parameters()]
        return own + banks + lins + self.shared.parameters()

    def route(self, x: mx.array) -> tuple[mx.array, mx.array]:
        cfg = self.cfg
        logits = self.gate(x).astype(mx.float32)
        scores = mx.sigmoid(logits) if cfg.sigmoid else mx.softmax(logits, axis=-1)
        keys = scores
        if self.router_bias is not None:
            keys = (logits if cfg.bias_on_logits else scores) + self.router_bias.astype(
                mx.float32
            )
        chosen = mx.argpartition(-keys, kth=cfg.top_k - 1, axis=-1)[..., : cfg.top_k]
        weights = mx.take_along_axis(scores, chosen, axis=-1)
        if cfg.normalize:
            weights = weights / mx.maximum(mx.sum(weights, axis=-1, keepdims=True), 1e-20)
        return chosen, weights * cfg.scaling

    @staticmethod
    def _bank(x: mx.array, bank: tuple, experts: mx.array) -> mx.array:
        weight, scales, quant = bank
        if scales is None:
            return mx.gather_mm(
                x, weight.swapaxes(-1, -2), rhs_indices=experts, sorted_indices=True
            )
        return mx.gather_qmm(
            x,
            weight,
            scales,
            None,
            rhs_indices=experts,
            transpose=True,
            group_size=quant["group_size"],
            bits=quant["bits"],
            mode=quant.get("mode", "affine"),
            sorted_indices=True,
        )

    def experts(self, x: mx.array, chosen: mx.array, weights: mx.array) -> mx.array:
        """Each row's expert outputs, weighted and summed: [B, L, latent]."""
        batch, length, latent = x.shape
        k = chosen.shape[-1]
        flat = chosen.reshape(-1)
        order = mx.argsort(flat)
        experts = flat[order]
        if self.fp4 is not None:
            offsets = kernels.expert_offsets(experts.astype(mx.uint32), self.fp4[0][0].shape[0])
            src = (order // k).astype(mx.uint32)
            h = kernels.fp4_experts(
                mx.contiguous(x.reshape(-1, latent)), self.fp4[0], offsets, src, self.cfg.clamp
            )
            y = kernels.fp4_experts(h, self.fp4[1], offsets, None, None)
        else:
            rows = x.reshape(-1, latent)[order // k][:, None]
            h = clamped_relu2(self._bank(rows, self.banks[0], experts), self.cfg.clamp)
            y = self._bank(h, self.banks[1], experts)[:, 0]
        y = y[mx.argsort(order)].reshape(batch, length, k, latent)
        return mx.sum(y * weights[..., None].astype(y.dtype), axis=-2)

    def __call__(self, ffn_in: mx.array, shortcut_in: mx.array) -> mx.array:
        chosen, weights = self.route(shortcut_in)
        routed = self.experts(self.down(shortcut_in), chosen, weights)
        routed = self.up(mx.fast.rms_norm(routed, self.norm, self.cfg.eps))
        return routed + self.shared(ffn_in)


class Layer:
    """One block: a GDP or sparse attention mixer, then an optional FFN or MoE."""

    def __init__(self, w: Weights, cfg: Config, index: int):
        self.cfg = cfg
        self.read, self.write = wide_read, wide_write
        self.linear = cfg.linear_kinds[index]
        self.mixer = (
            GDP(w.at("self_attn"), cfg)
            if self.linear
            else Attention(w.at("self_attn"), cfg, cfg.indexers[index])
        )
        self.input_norm = w["input_layernorm.weight"]
        self.attn_read = w["attention_wide_residual.read_logit"]
        self.attn_write = _write_gates(w, "attention_wide_residual", cfg.max_forget)
        kind = cfg.ffn_kinds[index]
        self.ffn: Dense | LatentMoE | None = None
        if kind != "none":
            self.ffn_norm = w["post_attention_layernorm.weight"]
            self.ffn_read = w["ffn_wide_residual.read_logit"]
            self.ffn_write = _write_gates(w, "ffn_wide_residual", cfg.max_forget)
            self.ffn = LatentMoE(w, cfg) if kind == "moe" else Dense(w, cfg, "mlp")
        self.shortcut = None
        if kind == "moe":
            self.shortcut = (
                w["mlp.shortcut_wide_residual.read_logit"],
                w["mlp.shortcut_norm.weight"],
            )

    def parameters(self) -> list[mx.array]:
        own = [self.input_norm, self.attn_read, *self.attn_write]
        if self.shortcut is not None:
            own += list(self.shortcut)
        if self.ffn is not None:
            own += [self.ffn_norm, self.ffn_read, *self.ffn_write]
            own += self.ffn.parameters()
        return own + self.mixer.parameters()

    def enable_kernels(self) -> None:
        self._take_wide()
        if self.linear:
            self.mixer.enable_kernels()
        if isinstance(self.ffn, LatentMoE):
            self.ffn.enable_kernels()
            self.ffn.shared.enable_kernels()
        elif self.ffn is not None:
            self.ffn.enable_kernels()
        if not self.linear:
            self.mixer.enable_kernels()

    def _take_wide(self) -> None:
        """Take the fused stream read and write if they give the ops' rows."""
        cfg, dtype = self.cfg, self.input_norm.dtype
        if not (kernels.available() and kernels.wide_fits(cfg.hidden, dtype)):
            return
        keys = mx.random.split(mx.random.key(13), 2)
        streams = mx.random.normal((1, 37, cfg.streams, cfg.hidden), key=keys[0]).astype(dtype)
        update = mx.random.normal((1, 37, cfg.hidden), key=keys[1]).astype(dtype)
        read = (streams, self.attn_read, self.input_norm, cfg.eps)
        if qwen4_kernels.close(kernels.wide_read(*read), wide_read(*read), "Stream read"):
            self.read = kernels.wide_read
        write = (streams, update, self.attn_write)
        if qwen4_kernels.close(kernels.wide_write(*write), wide_write(*write), "Stream write"):
            self.write = kernels.wide_write

    def new_cache(self) -> GDPCache | KVCache:
        return GDPCache() if self.linear else KVCache()

    def __call__(self, streams, cache, top):
        cfg = self.cfg
        mixer_in = self.read(streams, self.attn_read, self.input_norm, cfg.eps)
        shortcut = None
        if self.shortcut is not None:
            # The MoE shortcut reads the streams the mixer read.
            shortcut = self.read(streams, *self.shortcut, cfg.eps)
        if self.linear:
            out = self.mixer(mixer_in, cache)
        else:
            out, top = self.mixer(mixer_in, cache, top)
        streams = self.write(streams, out, self.attn_write)
        if self.ffn is None:
            return streams, top
        ffn_in = self.read(streams, self.ffn_read, self.ffn_norm, cfg.eps)
        out = self.ffn(ffn_in) if shortcut is None else self.ffn(ffn_in, shortcut)
        return self.write(streams, out, self.ffn_write), top
