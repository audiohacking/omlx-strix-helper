# SPDX-License-Identifier: Apache-2.0
"""GPU kernels for Mistral 5 NemoChonk stages (HIP through mx.fast.cuda_kernel).

A stage takes a kernel only after it reproduces the plain-ops reference.
"""

from __future__ import annotations

import mlx.core as mx

from ..qwen4_exp.hip import _HEADER, available
from ..qwen4_exp.kernels import expert_offsets

__all__ = ["available", "clamped_relu2", "expert_offsets", "fp4_bank", "fp4_experts", "fp4_fits", "gdp", "gdp_conv", "gdp_fits", "gdp_norm", "index_scores", "sparse_attention", "sparse_fits", "top_k", "wide_fits", "wide_read", "wide_write"]


# The Gated DeltaProduct recurrence: one lane owns one value row of a head and
# its whole state row in registers; the step's keys and query reach every lane
# as scalars, so a step has no shuffles and no memory in its path. A token
# applies its gate, then M Householder substeps (predict, correct, update),
# then reads the row out with the query. q and k arrive normalized, float32.
_GDP_SOURCE = """
const uint32_t n = blockIdx.z;
const uint32_t lane = threadIdx.x;
const uint32_t dv_idx = blockIdx.y * 32 + lane;
if (n >= B * H || dv_idx >= Dv) return;
const uint32_t b_idx = n / H;
const uint32_t h_idx = n % H;
constexpr int PER = Dk / 32;
#define ROW(reg, i) \\
  __builtin_bit_cast(float, __builtin_amdgcn_readlane(reg[(i) % PER], (i) / PER))

float state[Dk];
{
  const float* in = state_in + (size_t(n) * Dv + dv_idx) * Dk;
#pragma unroll
  for (int i = 0; i < Dk; ++i) state[i] = in[i];
}
const size_t row = size_t(b_idx) * T * H + h_idx;
auto q_ = q + row * Dk + lane * PER;
auto k_ = k + row * M * Dk + lane * PER;
auto v_ = v + row * M * Dv + dv_idx;
auto g_ = g + row;
auto beta_ = beta + row * M;
auto y_ = y + row * Dv + dv_idx;

for (int t = 0; t < T; ++t) {
  int kc[M][PER], qc[PER];
  float value[M], rate[M];
#pragma unroll
  for (int j = 0; j < PER; ++j) qc[j] = __builtin_bit_cast(int, q_[j]);
#pragma unroll
  for (int m = 0; m < M; ++m) {
#pragma unroll
    for (int j = 0; j < PER; ++j) kc[m][j] = __builtin_bit_cast(int, k_[m * Dk + j]);
    value[m] = static_cast<float>(v_[m * Dv]);
    rate[m] = beta_[m];
  }
  const float gate = g_[0];
#pragma unroll
  for (int i = 0; i < Dk; ++i) state[i] *= gate;
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float p[32];
#pragma unroll
    for (int i = 0; i < Dk; ++i) {
      if (i < 32) p[i] = 0.0f;
      p[i % 32] += state[i] * ROW(kc[m], i);
    }
#pragma unroll
    for (int w = 16; w > 0; w >>= 1) {
#pragma unroll
      for (int i = 0; i < w; ++i) p[i] += p[i + w];
    }
    const float delta = rate[m] * (value[m] - p[0]);
#pragma unroll
    for (int i = 0; i < Dk; ++i) state[i] += delta * ROW(kc[m], i);
  }
  float p[32];
#pragma unroll
  for (int i = 0; i < Dk; ++i) {
    if (i < 32) p[i] = 0.0f;
    p[i % 32] += state[i] * ROW(qc, i);
  }
#pragma unroll
  for (int w = 16; w > 0; w >>= 1) {
#pragma unroll
    for (int i = 0; i < w; ++i) p[i] += p[i + w];
  }
  y_[0] = p[0];
  q_ += H * Dk;
  k_ += H * M * Dk;
  v_ += H * M * Dv;
  g_ += H;
  beta_ += H * M;
  y_ += H * Dv;
}
{
  float* out = state_out + (size_t(n) * Dv + dv_idx) * Dk;
#pragma unroll
  for (int i = 0; i < Dk; ++i) out[i] = state[i];
}
#undef ROW
"""

_GDP = None


def gdp_fits(head_k: int, head_v: int) -> bool:
    # A lane keeps Dk state values in registers; a wave covers 32 value rows.
    return head_k % 32 == 0 and head_k <= 128 and head_v % 32 == 0


def gdp(q, k, v, g, beta, state):
    """The recurrence on normalized float32 q [B, T, H, Dk] and k [B, T, H, M,
    Dk], with v [B, T, H, M, Dv], gates g [B, T, H] and beta [B, T, H, M].
    Returns (y [B, T, H, Dv] float32, state [B, H, Dv, Dk] float32)."""
    global _GDP
    if _GDP is None:
        _GDP = mx.fast.cuda_kernel(
            name="ml5_gdp_rows",
            input_names=["q", "k", "v", "g", "beta", "state_in"],
            output_names=["y", "state_out"],
            source=_GDP_SOURCE,
        )
    b, t, h, dk = q.shape
    m, dv = k.shape[3], v.shape[-1]
    if state is None:
        state = mx.zeros((b, h, dv, dk), mx.float32)
    return _GDP(
        inputs=[q, k, v, g, beta, state],
        template=[("B", b), ("T", t), ("H", h), ("M", m), ("Dk", dk), ("Dv", dv)],
        grid=(32, dv // 32, b * h),
        threadgroup=(32, 1, 1),
        output_shapes=[(b, t, h, dv), (b, h, dv, dk)],
        output_dtypes=[mx.float32, mx.float32],
    )


# MXFP4 codes as WMMA operands: an e2m1 value doubled is a small integer
# (0, 1, 2, 3, 4, 6, 8, 12), exact in bf16, so a group of 32 inputs sums
# against the codes and takes its power-of-two scale (E8M0, halved) once.
# One byte permute looks up four magnitudes; the sign goes to bit 15.
_FP4_HEADER = """
__device__ __forceinline__ v16s fn_fp4(const unsigned* p) {
  union { v16s f; unsigned u[8]; } c;
#pragma unroll
  for (int word = 0; word < 2; ++word) {
    const unsigned x = p[word];
    const unsigned lo = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, x & 0x07070707u);
    const unsigned hi = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, (x >> 4) & 0x07070707u);
    const unsigned slo = x & 0x08080808u, shi = (x >> 4) & 0x08080808u;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      const float a = (float)((lo >> (8 * d)) & 0xffu);
      const float b = (float)((hi >> (8 * d)) & 0xffu);
      const unsigned pair = __builtin_amdgcn_perm(
          __builtin_bit_cast(unsigned, b), __builtin_bit_cast(unsigned, a), 0x07060302u);
      c.u[4 * word + d] = pair | (((slo >> (8 * d + 3)) & 1u) << 15) |
                          (((shi >> (8 * d + 3)) & 1u) << 31);
    }
  }
  return c.f;
}
// An E8M0 exponent as a float scale, halved for the doubled codes.
__device__ __forceinline__ float fn_e8m0_half(unsigned e) {
  const unsigned bits = e == 0 ? 0x00400000u : (e == 255 ? 0x7fc00000u : e << 23);
  return __builtin_bit_cast(float, bits) * 0.5f;
}
"""

# Up to 16 * TILES routes of one expert per workgroup, staged 64 inputs at a
# time in LDS; each of the eight waves decodes its 16 bank rows once a step
# and runs them over every 16-route tile. ACT applies the clamped squared
# ReLU with the host's roundings: product, clamp and square each round.
_EXPERTS_FP4 = r"""
constexpr int STAGES = K / 64, GROUPS = K / 32, PAD = 72, ROWS = TILES * 16;
__shared__ __attribute__((aligned(16))) unsigned short panel[ROWS * PAD];
const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
const int sub = lane & 15, half = lane >> 4;
const int e = blockIdx.z;
const int begin = offsets[e], end = offsets[e + 1];
const int r0 = begin + blockIdx.x * ROWS;
if (r0 >= end) return;
const int live = end - r0 < ROWS ? end - r0 : ROWS;
const int frags = (live + 15) / 16;
const int base = blockIdx.y * 128 + wave * 16;
const int mine = base + sub;
const unsigned* wp = w + ((size_t(e) * (N / 16) + mine / 16) * (K / 16)) * 32 + (mine % 16) * 2;
int rid[ROWS / 32];
#pragma unroll
for (int j = 0; j < ROWS / 32; ++j) {
  const int row = (t + 256 * j) >> 3;
  const int at = r0 + (row < live ? row : live - 1);
  rid[j] = GATHER ? (int)src[at] : at;
}
v8f acc[TILES];
#pragma unroll
for (int f = 0; f < TILES; ++f) acc[f] = (v8f){};

for (int g = 0; g < STAGES; ++g) {
  __syncthreads();
#pragma unroll
  for (int j = 0; j < ROWS / 32; ++j) {
    const int v = t + 256 * j, row = v >> 3, col = (v & 7) * 8;
    v4u raw = (v4u){};
    if (row < live) raw = *reinterpret_cast<const v4u_any*>(x + size_t(rid[j]) * K + g * 64 + col);
    *reinterpret_cast<v4u*>(panel + row * PAD + col) = raw;
  }
  v16s codes[4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) codes[ks] = fn_fp4(wp + (g * 4 + ks) * 32);
  float scale[2][8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r = base + 2 * i + half;
    const unsigned char* sp = sb + ((size_t(e) * (N / 16) + r / 16) * GROUPS + 2 * g) * 16 + r % 16;
    scale[0][i] = fn_e8m0_half(sp[0]);
    scale[1][i] = fn_e8m0_half(sp[16]);
  }
  __syncthreads();
#pragma unroll
  for (int f = 0; f < TILES; ++f) {
    if (f >= frags) break;
    const unsigned short* ap = panel + (f * 16 + sub) * PAD;
    v8f p[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      p[h] = (v8f){};
#pragma unroll
      for (int ks = 2 * h; ks < 2 * h + 2; ++ks) {
        union { v16s f; v4u u[2]; } a;
        a.u[0] = *reinterpret_cast<const v4u*>(ap + ks * 16);
        a.u[1] = *reinterpret_cast<const v4u*>(ap + ks * 16 + 8);
        p[h] = fn_wmma(codes[ks], a.f, p[h]);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
      acc[f][i] = __builtin_fmaf(scale[0][i], p[0][i], __builtin_fmaf(scale[1][i], p[1][i], acc[f][i]));
  }
}
#pragma unroll
for (int f = 0; f < TILES; ++f) {
  const int row = f * 16 + sub;
  if (row >= live) break;
  unsigned short* out = reinterpret_cast<unsigned short*>(y) + size_t(r0 + row) * N;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float v = acc[f][i];
    if (ACT) {
      const float z = fn_float(fn_bf16(v));
      const float c = fn_float(fn_bf16(CLAMP * tanhf(z / CLAMP)));
      const float r = c > 0.0f ? c : 0.0f;
      v = r * r;
    }
    out[base + 2 * i + half] = (unsigned short)fn_bf16(v);
  }
}
"""

_FP4_KERNELS: dict = {}


def fp4_fits(bank: tuple, inputs: int) -> bool:
    weight, scales, quant = bank
    return (
        quant is not None
        and quant.get("mode") == "mxfp4"
        and quant.get("group_size") == 32
        and scales is not None
        and scales.dtype == mx.uint8
        and weight.dtype == mx.uint32
        and inputs % 64 == 0
        and weight.shape[1] % 128 == 0
    )


def fp4_bank(bank: tuple) -> tuple[mx.array, mx.array]:
    """(codes [E, N / 16, K / 16, 16, 2], scales [E, N / 16, K / 32, 16]) in
    the order a wave reads them."""
    weight, scales, _ = bank
    count, width, words = weight.shape
    inputs = words * 8
    codes = weight.reshape(count, width // 16, 16, inputs // 16, 2)
    scales = scales.reshape(count, width // 16, 16, inputs // 32)
    return (
        mx.contiguous(codes.transpose(0, 1, 3, 2, 4)),
        mx.contiguous(scales.transpose(0, 1, 3, 2)),
    )


def fp4_experts(
    x: mx.array,
    bank: tuple[mx.array, mx.array],
    offsets: mx.array,
    src: mx.array | None,
    act: float | None,
    tiles: int = 8,
) -> mx.array:
    """Rows of ``x`` [n, K] bf16 through each route's expert: [routes, N].

    Routes are sorted by expert and ``offsets`` [experts + 1] bounds each
    expert's routes; route r reads row ``src[r]`` of ``x`` (row r without
    ``src``). ``act`` is the clamp of the squared ReLU applied after.
    """
    codes, scales = bank
    count, width, inputs = codes.shape[0], codes.shape[1] * 16, codes.shape[2] * 16
    key = (act, tiles)
    kernel = _FP4_KERNELS.get(key)
    if kernel is None:
        source = _EXPERTS_FP4.replace("CLAMP", f"{float(act or 1.0)!r}f")
        kernel = _FP4_KERNELS[key] = mx.fast.cuda_kernel(
            name=f"ml5_experts_fp4_{int(act is not None)}",
            input_names=["x", "w", "sb", "offsets", "src"],
            output_names=["y"],
            source=source,
            header=_HEADER + _FP4_HEADER,
            shared_memory=16 * tiles * 72 * 2,
        )
    routes = x.shape[0] if src is None else src.shape[0]
    rows = 16 * tiles
    span = int(mx.max(offsets[1:] - offsets[:-1]).item())
    panels = max(1, min((span + rows - 1) // rows, (routes + rows - 1) // rows))
    return kernel(
        inputs=[x, codes, scales, offsets, offsets if src is None else src],
        template=[
            ("K", inputs),
            ("N", width),
            ("ACT", int(act is not None)),
            ("GATHER", int(src is not None)),
            ("TILES", tiles),
        ],
        grid=(panels * 256, width // 128, count),
        threadgroup=(256, 1, 1),
        output_shapes=[(routes, width)],
        output_dtypes=[x.dtype],
    )[0]


# Indexer scores of a step of query rows: each key's head dots (bf16, as the
# host's matmul gives them) through ReLU, weighted by the row's head weights
# and summed in float32, masked past the row's position, and rounded to bf16,
# the type the host selects its top-k from. A thread takes 8 keys of a row.
_INDEX_SCORES = """
const int R = dots_shape[2], T = dots_shape[3];
const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
const int groups = (T + 7) / 8;
const int r = int(i / groups), t0 = int(i % groups) * 8;
if (r >= R) return;
const int last = first[0] + r;
float acc[8] = {};
#pragma unroll
for (int h = 0; h < HEADS; ++h) {
  const float weight = w[r * HEADS + h];
  const hip_bfloat16* d = dots + (size_t(h) * R + r) * T + t0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (t0 + j < T) {
      const float v = static_cast<float>(d[j]);
      acc[j] += (v > 0.0f ? v : 0.0f) * weight;
    }
  }
}
hip_bfloat16* out = scores + size_t(r) * T + t0;
#pragma unroll
for (int j = 0; j < 8; ++j) {
  if (t0 + j < T) out[j] = hip_bfloat16(t0 + j <= last ? acc[j] : -__builtin_inff());
}
"""

_INDEX = None


def index_scores(dots: mx.array, weights: mx.array, first: int) -> mx.array:
    """bf16 scores [R, T] from head dots [1, H, R, T] bf16 and float32 head
    weights [1, R, H]; row r sees keys up to ``first + r``."""
    global _INDEX
    if _INDEX is None:
        _INDEX = mx.fast.cuda_kernel(
            name="ml5_index_scores",
            input_names=["dots", "w", "first"],
            output_names=["scores"],
            source=_INDEX_SCORES,
        )
    _, heads, rows, total = dots.shape
    threads = rows * ((total + 7) // 8)
    return _INDEX(
        inputs=[dots, mx.contiguous(weights), mx.array([first], mx.int32)],
        template=[("HEADS", heads)],
        grid=(-(-threads // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, total)],
        output_dtypes=[mx.bfloat16],
    )[0]


# Attention of one query row over its top-k keys: the row's H = 16 heads fill
# the 16 columns of a tile, so the single KV head's keys are read once for all
# of them. Two waves split the head dimension and add their score slices in
# LDS. As the host: scores from a bf16 product, a float32 softmax rounded to
# bf16 weights, then the value product; the first pass finds each row's
# maximum and sum, the second stages 16 value rows at a time in LDS. A key
# counts only up to the row's position, as the host masks the top-k.
#
# q [H, R, D], k [T, D], v [T, D] bf16; sel [R, TOPK] int32; first int32 [1]:
# the position of row 0. out [R, H, D] bf16.
_SPARSE = r"""
constexpr int NT = D / 16, NW = 2, SL = NT / NW;
__shared__ float ps[NW][32][8];
__shared__ __attribute__((aligned(16))) unsigned short vs[16 * D];
const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
const int sub = lane & 15, half = lane >> 4;
const int R = q_shape[1];
const int row = blockIdx.x;
if (row >= R) return;
const int seen = first[0] + row;
const int* picks = sel + size_t(row) * TOPK;
const int ks0 = wave * SL;
v16s qr[SL];
const hip_bfloat16* qh = q + (size_t(sub) * R + row) * D;
#pragma unroll
for (int n = 0; n < SL; ++n) qr[n] = fn_load16(qh + (ks0 + n) * 16);

// The scores of keys b0..b0+15 for this lane's head, as the host forms them:
// a bf16 product, scaled, -inf past the row's position.
auto scores = [&](int b0, float* sc) {
  const int key = picks[b0 + sub];
  const hip_bfloat16* kp = k + size_t(key) * D;
  v8f s = (v8f){};
#pragma unroll
  for (int n = 0; n < SL; ++n) s = fn_wmma(fn_load16(kp + (ks0 + n) * 16), qr[n], s);
#pragma unroll
  for (int i = 0; i < 8; ++i) ps[wave][lane][i] = s[i];
  __syncthreads();
  s = (v8f){};
#pragma unroll
  for (int w = 0; w < NW; ++w)
#pragma unroll
    for (int i = 0; i < 8; ++i) s[i] += ps[w][lane][i];
  __syncthreads();
  // Element i is key 2 i + half of this lane's head: take the other half's.
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float other = __shfl_xor(s[i], 16);
    sc[2 * i] = half ? other : s[i];
    sc[2 * i + 1] = half ? s[i] : other;
  }
  const int mine = key <= seen;
#pragma unroll
  for (int e = 0; e < 16; ++e) {
    const bool valid = __builtin_amdgcn_readlane(mine, e);
    sc[e] = valid ? fn_round(sc[e]) * SCALE : -FN_INF;
  }
};

// Pass 1: the row's maximum and the sum of its exponentials.
float m = -FN_INF, l = 0.0f;
for (int b0 = 0; b0 < TOPK; b0 += 16) {
  float sc[16];
  scores(b0, sc);
  float tile_max = -FN_INF;
#pragma unroll
  for (int e = 0; e < 16; ++e) tile_max = fmaxf(tile_max, sc[e]);
  const float next = fmaxf(m, tile_max);
  float sum = 0.0f;
#pragma unroll
  for (int e = 0; e < 16; ++e) sum += sc[e] == -FN_INF ? 0.0f : expf(sc[e] - next);
  l = (m == -FN_INF ? 0.0f : l * expf(m - next)) + sum;
  m = next;
}
// Pass 2: weights normalized and rounded to bf16, then the value product.
const float inv = 1.0f / l;
v8f o[SL];
#pragma unroll
for (int n = 0; n < SL; ++n) o[n] = (v8f){};
for (int b0 = 0; b0 < TOPK; b0 += 16) {
#pragma unroll
  for (int j = 0; j < 16 * D / 8 / 64; ++j) {
    const int c = t + 64 * j, r = c / (D / 8), col = (c % (D / 8)) * 8;
    *reinterpret_cast<v4u*>(vs + r * D + col) =
        *reinterpret_cast<const v4u_any*>(v + size_t(picks[b0 + r]) * D + col);
  }
  float sc[16];
  scores(b0, sc);
  v16s pw;
#pragma unroll
  for (int e = 0; e < 16; ++e)
    pw[e] = (short)fn_bf16(sc[e] == -FN_INF ? 0.0f : expf(sc[e] - m) * inv);
#pragma unroll
  for (int n = 0; n < SL; ++n) {
    v16s vf;
#pragma unroll
    for (int e = 0; e < 16; ++e) vf[e] = (short)vs[e * D + (ks0 + n) * 16 + sub];
    o[n] = fn_wmma(pw, vf, o[n]);
  }
  __syncthreads();
}
#pragma unroll
for (int i = 0; i < 8; ++i) {
  const int head = 2 * i + half;
  hip_bfloat16* y = out + (size_t(row) * 16 + head) * D + sub;
#pragma unroll
  for (int n = 0; n < SL; ++n) y[(ks0 + n) * 16] = hip_bfloat16(o[n][i]);
}
"""

_SPARSE_KERNELS: dict = {}


def sparse_fits(heads: int, head_dim: int, v_head_dim: int, top_k: int) -> bool:
    return heads == 16 and head_dim == v_head_dim and head_dim % 32 == 0 and top_k % 16 == 0


def sparse_attention(
    q: mx.array, keys: mx.array, values: mx.array, top: mx.array, first: int, scale: float
) -> mx.array:
    """q [1, 16, R, D] over keys and values [1, 1, T, D] at ``top`` [1, R, K]:
    [1, 16, R, D], row r seeing keys up to ``first + r``."""
    _, heads, rows, dim = q.shape
    top_k = top.shape[-1]
    key = (dim, top_k, scale)
    kernel = _SPARSE_KERNELS.get(key)
    if kernel is None:
        kernel = _SPARSE_KERNELS[key] = mx.fast.cuda_kernel(
            name="ml5_sparse_attention",
            input_names=["q", "k", "v", "sel", "first"],
            output_names=["out"],
            source=_SPARSE.replace("SCALE", f"{float(scale)!r}f"),
            header=_HEADER,
            shared_memory=2 * 32 * 8 * 4 + 16 * dim * 2,
        )
    out = kernel(
        inputs=[
            mx.contiguous(q[0]),
            mx.contiguous(keys[0, 0]),
            mx.contiguous(values[0, 0]),
            mx.contiguous(top[0]),
            mx.array([first], mx.int32),
        ],
        template=[("D", dim), ("TOPK", top_k)],
        grid=(rows * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(rows, heads, dim)],
        output_dtypes=[q.dtype],
    )[0]
    return out.transpose(1, 0, 2)[None]


# Top-k of a row of bf16 scores by radix select: the scores map to 16-bit keys
# in score order and four passes of 4-bit digits find the k-th largest key,
# counting in registers (bf16 scores crowd a few exponents, which serialized
# shared-memory histogram atomics); one pass writes every index above it and
# the first ties up to k, in index order. One 256-thread group a row.
_TOPK = r"""
constexpr int THREADS = 256, WAVES = THREADS / 32;
__shared__ int counts[WAVES][16];
__shared__ int wave_gt[WAVES], wave_eq[WAVES];
__shared__ int chosen[2];
const int t = threadIdx.x, lane = t & 31, wave = t >> 5, row = blockIdx.x;
const int T = scores_shape[1];
const unsigned short* s = reinterpret_cast<const unsigned short*>(scores) + size_t(row) * T;
auto key = [](unsigned short u) -> unsigned {
  return (u & 0x8000u) ? (~u & 0xffffu) : (u | 0x8000u);
};
// Four digits of four bits, high to low: each thread counts its keys that
// share the digits chosen so far in registers, the group adds the counts,
// and the digit holding the k-th largest key is kept.
unsigned prefix = 0;
int above = 0;
#pragma unroll
for (int shift = 12; shift >= 0; shift -= 4) {
  int c[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) c[j] = 0;
  for (int i = t; i < T; i += THREADS) {
    const unsigned k = key(s[i]);
    if ((k >> (shift + 4)) == (prefix >> (shift + 4))) {
      const unsigned digit = (k >> shift) & 15u;
#pragma unroll
      for (int j = 0; j < 16; ++j) c[j] += digit == (unsigned)j;
    }
  }
#pragma unroll
  for (int j = 0; j < 16; ++j) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) c[j] += __shfl_xor(c[j], o);
  }
  if (lane < 16) {
    int mine = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) mine = lane == j ? c[j] : mine;
    counts[wave][lane] = mine;
  }
  __syncthreads();
  if (t == 0) {
    int d = 15, got = above;
    for (; d > 0; --d) {
      int total = 0;
      for (int w = 0; w < WAVES; ++w) total += counts[w][d];
      if (got + total >= K) break;
      got += total;
    }
    chosen[0] = d;
    chosen[1] = got;
  }
  __syncthreads();
  prefix |= (unsigned)chosen[0] << shift;
  above = chosen[1];
  __syncthreads();
}
const unsigned threshold = prefix;
const int ties_needed = K - above;
// Tiles of 256 keys in order: each kept key's place is the kept keys before
// it, from wave ballots and the waves before; ties are kept first come.
int* out = picks + size_t(row) * K;
const unsigned below = (1u << lane) - 1u;
int gt_done = 0, eq_done = 0;
for (int base = 0; base < T; base += THREADS) {
  const int i = base + t;
  const unsigned k = i < T ? key(s[i]) : 0u;
  const bool gt = i < T && k > threshold, eq = i < T && k == threshold;
  const unsigned bgt = __builtin_amdgcn_ballot_w32(gt), beq = __builtin_amdgcn_ballot_w32(eq);
  if (lane == 0) {
    wave_gt[wave] = __builtin_popcount(bgt);
    wave_eq[wave] = __builtin_popcount(beq);
  }
  __syncthreads();
  int gt_before = gt_done, eq_before = eq_done, gt_tile = 0, eq_tile = 0;
#pragma unroll
  for (int w = 0; w < WAVES; ++w) {
    if (w < wave) {
      gt_before += wave_gt[w];
      eq_before += wave_eq[w];
    }
    gt_tile += wave_gt[w];
    eq_tile += wave_eq[w];
  }
  gt_before += __builtin_popcount(bgt & below);
  eq_before += __builtin_popcount(beq & below);
  const int ties_before = eq_before < ties_needed ? eq_before : ties_needed;
  if (gt) out[gt_before + ties_before] = i;
  if (eq && eq_before < ties_needed) out[gt_before + eq_before] = i;
  gt_done += gt_tile;
  eq_done += eq_tile;
  __syncthreads();
}
"""

_TOPK_KERNELS: dict = {}


def top_k(scores: mx.array, k: int) -> mx.array:
    """Indices [R, k] int32 of each row's k largest bf16 scores [R, T], in
    index order; among equal scores at the cut, the first ones."""
    kernel = _TOPK_KERNELS.get(k)
    if kernel is None:
        kernel = _TOPK_KERNELS[k] = mx.fast.cuda_kernel(
            name="ml5_top_k",
            input_names=["scores"],
            output_names=["picks"],
            source=_TOPK,
        )
    rows = scores.shape[0]
    return kernel(
        inputs=[scores],
        template=[("K", k)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, k)],
        output_dtypes=[mx.int32],
    )[0]


# The residual streams read into one block input and written back, one pass
# each, with the host's roundings: the read gates round to bf16, the mix adds
# the streams in float32 and rounds, and the RMS norm scales in float32; the
# write keeps each stream's retention and adds the gated update in float32.
# The header keeps products and sums apart, as the ops round them.
_WIDE_READ = r"""
constexpr int PER = HIDDEN / 256;
__shared__ float part[8];
const int t = threadIdx.x, row = blockIdx.x;
const hip_bfloat16* s = streams + size_t(row) * S * HIDDEN;
float f[S];
#pragma unroll
for (int j = 0; j < S; ++j) f[j] = static_cast<float>(hip_bfloat16(1.0f / (1.0f + expf(-logit[j]))));
float mix[PER];
float sq = 0.0f;
#pragma unroll
for (int e = 0; e < PER; ++e) {
  const int d = t + 256 * e;
  float acc = static_cast<float>(s[d]) * f[0];
#pragma unroll
  for (int j = 1; j < S; ++j) acc += static_cast<float>(s[j * HIDDEN + d]) * f[j];
  mix[e] = static_cast<float>(hip_bfloat16(acc));
  sq += mix[e] * mix[e];
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor(sq, o);
if ((t & 31) == 0) part[t >> 5] = sq;
__syncthreads();
float total = 0.0f;
#pragma unroll
for (int w = 0; w < 8; ++w) total += part[w];
const float inv = rsqrtf(total / HIDDEN + eps[0]);
hip_bfloat16* o = out + size_t(row) * HIDDEN;
#pragma unroll
for (int e = 0; e < PER; ++e) {
  const int d = t + 256 * e;
  // As MLX's RMS norm: the normalized value rounds before the weight product.
  o[d] = hip_bfloat16(static_cast<float>(weight[d]) * fn_round(mix[e] * inv));
}
"""

_WIDE_WRITE = r"""
const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
const size_t rows = streams_shape[1];
const size_t row = i / HIDDEN, d = i % HIDDEN;
if (row >= rows) return;
const float u = static_cast<float>(update[row * HIDDEN + d]);
#pragma unroll
for (int j = 0; j < S; ++j) {
  const size_t at = (row * S + j) * HIDDEN + d;
  const float v = static_cast<float>(streams[at]) * retention[j] + u * write[j];
  out[at] = hip_bfloat16(v);
}
"""

_WIDE: dict = {}


def wide_fits(hidden: int, dtype: mx.Dtype) -> bool:
    return dtype == mx.bfloat16 and hidden % 256 == 0


def wide_read(streams: mx.array, logit: mx.array, weight: mx.array, eps: float) -> mx.array:
    """The streams [1, L, S, H] mixed by their read gates and RMS normalized."""
    if "read" not in _WIDE:
        _WIDE["read"] = mx.fast.cuda_kernel(
            name="ml5_wide_read",
            input_names=["streams", "logit", "weight", "eps"],
            output_names=["out"],
            source=_WIDE_READ,
            header=_HEADER,
        )
    _, rows, count, hidden = streams.shape
    return _WIDE["read"](
        inputs=[streams, logit.astype(mx.float32), weight, mx.array([eps], mx.float32)],
        template=[("S", count), ("HIDDEN", hidden)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, rows, hidden)],
        output_dtypes=[streams.dtype],
    )[0]


def wide_write(streams: mx.array, update: mx.array, gates: tuple) -> mx.array:
    """Every stream kept by its retention plus the update times its write gate."""
    if "write" not in _WIDE:
        _WIDE["write"] = mx.fast.cuda_kernel(
            name="ml5_wide_write",
            input_names=["streams", "update", "write", "retention"],
            output_names=["out"],
            source=_WIDE_WRITE,
            header=_HEADER,
        )
    write, retention = gates
    _, rows, count, hidden = streams.shape
    threads = rows * hidden
    return _WIDE["write"](
        inputs=[streams, update, write, retention],
        template=[("S", count), ("HIDDEN", hidden)],
        grid=(-(-threads // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[streams.shape],
        output_dtypes=[streams.dtype],
    )[0]


# The GDP causal conv and SiLU, as MLX rounds them: the four taps summed in
# float32 and rounded, the sigmoid rounded, their product rounded. Input row
# t + j of the conv is window row t + j for t + j < 3 and projection row
# t + j - 3 after; the projection is read in place, C of its W columns.
_GDP_CONV = r"""
const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
const int L = proj_shape[1];
const size_t row = i / C;
const int c = int(i % C);
if (row >= size_t(L)) return;
float acc = 0.0f;
#pragma unroll
for (int j = 0; j < TAPS; ++j) {
  const int at = int(row) + j;
  const float x = at < TAPS - 1
      ? static_cast<float>(window[size_t(at) * C + c])
      : static_cast<float>(proj[size_t(at - (TAPS - 1)) * W + c]);
  acc += x * static_cast<float>(weight[size_t(c) * TAPS + j]);
}
const float y = fn_round(acc);
const float sig = fn_round(1.0f / (1.0f + expf(-y)));
out[row * C + c] = hip_bfloat16(y * sig);
"""

# q and k heads of the conv output as unit rows in float32, q also scaled by
# Dk^-0.5: one wave per head vector of Dk values.
_GDP_NORM = r"""
constexpr int PER = DK / 32;
const int lane = threadIdx.x & 31;
const size_t vec = size_t(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x >> 5);
const int L = act_shape[1];
const size_t total = size_t(L) * (QH + KH);
if (vec >= total) return;
const size_t row = vec / (QH + KH);
const int h = int(vec % (QH + KH));
const hip_bfloat16* src = act + row * C + size_t(h) * DK + lane * PER;
float v[PER], ss = 0.0f;
#pragma unroll
for (int e = 0; e < PER; ++e) {
  v[e] = static_cast<float>(src[e]);
  ss += v[e] * v[e];
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor(ss, o);
const float inv = rsqrtf(ss + 1e-6f);
if (h < QH) {
  float* dst = q + (row * QH + h) * DK + lane * PER;
#pragma unroll
  for (int e = 0; e < PER; ++e) dst[e] = v[e] * inv * QSCALE;
} else {
  float* dst = k + (row * KH + (h - QH)) * DK + lane * PER;
#pragma unroll
  for (int e = 0; e < PER; ++e) dst[e] = v[e] * inv;
}
"""

_GDP_PRE: dict = {}


def gdp_conv(proj: mx.array, window: mx.array, weight: mx.array, channels: int) -> mx.array:
    """SiLU of the causal conv over [window; proj[..., :channels]]: [1, L, channels]."""
    if "conv" not in _GDP_PRE:
        _GDP_PRE["conv"] = mx.fast.cuda_kernel(
            name="ml5_gdp_conv",
            input_names=["proj", "window", "weight"],
            output_names=["out"],
            source=_GDP_CONV,
            header=_HEADER,
        )
    _, rows, width = proj.shape
    taps = weight.shape[1]
    threads = rows * channels
    return _GDP_PRE["conv"](
        inputs=[proj, window, weight],
        template=[("C", channels), ("W", width), ("TAPS", taps)],
        grid=(-(-threads // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, rows, channels)],
        output_dtypes=[proj.dtype],
    )[0]


def gdp_norm(act: mx.array, q_heads: int, k_heads: int, head_k: int) -> tuple[mx.array, mx.array]:
    """Unit q [1, L, q_heads, Dk] (scaled) and k [1, L, k_heads, Dk] in float32
    from the first (q_heads + k_heads) * Dk columns of the conv output."""
    key = (q_heads, k_heads, head_k)
    if key not in _GDP_PRE:
        _GDP_PRE[key] = mx.fast.cuda_kernel(
            name="ml5_gdp_norm",
            input_names=["act"],
            output_names=["q", "k"],
            source=_GDP_NORM.replace("QSCALE", f"{float(head_k) ** -0.5!r}f"),
        )
    _, rows, channels = act.shape
    vectors = rows * (q_heads + k_heads)
    return _GDP_PRE[key](
        inputs=[act],
        template=[("QH", q_heads), ("KH", k_heads), ("DK", head_k), ("C", channels)],
        grid=(-(-vectors // 8) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, rows, q_heads, head_k), (1, rows, k_heads, head_k)],
        output_dtypes=[mx.float32, mx.float32],
    )


# The tanh-clamped squared ReLU as the ops round it: the clamp in float32,
# rounded, then the square of its positive part, rounded.
_RELU2 = r"""
const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
if (i >= size_t(x_shape[0]) * x_shape[1] * x_shape[2]) return;
const float c = fn_round(CLAMP * tanhf(static_cast<float>(x[i]) / CLAMP));
const float r = c > 0.0f ? c : 0.0f;
out[i] = hip_bfloat16(r * r);
"""

_RELU2_KERNELS: dict = {}


def clamped_relu2(x: mx.array, clamp: float) -> mx.array:
    """The squared ReLU of ``clamp * tanh(x / clamp)`` of a [1, L, N] bf16 array."""
    kernel = _RELU2_KERNELS.get(clamp)
    if kernel is None:
        kernel = _RELU2_KERNELS[clamp] = mx.fast.cuda_kernel(
            name="ml5_clamped_relu2",
            input_names=["x"],
            output_names=["out"],
            source=_RELU2.replace("CLAMP", f"{float(clamp)!r}f"),
            header=_HEADER,
        )
    return kernel(
        inputs=[x],
        grid=(-(-x.size // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]
