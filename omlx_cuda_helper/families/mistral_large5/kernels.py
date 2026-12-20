# SPDX-License-Identifier: Apache-2.0
"""GPU kernels for Mistral 5 NemoChonk stages (HIP through mx.fast.cuda_kernel).

A stage takes a kernel only after it reproduces the plain-ops reference.
"""

from __future__ import annotations

import mlx.core as mx

from ..qwen4_exp.hip import _HEADER, available
from ..qwen4_exp.kernels import expert_offsets

__all__ = ["available", "expert_offsets", "fp4_bank", "fp4_experts", "fp4_fits", "gdp", "gdp_fits", "index_scores"]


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
    tiles: int = 4,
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
