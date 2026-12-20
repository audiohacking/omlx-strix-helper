# SPDX-License-Identifier: Apache-2.0
"""GPU kernels for Mistral 5 NemoChonk stages (HIP through mx.fast.cuda_kernel).

A stage takes a kernel only after it reproduces the plain-ops reference.
"""

from __future__ import annotations

import mlx.core as mx

from ..qwen4_exp.hip import available

__all__ = ["available", "gdp", "gdp_fits"]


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
