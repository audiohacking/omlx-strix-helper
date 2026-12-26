# oMLX Strix/AMD Helper

<img width="887" height="395" alt="omlxstrix" src="https://github.com/user-attachments/assets/5315dd92-b5ca-4dd1-a921-001e36028cbd" />


A prefill accelerator for AMD Strix Halo that pairs with oMLX as a CUDA helper.

oMLX can hand the front of a long prompt to a second machine while the Mac keeps decode, the KV cache, and the API. The oMLX 0.8.0 release does this with a DGX Spark or RTX A6000 GPUs. This helper puts a Strix Halo (Radeon 8060S, gfx1151) in the same seat. It speaks the same discovery, pairing, control, and data protocol, so the oMLX Cluster tab works with it as is.

Status: alpha. Qwen3.8 27B, Qwen3.8 Flash-Next, Qwen4-35B-A3B, Inkling 2 and Mistral 5 NemoChonk have optimized kernels on the Radeon; the other families run on portable ops.

## Results

Prefill tok/s on a 64K-token prompt with an M3 Ultra (512 GB), oQ4e checkpoints. Decode always stays on the Mac.

| Model | M3 Ultra alone | + Strix Halo | + DGX Spark | + 2x RTX A6000 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.8 27B | 404 | 831 | 1,062* | 1,879* |
| Qwen3.8 Flash-Next | 1,376 | 2,187 | 2,715* | 3,928* |
| Inkling 2 Mini | 1,433 | 2,541 | — | — |
| Qwen4-35B-A3B | 2,768 | 4,357 | — | — |
| Mistral 5 NemoChonk Nano | 1,137 | 2,047 | — | — |

* The DGX Spark and RTX A6000 figures are from the [oMLX 0.8.0 release notes](https://github.com/jundot/omlx/releases/tag/v0.8.0)
* The Strix Halo figures are over Thunderbolt

M3 Ultra with one Strix Halo, 64 generated tokens, MTP on:

| Model | Prompt | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: | ---: |
| Qwen3.8 27B | 1,024 | 312 | 71 |
| Qwen3.8 27B | 8,192 | 862 | 67 |
| Qwen3.8 27B | 32,768 | 938 | 163 |
| Qwen3.8 27B | 65,536 | 831 | 66 |
| Qwen3.8 Flash-Next | 65,536 | 2,187 | — |

Inkling 2 Mini on oMLX 0.8.4, 512 generated tokens (the [pi build](https://huggingface.co/audiohacking/Inkling-2-Mini-pi-oQ4e-mtp) runs at the same speed):

| Prompt | M3 Ultra alone | + Strix Halo | Time to first token | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 1,763 | 2,280 | 4.6 s → 3.6 s | 96 |
| 32,768 | 1,611 | 2,696 | 20.3 s → 12.2 s | 92 |
| 65,536 | 1,433 | 2,541 | 45.7 s → 25.8 s | 96 |

## Quick start

You need a Mac running oMLX and a Strix Halo on the same network, joined by a fast cable (see [The cable](#the-cable)). Hardware notes are in [DEMO.md](DEMO.md).

**1. On the Halo, start the helper.** The image is `ghcr.io/audiohacking/omlx-strix-helper` (linux/amd64, gfx1151). It contains everything the helper needs: the ROCm runtime, the MLX build, and the compiled kernels.

```bash
docker run -d --name omlx-helper --restart unless-stopped \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add render \
  --network host --ipc host \
  -v omlx-helper:/data \
  ghcr.io/audiohacking/omlx-strix-helper
docker logs -f omlx-helper
```

With rootless podman, pass the caller's groups instead, and let the container outlive the login that started it (`loginctl enable-linger`):

```bash
podman run -d --name omlx-helper --restart unless-stopped \
  --device=/dev/kfd --device=/dev/dri \
  --group-add keep-groups \
  --network host --ipc host \
  -v omlx-helper:/data \
  ghcr.io/audiohacking/omlx-strix-helper
```

Host networking lets the Cluster tab find the helper. The volume holds its identity, its pairings, the model files oMLX copies over, and the kernel cache. Arguments after the image name go to `serve`, for example `--name halo` for the name shown in the Cluster tab. After an hour without a prompt the helper unloads the model and frees its GPU memory; the next long prompt on the Mac loads it again (it runs on the Mac while the model loads). `--idle-timeout SECONDS` changes the hour, `0` keeps the model loaded. This needs the oMLX fork from 9658c121 on.

**2. On the Mac, run oMLX.** Use the [audiohacking/omlx-m3-ultra](https://github.com/audiohacking/omlx-m3-ultra) fork when the cable is Thunderbolt, and for Inkling 2 Mini; stock oMLX works over 10G for the other models.

```bash
git clone https://github.com/audiohacking/omlx-m3-ultra.git
cd omlx
make install
.venv/bin/omlx serve --host 0.0.0.0 --port 8000
```

**3. Pair.** In oMLX, open Cluster, Find devices, Pair the Halo, then Check. Check shows the cable in use: **80000 Mbit/s** on Thunderbolt, **10000 Mbit/s** on 10G.

<img width="1130" height="644" alt="image" src="https://github.com/user-attachments/assets/85a1424a-5e0e-4ff4-94d1-4e2dde91eb0e" />

**4. Turn the helper on for a model** in its settings (Prefill helper: the paired Halo). Both machines use the same checkpoint; oMLX copies the layers the Halo needs.

Qwen4-35B-A3B with the incoai DFlash2 draft, long prompts of real source code, 512 generated tokens, the Mac idle for 5
minutes before each run (sustained long prompts heat the M3 Ultra and slow it). The Halo takes 16 of 40 layers up to
256K tokens and 12 beyond that:

| Prompt | Halo layers | M3 Ultra alone | + Strix Halo | Time to first token | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 65,536 | 16 | 2,768 | 4,357 | 23.7 s → 15.0 s | 163 |
| 131,072 | 16 | 2,695 | 4,386 | 48.6 s → 29.9 s | 126 |
| 262,144 | 16 | 2,580 | 3,800 | 101.6 s → 69.0 s | 95 |
| 524,288 | 12 | 2,399 | 3,286 | 218.6 s → 159.6 s | 105 |

Mistral 5 NemoChonk Nano (`NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`, text only, needs the fork), Lightning MTP on,
long prompts of real source code, 512 generated tokens, the Mac idle for 5 minutes before each run. The Halo takes 20 of
40 layers:

| Prompt | M3 Ultra alone | + Strix Halo | Time to first token | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 65,536 | 1,137 | 2,047 | 57.5 s → 32.0 s | 77 |
| 131,072 | 985 | 1,759 | 133.0 s → 74.4 s | 66 |

Qwen4-35B-A3B oQ4h (oQh version 1: routed experts in 4- and 5-bit codes, groups of 128, Hadamard-rotated
inputs), DFlash2 draft, 12 of 40 layers on the Halo, 512 generated tokens, the Mac idle for 5 minutes before each run:

| Prompt | M3 Ultra alone | + Strix Halo | Time to first token | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 2,827 | 2,821 | 2.9 s → 2.9 s | 145 |
| 32,768 | 2,782 | 3,645 | 11.8 s → 9.0 s | 126 |
| 65,536 | 2,748 | 3,831 | 23.8 s → 17.1 s | 132 |

## Recommended settings

`Qwen3.8-27B-oQ4e`:

- Prefill helper: the paired Halo, layer count on Auto.
- MTP on, VLM MTP off.
- Native bf16 KV. Float16 activations, TurboQuant, affine KV, and INT8 activation prefill off.
- ANE prefill on: sequence 2048, fraction 0.53, dual ANE, GDN fraction 0.5, GDN layers capped at 48, tail padding from 512 tokens. ANE and the helper work independently.
- Speculative prefill and DFlash off.

`Qwen3.8-Flash-Next-oQ4e-mtp`:

- Prefill helper: the paired Halo, layer count **20 or 21** of 48. Auto works too and lands close to that.
- MTP on. Other settings at their defaults.

`Qwen4-35B-A3B-oQ4e-mtp` (needs the fork for DFlash with the helper):

- Prefill helper: the paired Halo, layer count **16** of 40, best up to 256K tokens. From about 300K tokens 12 is
  faster (the Halo's share of the sparse attention grows faster with context than the Mac's).
- DFlash on with [incoai/Qwen4-35B-A3B-DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) (fine-tuned
  for long context), draft quantization 8-bit, MTP off (oMLX runs one speculative path). Trust remote code on. Other
  settings at their defaults. On the M3 Ultra, DFlash decodes faster than MTP at every length: explaining code,
  156 / 140 / 122 / 103 tok/s at 8K / 64K / 256K / 700K tokens (MTP 145 / 127 / 119 / 94, plain decode
  115 / 103 / 102 / 90); rewriting code from the context, 242 / 273 / 146 / 106 tok/s (MTP 230 / 251 / 144 / 106).

`NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` (needs the fork):

- Prefill helper: the paired Halo, layer count **20** of 40.
- MTP on (Lightning MTP, adaptive depth). Memory Saving: skip the vision encoder for text-only use. Other settings at
  their defaults.

`Inkling-2-Mini-pi-oQ4e-mtp` (needs the fork). For coding agents, use
[audiohacking/Inkling-2-Mini-pi-oQ4e-mtp](https://huggingface.co/audiohacking/Inkling-2-Mini-pi-oQ4e-mtp): Inkling 2
Mini with the [pi coding-agent adapter](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted) merged in, so it
solves tasks with fewer tool calls and tokens. oMLX cannot apply that adapter at runtime together with the helper; the
merged build runs on both machines at full speed. The full-precision merge for other engines is
[audiohacking/Inkling-2-Mini-pi](https://huggingface.co/audiohacking/Inkling-2-Mini-pi). The stock
`Inkling-2-Mini-oQ4e-mtp` takes the same settings.

- Prefill helper: the paired Halo, layer count **24** of 48. Auto works too and lands a little lower.
- MTP on. Other settings at their defaults.

## Models

The same families and contract versions as the CUDA helper.

| Family | `model_type` | On the Radeon |
| --- | --- | --- |
| Qwen3.8 27B | `qwen3_5` | Optimized kernels |
| Qwen3.8 Flash-Next | `qwen4_exp` | Optimized kernels |
| Qwen4-35B-A3B | `qwen4_moe` | Optimized kernels (shared with Flash-Next) |
| MiniMax M3 / M3.1 | `minimax_m3_vl` | Portable ops |
| GLM-5.3 Flash | `glm5_next` | Portable ops |
| DeepSeek V4.1 | `deepseek_v41` | Portable ops |
| Inkling 2 Small | `inkling2` | Optimized kernels |
| Inkling 2 Mini | `inkling2_loop` | Optimized kernels |
| Mistral 5 NemoChonk | `mistral_large5` | Optimized kernels (this helper only; needs the fork) |

Every family matches oMLX's recorded contract output on gfx1151. oQh checkpoints stay on the Mac, and checkpoints with 3-bit experts are not supported on the Halo yet. Inkling 2 Mini runs its middle layers three times per token; splitting it inside those repeats needs the [audiohacking/omlx-m3-ultra](https://github.com/audiohacking/omlx-m3-ultra) fork.

## The cable

**10 Gb, no patch.** A direct 10G cable, or both machines on a 10G switch. The port reports a media speed, so stock oMLX selects it. Use this when you have it.

**Thunderbolt or USB, with the patch.** The Mac puts that port in a bridge, which has a link-local address and no media speed, so stock oMLX stays on gigabit. The [audiohacking/omlx-m3-ultra](https://github.com/audiohacking/omlx-m3-ultra) fork ranks the bridge by the speed the Halo reports, 80 Gbit/s. If a 10G path is also up, leave the bridge down: while the bridge answers, the fork prefers it.

**1000 Mbit/s** in Check is the wrong cable. [DEMO.md](DEMO.md) has the diagram and the details.

## Updating

```bash
docker pull ghcr.io/audiohacking/omlx-strix-helper
docker rm -f omlx-helper
```

Then the same `docker run` as above. The volume keeps the pairing, the model files, and the kernel cache. Other commands run in the container, for example `docker exec omlx-helper omlx-strixworker --state-dir /data status`. oMLX expects helper 0.1.7 or newer.

## Troubleshooting

- **Prefill close to the Mac's own speed.** Check that the cable reads 10000 or 80000 Mbit/s in Check. A gigabit path, or a helper that dropped out, looks like this.
- **First prompt after an update is slower.** With the layer count on Auto, oMLX first re-measures both sides; later prompts settle.
- **Speed drops over long sessions.** Both machines lower their GPU clocks under sustained load. After ten minutes or more of continuous long prompts, the Mac's own prefill can run about a fifth slower until it has cooled for a few minutes; keep the Halo's BIOS power mode on Balanced. Compare speeds with both machines cool.
- **Per-chunk timing.** Run the helper with `-e STRIX_CHUNK_LOG=1` to log, for each chunk, how long the Halo waited for the Mac and how long it computed. A Halo that never waits is the slower side; a larger layer count then makes things slower, a smaller one faster.

---

## How it works

The Mac holds the weights, the cache, and generation. For prompts of 2,048 tokens and up, the Halo runs the first K layers (layer visits, for a model that repeats layers) of each prompt chunk and returns the hidden state plus the cache rows for those layers; the Mac runs the remaining layers. Both machines work at the same time on different chunks, so the Halo adds speed even when it is slower than the Mac. oMLX picks K from the measured pace of each side, or you can set it per model. Shorter prompts, and prompts with images, stay on the Mac.

On the Radeon, every kernel is checked against the plain MLX ops when a model loads, and a layer that fails a check keeps the plain ops.

**Qwen3.8 27B**

- **Gated delta**: one HIP launch per layer, with each lane holding one value row of the recurrent state in registers. `patches/rocm-cuda-kernel-hip.patch` forwards `mx.fast.cuda_kernel` to the HIP JIT.
- **Attention**: Gufo's WMMA kernel (MIT, `gufo_attention.hip`), adapted for 24 query heads, 4 KV heads, and head dimension 256. Each layer keeps its keys and values packed for the kernel, so a new chunk only adds its own rows.
- **Glue**: the causal conv with its norms, the output gate, and the MLP activation are one kernel each. Dense linears run on hipBLASLt.

**Qwen3.8 Flash-Next and Qwen4-35B-A3B**

- **Experts**: gate, up, and SwiGLU in one launch and down in another, computed straight from the oQ4e codes with WMMA. A workgroup stages up to 64 routes of one expert in LDS, and each of its waves decodes its weight rows once per step for all of them. The expert banks are stored in the order the kernel reads them. The workgroup layout follows AMD's [Loom](https://github.com/ROCm/hrx-system) Qwen4 prefill programs (Apache-2.0).
- **Sparse attention**: each query row attends to its 512 selected key blocks. Qwen4 takes two rows at a time: their 8 query heads each fill one WMMA tile, over the union of the two rows' blocks (neighbouring rows pick most of the same blocks), merged once by a separate kernel. The block selection keeps each row's scores in registers across several waves, so its cost stays low at long contexts.
- **Hyper-connections**: fused norm, mix, and write kernels. Each dense linear is stored in whichever layout hipBLASLt multiplies faster for its shape.

**Mistral 5 NemoChonk**

- **GDP layers**: the Gated DeltaProduct recurrence in one HIP launch per layer, each value row's state in a lane's registers, three Householder substeps per token. The causal conv with its SiLU and the q/k norms are one kernel each.
- **Residual streams**: the read (stream mix and RMS norm) and the write (retention and gated update) are one pass each.
- **Experts**: the routed MXFP4 experts through the same LDS-staged WMMA kernel as Qwen4's. A doubled e2m1 value is a small integer, exact in bf16, so each group of 32 inputs takes its power-of-two scale once.
- **Sparse attention**: one query row's 16 heads fill a WMMA tile over the row's 2,048 selected keys. The indexer scores keys in one fused kernel and picks each row's top 2,048 by radix select, from bf16 scores as the Mac picks them.

**Inkling 2 Mini**

- **Looped layers**: the Halo takes layer visits, not layers. Its share can reach into the second and third pass over the middle layers, so it holds each of those layers once and rebuilds the message bank each pass reads from the pass before.
- **Experts**: NVFP4 codes decode straight to bf16 inside a WMMA kernel, with the activation applied as the up projection stores. One launch sorts a chunk's rows by expert for both projections.
- **Attention**: one WMMA kernel per layer covers every query head that shares a key/value head, with the relative-position bias and the attention sink built in.
- **Glue**: the depth mix with its norms, the short convolutions with their residual adds, the clips, the output gate and the loop controllers are one kernel each.

## Build from source

**The image.** `docker build -t omlx-strix-helper .` in this folder compiles the worker, the attention library, and the MLX library it imports (`mlx-build/`). It does not build oMLX. Releases of this repo publish the image to `ghcr.io/audiohacking/omlx-strix-helper`.

**Without a container.** The worker builds on MLX `fc344c9` with the mlxcel ROCm overlay and the patch series in `mlx-build/` (`patches/rocm-cuda-kernel-hip.patch` forwards `mx.fast.cuda_kernel` to the HIP JIT; `patches/nvfp4-gfx1151-hipcc.patch` lets hipcc 7.18 compile `nvfp4_gather_expert_batched_kernel` for gfx1151), on ROCm `10.3.0a20261120`. A source install also compiles the attention library, which is a gfx1151 binary and stays out of git (the image already has it):

```bash
hipcc -O3 -shared -fPIC --offload-arch=gfx1151 -std=c++20 \
  omlx_cuda_helper/families/qwen3_5/gufo_attention.hip \
  -o omlx_cuda_helper/families/qwen3_5/libgufo_attn.so
```

Then install and serve, with `rocm-sdk` on `PATH` and `ROCM_PATH` set to that SDK:

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
export PATH="$HOME/rocm-env/bin:$PATH"
export ROCM_PATH="$(rocm-sdk path --root)"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$HOME/rocm-env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
omlx-strixworker serve --name halo
```

State lives in `~/.omlx-cuda-helper`. Pass `--pair` only to join an oMLX that has not paired this helper yet. The package name is `omlx_cuda_helper`, so the oMLX protocol tests import it unchanged; in an oMLX tree it lives at `apps/omlx-strixworker`.

## Tests

From an oMLX checkout:

```bash
.venv/bin/pytest apps/omlx-cuda-helper/tests \
  -o 'pythonpath=apps/omlx-strixworker apps/omlx-cuda-helper/tests' -q
```

Each family's test replays its oMLX contract fixture through this worker. They run on Metal on a Mac and on ROCm on the Halo; the CUDA-kernel and oQh cases skip.
