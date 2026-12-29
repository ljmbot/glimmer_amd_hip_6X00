# Glimmer on RDNA2 (gfx103x)

This fork of the Strata Glimmer engine is tuned for AMD 6600, 6700 and
6800 series cards (RDNA2, gfx103x). It is a fork of
[Niko1221/Strata](https://github.com/Niko1221/Strata), branched from
`91eb3c22e`. Everything else in the tree — the desktop app, the
terminal app, the other backends — is upstream's, untouched. The
changes here are in the Glimmer engine's HIP backend only.

Everything below was measured on one machine: an RX 6800 XT (gfx1030,
16 GiB), ROCm 7.2.4, Muse-Glimmer-1.5-30B GSQ-RCO IQ3_S with the
DFlash Q4_K draft, `--ctx 262144 --kv q8_0 --draft-k 4
--prefill-chunk 2048`, greedy, one run each, unless a line says
otherwise. Numbers taken from commit messages are quoted as measured
there; numbers from the pre-work scope document are labelled
predicted where they were predicted.

## What is faster

### Reading a long prompt

Prompt reading spent most of its time in attention once the context
grew. The old tiled FP32 kernels reached about 1.5 TFLOPS; the new
formulation runs attention as two rocBLAS SGEMMs per key tile with an
online-softmax kernel between them, same FP32 arithmetic, different
summation order. It is on by default on RDNA2 for chunks of 96 rows or
more. `GLIMMER_GEMM_ATTN=0` turns it off.

| Cold prompt read | Before | Now | Output |
| ---: | ---: | ---: | --- |
| 4,096 tokens | 11.9 s | 10.2 s | 64 of 64 tokens identical |
| 16,384 tokens | 61.6 s | 41.6 s | 96 of 96 identical |
| 65,536 tokens | 460.5 s | 198.4 s | 93 of 93 identical, passkey correct |
| 131,072 tokens | about 26 min, predicted | 482.2 s (8.0 min) | passkey correct |

The new times fit `t = 2.38 ms x n + 9.9e-9 s x n^2`. The quadratic
term is 7 times smaller than before. Extrapolating that fit, a cold
read at 262,144 tokens takes about 22 min instead of about 91 min,
and each new token on a cached context costs about 7.6 ms instead of
39 ms. Those two figures are extrapolations, not measurements.

Recomputing every layer-chunk of a 16,384-token prompt with the old
kernel on the same inputs (`GLIMMER_GEMM_ATTN_DEBUG=2`) gives a
largest difference of 1.8e-4 on values up to 26, and an RMS difference
of 1.2e-6 of the RMS value. That is FP32 rounding, not a different
model.

### Answering at long context

Decode at long context is dominated by the 13 global layers attending
to every position. Once the context reaches 24,576 tokens, those
layers run as rocBLAS SGEMMs too, with the online softmax on the same
key-major layout. `GLIMMER_GEMM_DEC_MIN_CTX=0` turns it off, or set
another value to move the threshold. `GLIMMER_GEMM_ATTN=0` turns both
paths off.

| Prompt | ms per round | decode tok/s |
| ---: | ---: | ---: |
| 32,787 tokens | 80.2 -> 67.4 | 33.2 -> 34.8 |
| 65,555 tokens | 97.1 -> 77.6 | 25.5 -> 30.8 |
| 131,091 tokens | 144.7 -> 101.1 | 17.0 -> 24.5 |

tok/s also depends on draft acceptance, which differs once outputs
diverge. Prompt reading is unchanged by this change (131,091 tokens:
485.7 s on, 478.5 s off). Below the threshold, output tokens are
identical to the previous build on the short code, 4k and 16k prompts.

### Follow-up turns

The sliding-window layers keep a ring of the last 4,096 positions, so
the prefix cache used to resume a request only when it diverged in the
last ~2,048 tokens of the previous context. A follow-up after a longer
reply, an edited history, or a cancelled read re-read the whole
prompt, even though the global layers still hold every position.

The engine now keeps checkpoints of the ring's last 2,048 positions
in RAM (78 MiB each), every 4,096 tokens up to 32,768 and every
16,384 after that, plus one at each prompt's end. A follow-up resumes
from the newest checkpoint at or before the divergence. A prompt read
cancelled between chunks keeps what it has read, and the same prompt
sent again resumes at the last finished chunk. `GLIMMER_SWA_CKPT=0`
turns checkpoints off.

| Case | Before | Now |
| --- | ---: | ---: |
| Follow-up to a 5,046-token prompt after a 2,600-token reply | 15.9 s | 0.26 s |
| 9,025-token prompt sharing its first 9,000 tokens with a cached 16,384-token one | 29.9 s | 3.9 s |
| 16,384-token read cancelled after 8,192 tokens and sent again | 61 s | 36 s |

In each case the output tokens match a cold read. Cold 16,384-token
read with checkpoints on: 61.2 s, against 61.6 s before.

### Short prompts

On an RX 6800 XT at `--ctx 262144`, the static global KV pool and the
workspace left room to repack only 5 of 222 IQ* matrices, so decode
ran on the slow native IQ layouts (100-140 GB/s against 390-410 GB/s
repacked at verify width 5). Three changes fixed that: an elastic
global KV that grows in x1.5 copy steps instead of reserving the
whole context up front, static weight tensors moved into shared
slabs after load (126 MiB won back here, because ROCm rounds every
allocation above 1 MiB up to 2 MiB), and a suffix-cooldown rule so a
rejected Wide-32/64 guess no longer costs 300-700 ms. `GLIMMER_ELASTIC`
and `GLIMMER_WEIGHT_SLABS=0` turn the first two off.

| Decode, one run each | Before | Now |
| --- | ---: | ---: |
| 48-token prompt, 250 tokens | 33.9 tok/s | 55.2 tok/s |
| 47-token prose prompt, 250 tokens | 25.8 tok/s | 40.9 tok/s |
| 4,096-token prompt, 250 tokens | 23.0 tok/s | 40.3 tok/s |
| 16,384-token prompt, 64 tokens | 44.3 tok/s | 68.8 tok/s |
| 942-token copy-heavy prompt, 400 tokens | 92.7 tok/s | 143.0 tok/s |

Greedy output is token-identical to the previous build when both have
the same repack state. Prefill is unchanged at 4,096 and 16,384
tokens (12.0 -> 11.9 s, 61.5 -> 61.6 s).

### The weight matrices themselves

Two more, both in the GEMM path rather than attention:

- A single-pass Wave32 DP4A multi-token GEMM for DFlash verify and
  prefill, replacing repeated 6x weight reads on RDNA2, which has no
  WMMA. Weight unpacking and scale loads are hoisted out of the token
  loop. RDNA2 projections now route through this path by default
  instead of a scalar FP16 fallback.
- An opt-in rocBLAS HSH FP16 prefill, behind
  `-DSTRATA_GLIMMER_ENABLE_ROCBLAS_RDNA2=ON` (off by default, so a
  default build stays zero-BLAS). HSH reaches about 29.5 TFLOPS on an
  RX 6800 XT against about 6.3 TFLOPS for the HSS fallback. The
  `tools/tune_glimmer_rocblas` tool and the gfx1030 tuning table
  shipped with it set the per-shape choices.

## QTC idle mining

The engine can lend its VRAM to a Qubitcoin (QTC / qHash) miner while
nothing is being served, and take it back when a request arrives. See
[docs/QTC_IDLE_MINING.md](QTC_IDLE_MINING.md). The miner is a separate
program built as a shared library; the engine loads it with `dlopen`
and never links it. The engine side is a weight-eviction loan: it
frees non-repacked weights, the miner allocates its own buffers in
the freed VRAM, and on pause the weights are re-uploaded from the
GGUF. Measured on an RX 6800 XT: evicting 79 tensors / 2562.3 MiB
takes under 0.1 s, restore takes about 1.3 s, and decode output is
token-identical before and after a loan. Mining draws 5.9 W mean /
31 W peak, against 15 W mean for an idle server.

## What this fork does not change

- The desktop app, terminal app, serve protocol, and the CUDA,
  SYCL and Metal backends. Those are upstream's code.
- The models, quant formats and repack layouts. The attention and
  GEMM changes keep the same FP32 arithmetic; only the summation
  order differs.
- Nothing is approximated. The attention changes are exact FP32
  reformulations, and `GLIMMER_GEMM_ATTN_DEBUG=2` recomputes with the
  old kernels to prove it.

Not tested in this fork: `--parallel > 1`, two GPUs, RDNA3/RDNA4,
Windows, images on the new attention paths. The new paths are off
there by design, so those configurations run upstream's code.

## Building

HIP, gfx1030 (RX 6800 XT). Configure with the HIP backend enabled
and build the `strata-glimmer` target. The rocBLAS HSH prefill
needs `-DSTRATA_GLIMMER_ENABLE_ROCBLAS_RDNA2=ON`; everything else
builds by default. See [docs/AMD_HIP.md](AMD_HIP.md) for the
upstream HIP setup and [docs/INSTALL.md](INSTALL.md) for the
general build.
