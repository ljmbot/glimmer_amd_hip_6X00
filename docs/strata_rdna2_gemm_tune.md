# Strata RDNA2 GEMM Tuning — Kernel Project Plan

Status: plan only. No kernel work started. Supersedes nothing; builds on
the profiling and rocBLAS tuning sweep done 2027-01-02 (see "Baseline").

Hardware for all numbers below unless stated otherwise: RX 6800 XT
(gfx1030, 16 GiB), ROCm 7.2.4, Muse-Glimmer-1.5-30B GSQ-RCO IQ3_S,
`--ctx 262144 --parallel 1 --kv q8_0`, GPU clock locked at
2439 MHz (LLM clock). Idle miner disabled during all measurements.
The baseline table below is chunk 2048; the A/B results that follow
are chunk 4096.

## Goal

Make cold prefill fast enough to be useful at long context. The target
is not a percentage in the abstract: a 161,558-token cold read took
637 s. Halving prefill time is worth real work; shaving 2% is not.

## Non-goals

- No change to the model, quant formats, or repack layouts.
- No change to CUDA, SYCL, or Metal backends. This project touches the
  HIP (RDNA2) engine only, by design; other backends keep running
  upstream code.
- No approximation of attention arithmetic. The current attention path
  is exact FP32; any FP16 attention work (Phase 4) is opt-in and must
  pass parity gates before it can become default.
- No decode-path work. Decode at 15k context is ~15 tok/s (draft
  limited); prefill is the bottleneck for this use case.

## Baseline (measured 2027-01-02)

Cold prefill, 15,195 tokens, chunk 2048, event-timed segments
(`GLIMMER_PREFILL_PROFILE=1`):

| Segment | ms | Share |
| ---: | ---: | ---: |
| QKV+gate projections | 4,288 | 11% |
| Attention (FP32 SGEMM + KV dequant + softmax) | 5,637 | 14% |
| Output projection (wo) | 1,726 | 4% |
| FFN + norms + SwiGLU | 28,769 | 71% |
| Chunk total (event-timed) | 40,510 | |
| Total (server `prompt_ms`) | 41,047 | |

Sub-segment, inside all projection GEMMs: dequant to FP16 panels
786 ms (2%), rocBLAS HSH GEMM 32,448 ms (79%). Dequant is noise.
FFN split: gate+up 18,963 ms, down 9,543 ms, norms/SwiGLU ~264 ms.
Total GEMM work is 762 TFLOP (FFN 630, QKV+gate 89, wo 43), i.e.
**23.5 TFLOP/s effective** across the HSH path.

Attention share grows quadratically: 11% at 6,644 tokens, 18% at
26,102, 35% at 104,122. At 161k it is ~46% (extrapolation of the
measured fit `t = 2.24 ms x n + quad(n)`, consistent with the observed
637 s).

Two changes already landed from this baseline:

1. `--prefill-chunk 4096` (was 2048): 41,047 -> 39,903 ms (-2.8%).
2. Re-tuned rocBLAS table (T=2048/4096 primary + remainder tiles
   128/256/512, `tune_glimmer_rocblas`, LLM clock): 39,903 -> 39,153 ms
   (-1.9%). FFN-down was already winning via nearest-bucket
   extrapolation in the old table; the sweep's real gain was marking
   T=4096 `default` for shapes where the 2048 solution hurt.

## Current kernel anatomy

Prefill GEMMs (`project_inner`, 4b in `glimmer_hip_engine.cu`) for
every quantized matrix:

1. Convert activation F32 -> FP16 (cached per layer, invalidated on
   quantize).
2. For each output tile (panel = 16 MiB FP16, tile_n = 1216 for
   K=6656, 2048 for K=4096, 384 for K=19968; remainder tiles
   128/256/512 at matrix ends):
   a. `glimmer_dequant_tile_fp16` — dequantize the IQ*/Q*_K tile to
      FP16 (`launch_dequant_t`).
   b. `rocblas_gemm_ex` HSH: `C[tile_n x T] = panel^T * X`, FP16 in,
      FP16 out, FP32 accumulate, `ldc = tile_n`, tuned solution from
      `gfx1030-rocblas-5.2.0.dabb6df2b9.txt` when a row matches
      (tile_n, K) with nearest T bucket.
   c. `k_f16_tile_to_f32_strided` — convert the FP16 result back to
      FP32 output.
3. Fallback when rocBLAS HSH is off: `hip_wmma::gemm_f16` on the same
   panels (doc: ~6.3 TFLOPS vs ~29.5 for HSH).
4. Decode/verify widths below `rdna2_rocblas_min_t` (64, or 176 when
   most matrices are repacked) use a separate DP4A int8 GEMM; not
   in scope.

FP8 prefill is hard-disabled (`use_fp8_prefill = false`,
unconditional). Repacked matrices (IQ* -> RP_Q2/Q3/Q4 decode layouts)
are used by the decode path. Phase 0 measured (2027-01-02, static
trace + CLI A/B at `--ctx 65536 --prefill-chunk 4096`, 8192-token
synthetic prompt, 3 runs per arm ABBA): repack mutates `mat.qtype` to
the RP_* code, so prefill's `project_inner` dequant sees the RP_Q*
layout, not the original IQ3_S. It helps dequant (212.1 ms vs 240.4 ms,
-11.8%) but prefill is unchanged (chunk_total 20,074 vs 20,098 ms;
GEMM identical, 16,519 ms both arms) because dequant is ~1% of a
4096-token chunk. At the production `--ctx 262144` config repack is a
no-op at load (`repacked=0/222`: the static KV pool leaves 0.15 GiB
free), so prefill dequant there always sees the original qtype.

## Ceiling check — done in Phase 0 (measured 2027-01-02)

The doc's HSH figure was ~29.5 TFLOPS; the tuner measures higher on
the microbench shape, but the engine's real tiles are already at their
best solution. Tuner (`tune_glimmer_rocblas`, rocBLAS 5.2.0.dabb6df2b9,
gfx1030, 2439 MHz, clock re-verified per invocation, 3 repeats per
shape, median; `default` = rocBLAS's own pick, `best` = best of the
tuner re-timed top-8 solutions):

| Shape (T, tile_n, K) | default TFLOP/s | best TFLOP/s | best/default |
| ---: | ---: | ---: | ---: |
| 4096, 4096, 6656 (microbench, not an engine tile) | 33.76 | 34.02 | 1.008 |
| 4096, 1216, 6656 (engine tile) | 29.44 | 28.66 | 0.97 |
| 4096, 2048, 4096 (engine tile) | 31.35 | 30.47 | 0.97 |
| 4096, 384, 19968 (engine tile) | 17.54 | 27.06 | 1.54 |

The 384×19968 tuned solution (-1086325161) is already in the shipped
tuning table (2.27 ms in the table, 2.32 ms median re-measured), and
the other two engine tiles already run the `default` the tuner
confirms is best. **Solution-choice headroom on real tiles: none.**
The 34.0 TFLOP/s ceiling is 1.45x the 23.5 TFLOP/s engine-effective
rate, but reaching it needs larger tiles (Phase 1), not a deeper
solution sweep — Phase 2 has nothing to find at T=4096. These are
microbench numbers for the 4096×4096 shape; the engine never uses a
tile that large (the 16 MiB panel caps tile_n at 1216 for K=6656).

## Phases

### Phase 0 — Harness and ceiling (half a day)

- Lock the measurement protocol: fresh engine per arm, miner
  disabled, clock 2439 MHz verified, `bench_prefill.py` fresh-prompt
  mode, ABBA ordering, 3 runs per arm, report median and spread.
- Microbench ceiling: run `tune_glimmer_rocblas` on large square
  shapes; record default and best-solution TFLOPS.
- Verify repacked-matrix behaviour in prefill (which qtype the
  dequant sees; whether repack helps or hurts prefill).
- Confirm the Golden-36 harness covers Glimmer (Phase 3 parity
  gates depend on it); if it only covers other families, extend it
  before Phase 3 starts.
- Exit gate: written ceiling number. If best achievable GEMM rate
  is < 1.15x current effective rate, Phases 1-2 are dropped and the
  project moves straight to Phase 3/4 evaluation.
- **Phase 0 result (2027-01-02): gate passed on the microbench
  ceiling (34.02 / 23.5 = 1.45x), but solution-choice headroom on
  real tiles is zero — Phase 2 is dropped. Phase 1 (larger tiles)
  is the only Phase 1/2 item left. `bench_prefill.py` does not fit
  Glimmer `--serve` (its regex expects a `strata serve: prompt …`
  line Glimmer never prints; the engine's stdout is the serve
  protocol pipe, only stderr reaches the log) — prefill arms used
  the engine CLI (`--ids`, `pp_s` + `GLIMMER_PREFILL_PROFILE`
  blocks) instead. Golden-36: the HIP `--jobs` producer works
  (smoke test: `tf.bin` P=4, K=64), but no Glimmer reference `.npz`
  set exists in the repo — Phase 3 parity is blocked on generating
  one from a trusted baseline, not on code.

### Phase 1 — Tile geometry (1-2 days)

**Killed by microbench before any engine change (2027-01-02).**
Tuner only (gfx1030, 2439 MHz, rocBLAS 5.2.0.dabb6df2b9, 3 repeats
for the new tiles, median; `best` = best of the re-timed top-8
solutions). Larger tiles and chunk 8192 are ~20% *slower* than the
current tiles with their best solutions, so dequant-launch and
chunk-boundary savings (~1% of a chunk) cannot offset it:

| Shape (T, tile_n, K) | best TFLOP/s | current equivalent |
| ---: | ---: | ---: |
| 4096, 2480, 6656 (32 MiB panel) | 23.99 | 1216 tile: 29.44 |
| 4096, 832, 19968 (32 MiB panel) | 20.65 | 384 tile tuned: 27.06 |
| 8192, 1216, 6656 (chunk 8192) | 22.88 | 1216 tile @4096: 29.44 |
| 8192, 2048, 4096 (chunk 8192) | 24.65 | 2048 tile @4096: 31.35 |
| 8192, 384, 19968 (chunk 8192) | 20.45 | 384 tile tuned @4096: 27.06 |

Also: rocBLAS's `default` pick is catastrophic on every untuned
shape above (1.4–1.9 TFLOP/s; e.g. 75.8 ms for 2480/6656) — the
current tiles are already on kernel sweet spots. No engine code
was changed for Phase 1; the end-to-end A/B was not run because
the GEMM segment (79% of a chunk) already bounds it below current.
`rb_c_f16` enlargement is moot: it only un-caps a tile geometry
that is slower anyway.

Only if Phase 0 shows headroom.

- Try 32 MiB panels (pool 64 MiB): tile_n rises to 2480 (K=6656)
  and 832 (K=19968), fewer dequant launches, larger GEMM M. Cost:
  more VRAM pressure; the engine already loads with 0.75 GiB free,
  and elastic-KV growth evicts repacked mats — measure load and
  KV-growth behaviour, not just GEMM time.
- Try `rb_c_f16` larger than 16 MiB (currently caps rows at 8M/T;
  does not bind at T <= 4096, but binds if chunk goes to 8192).
- Try chunk 8192: bigger GEMM N, fewer chunk-boundary syncs; risk
  is activation memory (T x K FP16 buffers) and last-chunk
  behaviour. Note: `--prefill-chunk` is clamped to 4096 in the
  config path, so this needs a clamp change (or the
  `GLIMMER_PREFILL_CHUNK` env path, which only applies when the
  config does not set a chunk). A/B against 4096.
- Kill criterion: < 3% end-to-end gain on the 15,195-token prompt
  and on a 65k prompt, or any load/KV regression.

### Phase 2 — Tuning depth (half a day)

- Re-run the sweep with `--min-gain 1.02`, more REPS, and T buckets
  3072/6144 if Phase 1 moves the chunk size.
- Tune remainder tiles at T=2048 as well (currently only 4096).
- Keep the neighbour-acceptance check; a solution that refuses
  nearby T must never ship (last chunks of prompts hit odd T).
- Kill criterion: end-to-end gain < 1.5%.

### Phase 3 — FP8 / fused dequant+GEMM (research spike, 2-4 days)

**Killed 2027-01-02, both sub-questions, no engine change.**

1. **FP8: no implementation exists on this stack.** rocBLAS
   5.2.0 (the engine's version) has no FP8 datatype in its
   headers — no `rocblas_gemm_ex` FP8 path to measure. hipBLASLt
   1.2.70204 ships no gfx1030 kernel library at all (only
   gfx90/908 and RDNA3/4); a hipBLASLt FP8 bench returns
   `no_algo` (`TensileLibrary_lazy_gfx1030.dat` missing) on
   4096,1216,6656 and 4096,384,19968. gfx1030 MFMA has no FP8
   datapath, so FP8 would be emulated even if a library existed.
2. **Fused dequant+GEMM: bounded out.** The maximum prize from
   deleting dequant + panel traffic is ~3% of a chunk (dequant
   212 ms of 20,074 ms chunk_total; panel write+read ≈ 166 GB
   per 8192-token prompt ≈ 1.8%). The custom GEMM itself would
   first have to beat rocBLAS HSH — the existing native fallback
   (`GLIMMER_ROCBLAS_RDNA2=0`, DP4A path) measured 63.9 s vs
   20.45 s HSH on the same 8192-token prompt (~6.5 TFLOP/s
   effective vs 27 TFLOP/s on FFN-down). A prototype beating
   2.27 ms on FFN-down would need a 4× custom-GEMM breakthrough
   *plus* on-the-fly IQ3_S dequant, with parity gates on top.

The only remaining route to > 1.3x on GEMM. Two sub-questions,
answered in order:

1. **Does gfx1030 rocBLAS FP8 actually use tensor cores, or emulate
   it?** Measure `rocblas_gemm_ex` FP8xFP8 -> FP32 on the same shapes
   vs HSH. If emulated (slower than HSH), kill the FP8 direction
   immediately. (Dequant-to-FP8 path `glimmer_dequant_tile_fp8_e4m3`
   already exists; activations would also need FP8 conversion with
   per-tile scales, which the current path does not have.)
2. **Fused dequant+GEMM kernel:** a custom HIP kernel that reads
   IQ3_S/Q3_K directly and feeds FP16 tensor-core fragments, skipping
   the panel round-trip (write panel, read panel, convert result).
   Dequant itself is only 0.8 s, so the panel traffic is not the
   cost — the win would have to come from a GEMM that beats rocBLAS
   HSH, which is a high bar. This is a spike with a hard kill
   criterion: if a prototype on the FFN-down shape does not beat
   2.27 ms (the tuned HSH time at T=4096) within two days, stop.
- Parity: FP8 and any custom kernel change rounding. Gate on
  Golden-36 KLD/top-1 and greedy-parity against the FP32/HSH
  baseline. Default stays HSH until parity passes.

### Phase 4 — FP16 attention (stretch, separate approval)

**Implemented as an opt-in spike (2027-01-02), default still FP32.**
`GLIMMER_GEMM_ATTN_FP16=1` routes prefill GEMM-attention through
FP16 dequant (Q8_0 cache and FP16 ring), FP16 packed queries,
HSH scores (FP16 out, FP32 accumulate) and HSH values (FP32 out,
FP32 accumulate); the online-softmax state (`o`, `m`, `lsum`) and
the exp computation stay FP32. Decode attention is untouched.

Measured (gfx1030, 2439 MHz, chunk 4096, fresh process per arm,
ABBA, 3 per arm):

| 65,536-token prompt, ctx 262144 | FP32 (median) | FP16 (median) |
| --- | ---: | ---: |
| pp_s | 212.91 s | 195.85 s (-8.0%) |
| attention segment | 72,437 ms | 55,426 ms (-23.5%) |
| FFN+norms / GEMM / dequant | unchanged | unchanged |

Microbench first: HSH beats SGEMM 1.6-2.1x on score shapes
(K=128), values GEMM is a wash (0.97-1.17x) — the gain is
scores-only. Parity proxy (no Glimmer Golden-36 reference set
exists): teacher-forced `--jobs` FP32 vs FP16 on synthetic
prompts gives 97.92% top-1 agreement (188/192 positions),
RMS logit diff 0.028, max 0.159; greedy continuations
identical on all 3 prompts; prefix resume intact under FP16
(255/256 cached, same output). This is a same-build proxy,
not a Golden-36 gate: promotion to default needs a real
reference set and real-text prompts.

Follow-up (2027-01-02): attention GEMM solution tuning.
Scores and values used the rocBLAS default pick; tuned
solutions beat it 1.7-1.9x (FP32) and 1.6-1.9x (FP16
scores), verified against the default output (rel_l2
<= 2.3e-7) and neighbour-n_cols acceptance.
`tools/tune_glimmer_attn` generates two tables
(`gfx1030-rocblas-attn-*.txt`: FP32 scores + values;
`gfx1030-rocblas-attn-f16-*.txt`: FP16 scores), loaded
through `GLIMMER_ATTN_ROCBLAS_TUNING[_F16]`. At 65,536
tokens (3/arm, ABBA): FP32 default 213.10 s, FP32 tuned
198.62 s (-6.8%, attention 72,498 -> 58,333 ms, exact
arithmetic), FP16 tuned 192.66 s (-9.6%, attention
51,732 ms). Both tables are now exported by
`run-glimmer-idleminer.sh`; the engine default remains
untuned/default-pick without the env vars.

Only matters past ~100k tokens, where attention is ~35-46% of
prefill. Options: dequantize Q8_0 KV panels to FP16 and use HGEMM
for scores (the current GEMM-attention path dequantizes Q8_0 to
FP32; the SWA ring is stored natively in FP16), or a wave64 FP16
FlashAttention-style kernel. This changes attention
arithmetic from exact FP32 to FP16 — opt-in only, parity gates as
in Phase 3, and it must not regress the checkpoint/resume behaviour
measured in `docs/GLIMMER_RDNA2.md`.

## Measurement and safety rules

- Every arm: restart the engine, miner disabled, clock verified at
  2439 MHz, same model/config except the variable under test.
- Report prefill tok/s and segment split (`GLIMMER_PREFILL_PROFILE`)
  plus decode tok/s after (a GEMM change must not regress decode).
- Any numerics change (FP8, FP16 attention, custom GEMM): Golden-36
  KLD/top-1 and lossless greedy parity vs the pre-change build,
  same-day baseline. Static analysis alone is not a result.
- Build only the HIP target for this project (other backends are
  untouched by design); state that explicitly in any PR.
- Tuning tables are version-locked (arch + rocBLAS version string);
  never hand-edit solution indices. Regenerate with the tool.
- Keep `GLIMMER_PREFILL_PROFILE` and `GLIMMER_GEMM_ATTN_DEBUG`
  env-gated and off by default; they are measurement tools, not
  features.

## Effort

Phase 0: half a day. Phase 1: 1-2 days. Phase 2: half a day.
Phase 3: 2-4 days spike with kill criteria, or a multi-week kernel
project if the spike passes. Phase 4: separate project; do not
start it inside this one.
