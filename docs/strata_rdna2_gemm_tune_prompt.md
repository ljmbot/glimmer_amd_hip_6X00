You are picking up the RDNA2 GEMM tuning project for the Strata
Glimmer fork. Read these first, in order:

1. ~/strata-glimmer-rdna2-test/docs/strata_rdna2_gemm_tune.md
   (the plan you are executing — Phase 0 only in this session)
2. ~/strata-glimmer-rdna2-test/docs/GLIMMER_RDNA2.md
3. ~/strata-glimmer-rdna2-test/AGENTS.md

Current state (verify, do not assume):

- Repo: ~/strata-glimmer-rdna2-test, branch glimmer-rdna2-long-context.
  Uncommitted changes already in the tree: env-gated prefill phase
  timers in engine/src/glimmer/hip/glimmer_hip_engine.cu
  (GLIMMER_PREFILL_PROFILE=1, default off) and a merged rocBLAS
  tuning table in terminal/tools/hip/gfx1030-rocblas-5.2.0.dabb6df2b9.txt.
  Do not discard these.
- The idleminer server is normally running on port 8080 via
  ~/strata/terminal/launch-idleminer.sh (config chunk 4096, miner
  enabled). Check `ss -tlnp | grep 8080` and /health before doing
  anything. Stop it only for measurements, and restart it when done.
- Hardware: RX 6800 XT (gfx1030), ROCm 7.2.4. LLM clock is 2439 MHz
  via `sudo -n /usr/local/bin/amdgpu-set-clock.sh llm` (passwordless).
  Verify the clock before every measurement arm.

Your task: execute Phase 0 of the plan and nothing beyond it.

1. Lock the measurement protocol: fresh engine per arm, miner
   disabled (touch ~/strata/terminal/idle_miner_disabled, remove it
   before relaunching), clock verified, ABBA ordering, 3 runs per
   arm, report median and spread. Use terminal/tools/hip/bench_prefill.py
   where it fits, and the GLIMMER_PREFILL_PROFILE segment split for
   prefill arms.
2. Measure the HSH ceiling: run the built tuner
   (build-glimmer-rdna2-opt/tune_glimmer_rocblas — rebuild with
   `ninja tune_glimmer_rocblas` if needed) on large square shapes
   (e.g. tile_n 4096 x T 4096 x K 6656, plus the engine's real tiles
   1216/6656, 384/19968 at T=4096). Record default and best-solution
   TFLOPS. These are microbench shapes, not engine tiles — say so.
3. Determine what prefill does with repacked matrices: which qtype
   the dequant sees (original IQ*/Q*_K or the RP_Q* layout), and
   whether repack helps or hurts prefill time.
4. Confirm the Golden-36 harness covers Glimmer; if it only covers
   other families, report that as a blocker for Phase 3, not a
   reason to start Phase 3 anyway.

Rules:

- No kernel changes, no default changes, no tuning-table edits in
  this session. Phase 0 produces a written ceiling number and a
  go/no-go recommendation against the plan's 1.15x gate.
- Build only the HIP target (this project touches HIP only). State
  that explicitly in your report.
- Report only numbers you actually measured, with hardware, clock,
  chunk size, and exact commands. No claims from reading code alone
  without labelling them static analysis.
- When finished: restore the server via launch-idleminer.sh, miner
  re-enabled, config unchanged, and confirm /health loaded:true.

Deliverable: a short report — ceiling number, repack finding,
Golden-36 coverage finding, and a recommendation to proceed with
Phase 1/2 or jump to Phase 3/4 evaluation. Update the plan doc
only where a measured result contradicts it.
