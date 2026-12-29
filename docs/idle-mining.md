# Idle mining (QTC / qHash) on Glimmer (RDNA2)

Mine Qubitcoin while the Glimmer server is idle, on the same
RX 6800 XT the model serves on. The engine evicts non-repacked
weights to free VRAM, the miner uses it, and a request pauses
the miner and restores the weights. Built and verified
2026-12-28/29 against `~/strata-glimmer-rdna2-test` @ 59e479213
and the QTC library in `~/qhash-idle`. Plan:
`~/qhash/strata_idle_plan.md`.

## Quick start

1. Build the miner library (kernel path baked in):

   ```
   cd ~/qhash-idle
   QTC_KERNEL_SOURCE="$PWD/qhash_rdna2_v2.cl" ./build.sh
   ```

2. Build the engine (HIP, gfx1030):

   ```
   cd ~/strata-glimmer-rdna2-test/build-glimmer-rdna2-opt
   cmake --build . --target strata-glimmer -j$(nproc)
   ```

3. Add an `idle_miner` block to the run config:

   ```json
   "idle_miner": {
     "enabled": true,
     "lib": "/home/lmeek/qhash-idle/build/libqtc_idle.so",
     "args": "host=qtc-sg.lproute.com port=8610 wallet=<your wallet> worker=idle log_level=status status_secs=10",
     "idle_delay_s": 60,
     "max_session_s": 1200,
     "power_cap_w": 180
   }
   ```

4. Start the server with `--engine strata` (the default is
   mock):

   ```
   cd ~/strata/terminal
   .venv/bin/python -m serve.server --engine strata --config <config> --port 8099
   ```

Mining starts after `idle_delay_s` of no requests, stops for
every request, and is guarded by a power cap (roc-smi: refuse
at >= cap or >= 80 C at start; stop mid-session at >= cap or
>= 83 C). Measured draw on this card is 5.9 W mean / 31 W peak
— the cap is not binding for the current kernel. No hardware
cap is applied: `rocm-smi --setpoweroverdrive` needs sudo.
A stale marker file (`"marker_file"` in the block) disables
mining until removed.

## Requirements

- Single GPU only (`--gpus 1`). The engine refuses the loan
  otherwise.
- `GLIMMER_WEIGHT_SLABS=0` is set automatically by the config
  hook; slabs cannot be evicted individually.
- HIP VMM is not available on this ROCm install; the loan is
  per-tensor `cudaFree` + GGUF re-upload, following the
  engine's existing `evict_repacked_for_vram` pattern.
- The library's kernel file is baked into the `.so` at build
  time; do not rely on the process CWD.

## How it works

- `IDLE_START`: evict 2560 MiB of non-repacked weights, allocate
  the 4 x 512 MiB big slots + 256 MiB small pool, `dlopen` the
  library, `pm_start_ex`.
- `IDLE_PAUSE`: `pm_pause` (drain), free the big slots (the
  small pool stays — GPU init carved from it), restore weights
  from the GGUF. A not-drained pause is fatal: no compute, no
  restore. A drained-but-failed pause (`IDLE_FAILED`) restores
  too — skipping the restore leaves the engine serving on
  freed memory (the next GEN hangs).
- A miner fault (kernel launch error, GPU init failure) latches
  the library's `failed` flag: the engine restores the weights
  and serves normally, but `IDLE_START` is refused until the
  engine process restarts (a new `dlopen` of the same library
  is idempotent; the latched state is not resettable). This is
  by design: a poisoned HIP context is not trusted again.
  Fault injection for testing: `QTC_FAULT_LAUNCH=1` in the
  engine's environment makes the first kernel launch fail.
- The bridge (`engine/src/bridge/idle_bridge.{hpp,cpp}`) never
  `dlclose`s the library: the miner's detached worker thread
  may still be parked inside it at exit.
- The library adopts new big ranges after a completed pause;
  it never accepts a new small pool or new args after the
  first start.

## Measured (RX 6800 XT, gfx1030)

- Eviction: 79 tensors / 2562.3 MiB in <0.1 s; restore ~1.3 s.
- Decode parity: exact token match before/after a loan
  (216.0 ms vs 218.4 ms per 8-token generation).
- Live pool (lproute, difficulty 48): 3 accepted shares per
  ~35 s mining session through the engine.
- Mining power (60 s sample, `power_measure.py`): mean 5.9 W,
  peak 31.0 W. Idle: mean 15 W, peak 55 W (decode burst).
- Pools probed 2026-12-29 (`probe_dialects.py`): herominers,
  k1pool, suprnova (`qtc.suprnova.cc`), rplant, lproute and
  qverse all speak the same 9-param Yiimp dialect. Only
  lproute has recorded share acceptance.

## Tests

- Bridge: `engine/src/bridge/tests/` (fake miner library,
  24 checks).
- Coordinator: `~/qhash-idle/test_idle_miner_coordinator.py`
  (26 checks, fake engine).
- Fault isolation: `~/qhash-idle/fault_inject.py` (injected
  launch fault), `~/qhash-idle/fault_badpool.py` (dead pool).
- Power: `~/qhash-idle/power_measure.py` (60 s mining sample).
- Library: `~/qhash-idle/test_smoke.py`, `test_pool.py`,
  `test_yiimp_pool.py`, `test_cpu_verify` (12/12 vectors).
- End-to-end: `~/qhash-idle/phase3_live.py`; soak:
  `~/qhash-idle/soak.py` (default 6 x 10 min cycles; redirect
  stdout to a file — a background run that dies silently loses
  its verdict).

## Fork vs upstream

All changes are in the local fork
`~/strata-glimmer-rdna2-test` (branch
`glimmer-rdna2-long-context`) and `~/strata`'s server. No
upstream PR has been made; the integration is local until the
soak and hardening pass.
