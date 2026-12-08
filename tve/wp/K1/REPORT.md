<!-- saved by main agent from transcript of k1v1-kernel, message 2026-12-08T19:37:51.069Z (subagents may not write REPORT files: hook) -->

## K1 — TVE v5 kernel (updated with window K1V1, g0, gate_20261208T191405Z, 337 s, 5.65 card-min, Xid 0)

**Correctness on the GPU: all PASS**

| Check | Result |
|---|---|
| R1 against an fp32 reference (512→512 kt3 96x160; 37x101; 45x77) | PASS, rms v4 = v5 (about 2.08e-4) |
| D0 v4 is deterministic | 80/80 |
| E1 v5 channels-last kernels (`tve5c_*`) == v4, all variants and rasters | 80/80 |
| E2 v5 table kernels (`tve5_*`) == v4 | 80/80 |
| E3 automatic path with the cache on == v4 | 10/10 |
| P1 build with the v4 MMA order == v4 | 80/80 |
| N1-N4 negative controls (swapped k-halves, swapped table slices, dropped tap, one-pixel shift) | each 10/10 caught |
| N5 frame/out/table offset by 2 bytes | ValueError; the next call still equals v4 |
| N6 v4 cubin loaded in the v5 runtime | RuntimeError (CUDA_ERROR_NOT_FOUND) |

Peak memory 10.40 GB; K1 part took 28 s.

**Speed: the only FAIL in the window**
- At 128→128 kt1 37x101 +res, v4 runs at 16.9 TF and v5 at 15.0 TF (×0.887). That is 65.2 against 73.5 µs per call: v5 adds 8.3 µs of host time per call.
- The other 9 shapes give v5/v4 between 0.990 and 1.007.
- E1 proves the kernel binary is identical, so this FAIL is host overhead only.
- Note: `tve_bench5.py` exits 0 even on SOME_FAIL. The gate script judges by the `K1_GATE` line, so the FAIL was caught. v6 should exit 1.

**Q1: do such shapes exist in prod, and what do the v5 checks cost per shot**
- **Prod tiling:**
  - Prod `vae.py` (sha ca1f7fdb) is the same file as the staged `vae_a.py`. `prod4k.sh` calls `sr4k.py … 7b 1024`, on 2560x1440 frames.
  - `tiled_vae` gives 6 tiles, in latent units: 128x128 ×2, 128x96, 68x128 ×2, 68x96.
  - The prod path calls TVE once per output frame (z = 1).
  - From the VAE file header (`k1_vaehdr.py`), 512-channel convs exist only at the latent and ×2 levels, and 128-channel convs only at full resolution.
- **Smallest prod launch:** 512→512 at 68x96, z = 1. That is 30.8 GFLOP for kt1 and 92.4 GFLOP for kt3, at least 0.5 ms of GPU work. The 37x101 call is 1.10 GFLOP, about 28 times smaller.
  - The window shape closest to the smallest prod launch is 128→128 kt1 256x384 (29.0 GFLOP): v5/v4 = 0.993, within spread.
  - So prod has no calls where host time comes close to kernel time; the share of VAE time spent in such calls is zero.
- **Direct measurement in the window:** C (V1 + v5) against B (V1 + current runtime) gives encode 20.42 vs 20.38 s and decode 50.06 vs 50.14 s, so −0.04 s net on 25 frames.
- **Launch count:**
  - 3888 per 25 frames: encode 1176, decode 2712.
  - That is about 157 launches per frame. Prod shots in the logs are 51-97 frames, median 63 (40 shots), so 8k-15k launches per shot.
- **Bound:** 15.2k × 8.3 µs ≈ 0.13 s on the longest shot, against 244-316 s of shot wall time. Every launch carries at least 0.5 ms of GPU work while the host spends about 60-75 µs on it, so the GPU queue never waits for these checks.
- **Where the 8 µs goes**, measured on CPU (`k1_hostcost.py`; launch replaced by a no-op, no CUDA):

| Machine | v4 | v5 | v5 with shortcuts |
|---|---|---|---|
| PC | 22.0 µs | 29.3-30.1 µs | 22.1 µs |
| Server E5-2696 v3 (prod running; spread 6-26 %) | 29.9 µs | 39.7-40.5 µs | 25.8 µs |

- Ablation, server/PC:
  - alignment loop with its list of (name, tensor) pairs: 4.9 / 3.0 µs;
  - `os.path.abspath` in the kernel lookup: 2.7 / 1.4 µs;
  - device guard (only its Python part; the CUDA part is not measured): 2.2 / 0.8 µs;
  - K-2 scoring with the cache off: 2.3 / 0.5 µs;
  - bias checks: 1.2 / 0.5 µs.
  - The CUDA calls themselves (guard enter/exit, `current_stream`, the driver call) need a GPU and are not measured.
- **Cheaper check without losing protection.** A cache keyed by data_ptr and shape would not help: building its key needs the same reads as the checks. Instead, OR together the pointers that are already read for the parameter block (0.05 µs); the existing loop runs only on failure, to name the offending tensor. The prototype has five shortcuts:
  1. the OR of pointers;
  2. kernel lookup keyed by the raw cubin argument;
  3. no K-2 scoring when the budget is 0;
  4. cast the bias only if it is not already fp16 and contiguous;
  5. enter the device guard only when the frames are not on the current device.
- It lives only in `k1_hostcost.py`; `tve.py` is unchanged. `k1_hostcost_neg.py` passed on both PC and server:
  - 216 launch records (kernel name, grid, block, stream, parameter bytes) are identical to v5;
  - 7 misaligned pointers (3 frames, filter, out, residual, bias) raise the same ValueError with no launch;
  - both self-controls fail as they should: one changed parameter is detected, and without the OR test a misaligned frame is accepted.
- Not verified on the GPU: the speed of these shortcuts, and the cross-device guard path (one card per window).
- **Recommendation:** deploy v5 as gated (`tve.py` 187b01dc). Put the shortcuts into v6, or into a v5.1 with a short re-gate (the K1 part of the gate plus `k1_hostcost_neg.py`).

**Q3: K-2 verdict — keep it off (`TVE_K2_CACHE_MB` = 0)**
- With a cached table, against v4: 0.970, 1.037, 0.972, 0.971, 0.987, 1.021, 0.974, 0.973, 0.893, 0.942.
  - The only gains are 512→512 kt3 (+3.7 % at 96x160, +2.1 % at 360x640). That is the opposite of the score model, which assumed raster-1 shapes gain little.
  - Rebuilding the table on every call drops to ×0.50 at 37x101.
- 512→512 kt3 is about 31 % of decoder TVE FLOP. This is an estimate from the conv structure per temporal slice (header plus temporal upsampling in up_blocks 0-1); the counts it implies (73 calls per slice) match the counters 66 + 7.
- So even a cache restricted to those convs would gain at most about 1 % of decoder conv time. It would cost about 14 MB of VRAM per table (up to about 0.4 GB) plus a second kernel family.

**For rt6**
- Drop the `tve5_*` family and the K-2 cache. Build on the `tve5c`/v4 addressing, `koff4 = (f·9+t9)·C + c0`.
- Keep the MMA order. ptxas already interleaves the dependent HMMA pair, and any reordering inside an accumulator breaks bit-equality (the swapped-halves control proves it).
- Keep the v5 checks, in the cheaper form above.
- In the gate, do not pass or fail on launch-bound tiny shapes (≤ ~2 GFLOP): they do not occur in prod at tile 1024.
- If rt6 changes decoder shapes (for example the RT6 change that folds the decoder upsamplers into the following conv), re-derive the launch histogram from the tiles and the header before deciding anything.

**Earlier results, unchanged**
- K-1 does nothing: the SASS is identical to v4.
- Build: 0 spills; registers of `tve5c_*` equal v4.
- CPU checks: `k1_cpu` 26/26, gate `--cpu-dry` 21/21, deploy kit test 10/10.
- Deploy kit `/data/ep01/ops4k/K1/deploy_v5/` is prepared but not applied.

**Not done or not verified**
- Ladder R0-R5: after the prod run, `/data/ep01/ops4k/K1/k1_ladder.sh N [--take]` (you launch it).
- The cheaper checks on the GPU.

