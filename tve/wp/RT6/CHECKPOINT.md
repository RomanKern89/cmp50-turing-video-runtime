# RT6 checkpoint (executor Opus 5.5, team agent of cmp50hx-unlock-b5)

## 2026-12-08 18:30Z
Task (team-lead): Part A — exact folding of decoder upsamplers (V2): derivation, CPU fp64 proof (random + real weights)
with negative controls, FLOP savings, fp16 analysis, env-gated option `tve/rt6/fold_patch.py` (no edits to tve_patch.py).
Part B — conv kernel 75-85 TF: analysis v4/v5 + ladder, `tve/rt6/tve_conv_v6.cu`, nvcc on server (CPU), regs/spills/SASS,
GPU gates prepared for after the EP01 run (~01:30Z, window via `M/ops4k/gpuwin.sh`, run by the main agent only).
Zones: `tve/rt6/`, `tve/wp/RT6/`, server `/data/ep01/ops4k/RT6/` (+ `/home/lmserver/rt6`). GPU lmserver: not touched.

Done:
- read BRIEF-COMMON, COMMON-RULES, RUNTIME-DRIVER-PLAN 1.1-1.2/3.1, PERF-PROGRAM V2/V3/K1/K3, REVIEW 1.1-1.3/2.1-2.4,
  TURING-VAE-ENGINE-PLAN; code tve_conv.cu (v4 md5 2ede67e8), tve_conv_v5.cu (a94551f5), tve.py (v5 runtime 277ccbf9),
  tve_ladder.cu (384df187), tve_patch.py (8f6c9c40), ref/vae_live.py (22b1da26).
- server dirs /data/ep01/ops4k/RT6, /home/lmserver/rt6 (owner lmserver). venv needs root -> CPU scripts via lm.py sudo,
  CUDA_VISIBLE_DEVICES= , nice 19, 4 threads.
- extracted upsampler weights (CPU): /data/ep01/ops4k/RT6/up_weights.safetensors md5 92d5fd57 (local copy
  tve/wp/RT6/data/), decoder conv list data/decoder_convs.txt. up_blocks.0/1: 512ch, upscale 4096 (temporal x2);
  up_blocks.2: 256ch, upscale 1024 (spatial only). All decoder convs 3x3x3.
- local GPU test option: conda env `dronecv` (torch 2.5.1+cu121, RTX 3070) -> sm_86 cubin correctness checks (light).

Next: tve/rt6/up_fold.py (math) + fold_test.py (fp64 proof), then v6 kernel.

## 2026-12-08 18:58Z
Done since 18:30Z:
- tve/rt6/up_fold.py (fold math: TAP/EDGE, fold_weights, fold_conv, ref_upsample, FoldStream with low-res causal ring,
  round_fp16 rn|sum) + tve/rt6/fold_test.py. FULL CPU fp64 run (fold_test_local.log/json): FOLD_TEST_PASS —
  65/65 random EXACT (rel <= 8e-16), real weights up_blocks.0/1 (512, tr=2) rel 1.0-1.1e-15, up_blocks.2 (256, tr=1)
  1.2e-15; negative controls diverge (swap_phase 0.93-1.06, shift 1.24, drop_slice 0.31, no_edge edge 1.3e-2/0.15 and
  interior 1e-15 = only borders, head_zero only frames 0,1, ring_tag 0.40-1.17).
- FLOP per 2560x1440 frame: 86.80 -> 68.20 TFLOP (-21.4 %): up0 1.69->0.48, up1 13.53->3.87, up2 13.53->5.80.
- fp16 (module level, real weights, fp32 accumulate, output fp16): floor 2.07e-4; gaussian x: unfolded 2.69-2.73e-4,
  folded-rn 2.93e-4 (x1.075-1.111); ramp x: x1.058-1.075; 2x2 phase pattern on ramp: unfolded 5e-6, folded-rn 6.4e-5,
  folded-sum 1.6e-5. Sum-preserving rounding: ramp x0.85-0.91 (better than unfolded), gaussian x1.17-1.21 (worse).
  -> rounding choice needs REAL activations (capture planned on server CPU) and end-to-end decoder check.
- tve/rt6/tve_upfold.py: runtime of the folded Upsample3D.run/frames (low-res ring in side dict of memory_cache,
  composite cache, disk cache, kernel path via tve6_rt.up_conv with torch fallback). Compiles; NOT yet tested.
Next: fold_patch.py (text transform of vae.py, env CMP50_TVE_UPFOLD=1) + CPU fp64 test of patched vae.py vs original
on server (real comfy, --cpu); then v6 kernel (halo tile + up kernel), build on server, GPU gates script.
GPU lmserver: not touched.

## 2026-12-08 19:22Z
Done since 18:58Z:
- tve_upfold.py: ring of LOW-res frames now goes through the same CausalMemoryCache (push_frames under key
  ("upfold", conv): same int8 packing / host offload policy as prod, 4x smaller frames), descriptor tags in a side
  dict; frames grouped by frame id (a frame both cached and fresh is read fresh). Test hook _FAULT.
- fold_patch.py (text transform of vae.py: loader before Upsample3D + early exit in frames()/run(); idempotent;
  vae.py sha ca1f7fdb -> c960e8b8; no tve_patch.py anchors touched). Default root /opt/ai/ComfyUI-dev. NOT installed anywhere.
- E2E CPU fp64 on the server (fold_e2e.py, real vae.py from ComfyUI-dev transformed, real weights, whole decoder):
  E1 slicing T=7 (INIT 2 + ACTIVE...) rel_max 4.6e-15, E2 DISABLED T=2 rel_max 2.0e-15; controls ring_tag 0.29 (frame 0
  untouched 1e-15), swap_phase 0.75, no_edge 1.6e-2 -> E2E_PASS (wp/RT6/fold_e2e.json/.log).
- Real activations (fold_real.py: real still panned, VAE encode+decode fp32 on CPU, round-trip 32.6 dB; fp16
  analysis on central crops of the real upsampler inputs): folded/unfolded output RMS rn x1.04/1.07/1.09,
  sum-preserving x1.015/0.996/0.991 (= unfolded); 2x2 pattern sum 1.1-3.1e-5 vs fp16 floor 2.08e-4. -> default ROUND=sum.
- v6 kernel tve_conv_v6.cu: tve6h_conv3x3[_e] (K-3 halo 8x16, 3-group halo refill, 1 extra barrier/slice) +
  tve6u_up2x (fold kernel). nvcc sm_75: conv 254 regs, 8 B spill (1 LDL.64 per iteration of a loop-invariant
  B pointer, L1), 27904 B smem; up 253 regs, 0 spill, 26176 B. sm_86 build for local checks.
- Local RTX 3070 (sm_86, light): LOCAL_V6_PASS - v6 halo conv torch.equal to v5 (sm_86 build of the same v5 source)
  on 7 shapes incl. ragged and 1x1, both variants, both rasters; up kernel within 1 ulp + fp32-acc tolerance of fp64
  fold_conv, negatives diverge; tve_upfold glue on CUDA through the kernel vs unfolded fp64: rel 3.2e-4.
Next: GPU gate script for the CMP window (bit-exact v6 vs v5 sm_75, speed TF with clock/power on bench shapes, fold e2e
decode fold vs unfold vs fp32 ref with 2x2 pattern metric), REPORT.md.

## 2026-12-08 19:40Z
- fold_real (real activations, CPU): sum rounding = unfolded error (x1.015/0.996/0.991) -> default ROUND=sum.
- GPU gate ready: /home/lmserver/rt6/rt6_gate.sh -> rt6_gate.py (md5 36815de9), parts kernel/fold/e2e, limit 840 s,
  one CMP, ~15 card-min: `sudo /home/lmserver/mf1207/ops4k/gpuwin.sh --bg N 15 RT6 -- /home/lmserver/rt6/rt6_gate.sh`.
  Smoke: kernel+fold PASS on RTX 3070 (sm_86 cubins, --small); e2e plumbing on server CPU (--cpu --small) works.
- sm_86 look: v6 +6.2..6.8 % vs v5 at equal power on mid shapes; fold kernel same TF as plain conv.
- fold_patch --check on /opt/ai/ComfyUI-dev and /opt/ai/ComfyUI: CHECK_OK (nothing written, nothing installed).
- REPORT text returned in the final message to the team-lead (harness blocks report .md files from subagents).

## 2026-12-08 19:52Z
- Gate tightened for the lead's spec: internal limit 540 s (gpuwin MAXMIN 10), fp32 reference in the fold part (fp64 too
  slow on Turing), last line ALL_PASS / SOME_FAIL <parts>, exit 0/1. rt6_gate.py md5 2877d896, rt6_gate.sh md5 e0d0cf7a
  with an embedded md5 lock of 14 inputs (lock test: positive runs, one altered md5 -> SOME_FAIL md5-lock, rc 1).
- Command sent to the lead: sudo /home/lmserver/mf1207/ops4k/gpuwin.sh --bg 0 10 RT6 -- /home/lmserver/rt6/rt6_gate.sh
