# RT8 checkpoint (DiT int8 IMMA) — 2026-12-08 ~18:35Z

Task (team-lead): check whether an own int8 IMMA kernel for the SeedVR2 7B DiT is worth it. Steps: (a) facts read-only,
(b) microbench in ONE GPU window <=10 min (launched by main agent via gpuwin.sh), (c) decision by RT8 rule (<60 % of IMMA
ceiling -> own kernel), report tve/wp/RT8/REPORT.md. Zones: tve/rt8/, tve/wp/RT8/, server /data/ep01/ops4k/RT8/.
GPU lmserver NOT touched by me.

## Facts collected so far (sources in tve/rt8/src/, outputs tve/rt8/*.out)
- 7B file: 288 int8 linears (36 blocks x vid/txt x qkv 3072->9216, out 3072->3072, mlp in 3072->12288, out 12288->3072),
  all `{"convrot": true, "convrot_groupsize": 256, "format": "int8_tensorwise"}`, weight_scale F32 [N,1] per channel;
  emb_in/txt_in/vid_in/vid_out fp16. (r3_header.out)
- ComfyUI path: MixedPrecisionOps.Linear, int8_tensorwise quantize_input=False -> weight_only_quant -> F.linear on
  QuantizedTensor -> ck tensor/int8.py _handle_int8_linear_tensorwise -> torch.ops.comfy_kitchen.int8_linear -> cuda
  backend int8_linear: convrot rowwise act quant, then on Turing: n>=2k or m<=128 -> cutlass_turing_int8_dequant (fused),
  else cuBLASLt cublas_gemm_int8 (int32) + dequantize_int8_linear. (cuda_init.py 2125-2420, 352-354)
- Prod chunk 21/1 -> 6 latent frames x 90x160 tokens = 86400 vid tokens + 58 txt; MLP chunked by 8192 tokens.
- Journal: 1 sampler step per chunk 13.35-13.53 s (11.46 last, shorter), weights via dynamic VRAM (7944 MB staged).
- Prior bench 06.12 (bench_k2.gpu0.log): ck.int8_linear 81-110 TOPS at M=16384/32768 shapes; torch._int_mm 24 TOPS
  (B row-major); fp16 61-66 TF.

## Update 2026-12-08 19:10Z — ready for the GPU window (nothing run on GPU by me)
- Built: rt8_peak.cu (md5 23834be6...) -> /data/ep01/ops4k/RT8/rt8_peak.cubin (3d216409..., 40 IMMA / 40 HMMA, 0 spill).
- rt8_bench.py (4b3d3386b249d1294072a21168be1acc), rt8_gate.sh (cd6289f6bea75db5472ba77fd9d0909d), rt8_sig.py
  (96b51e19...) uploaded to /data/ep01/ops4k/RT8/, md5 local == server.
- CPU checks on server (CUDA_VISIBLE_DEVICES=, PYTHONDONTWRITEBYTECODE=1): --dry PASS (704.5 TOP/chunk, attention
  4.37 % of linear FLOP: win 108 windows L 808-868 0.978 TF/block, swin 196 windows L 142-868 18 runs 0.733 TF/block);
  rt8_sig.py SIG ALL OK (all ck/ComfyUI names+signatures, window copy == real ComfyUI functions + negative control,
  blocks 0/1 build+load: 8 int8 linears each); live path choice: qkv/mlp_in/txt -> cutlass_turing_int8_dequant,
  attn_out/mlp_out -> cuBLASLt int32 + dequantize_int8_linear; gate refuses without exactly one card (3 neg cases rc 10);
  no new files under /opt/ai/ComfyUI or comfy_kitchen.
- Prod ComfyUI runs default args (F10); both cards under prod load 1605-1650 MHz, 219-242 W, sw_power_cap Active.
- Spec IMMA ceiling at 1580-1640 MHz = 181-188 TOPS, 60 % = 109-113 TOPS; prior ck 81-110 TOPS -> borderline.
  Max gain estimate 0.08-0.18 s/frame (1.7-3.6 % of shot).
- REPORT.md: the harness refuses report files from a subagent -> report text returned to team-lead in the final message.

## Update 19:30Z — lead: P0 final (KSampler 12.6 % of shot, 0.586 s/frame, pure DiT 12.2 %, 0.33 s/chunk overhead,
KSampler sm median 1620/1710 MHz g0/g1, PCIe rx 281 MB/frame during KSampler). Checked weight streaming (read-only):
- prod: "Using async weight offloading with 2 streams", "DynamicVRAM support detected and enabled", aimdo 0.6.0, pinned
  memory 111920 MB, cudaMallocAsync, VRAM 19941 MB (journal start 17:27:57); PCIe link gen 2 x16 (nvidia-smi cur=max).
- "7944MB Staged" = vbar virtual reservation (model_patcher.py 2078-2120), not residency; per forward
  cast_modules_with_vbar (ops.py 144-284) faults each module, re-copies from pinned host if pages were evicted; modules
  above the vbar watermark always streamed (ops.py 135-140). "prepared" logged once per chunk (17:29:12/:28/:41).
- 490 MB/s x ~13.4 s = ~6.6 GB/chunk = ~79 % of 8.33 GB weights -> YES, most DiT weights re-streamed every chunk
  (estimate, 1 Hz NVML). Floor at ~6-7 GB/s ~1 s/chunk if not overlapped.
- Added phase "pcie" to the bench (pinned/pageable H2D, D2H 512 MiB); rt8_bench.py md5 now fa24aad5c4d6eeb24abd57550e9a5cce
  (server == local), dry PASS. Gate unchanged (cd6289f6...).

## Next
Main agent: `gpuwin.sh --bg N 5 RT8 -- /data/ep01/ops4k/RT8/rt8_gate.sh` (one card, ~2 min, 5 card-min).
Then (resume me): parse /data/ep01/ops4k/RT8/run_<TS>/bench.log + rt8_result.json -> decision by 60 % rule, s/frame,
% of shot, non-compute share of DiT (block estimate vs 13.4 s journal) for RT1/RT2; if own kernel: sketch + gates.

## Update 21:20 local / ~19:20Z+ — WINDOW DONE, DECISION MADE (step c)
Window g0 RT8_20261208T190603Z, run 19:09:11-19:09:56Z (0.77 card-min), Xid 0, bench md5 fa24aad5 (pcie version).
All 5 phases ran (peak 9.4 s, pcie 3.1, gemm 21.9, epi 0.4, block 6.3). Data: tve/rt8/win1/ (copy of run_20261208T190911Z).
- R0: IMMA 195.9 TOPS at 1755 MHz under cap (1993 ops/clk/SM, 97 % spec), 225.2 TOPS uncapped 1965 MHz (2047);
  HMMA 98.9 TF cap / 112.2 TF uncapped (1009/1020 ops/clk/SM = full rate). PCIe pinned H2D 6.78 GB/s.
- GEMM (prod shapes, real weights, ~1500-1550 MHz under cap): ck pure 117-123 TOPS = 69-73 % clock-matched;
  cuBLASLt via torch._int_mm the same (67-73 %); weighted GEMM path incl. dequant 115.1 TOPS = 68 % clock-matched,
  63-65 % of ceiling at 1580-1640 MHz, 58.8 % only vs register-only peak at 1755 MHz (not like-for-like).
- Epilogue bit-exact formulas: fused no-bias (acc*xs)*ws; fused+bias fma = addcmul(b,acc*xs,ws); cuBLAS dequant
  (acc*xs)*ws+b; int32 exact (cuBLASLt == _int_mm == fp64); corrupted-weight neg control PASS on all 3 paths.
- Block (corrected -6.2 ms HtoD artifact): 313/306 ms; 36 blocks = 11.14 s vs prod pure DiT ~13.1 s/chunk.
- DECISION: NO own IMMA GEMM kernel (>= 60 % at matched clock); max gain 0.04-0.07 s/frame (0.9-1.5 % of shot).
- Gate FAILs = bench design (RoPE buffer on CPU -> HtoD; PATH criterion by time) -> fixed in rt8_bench.py
  (md5 ce928d0b909cd990049186d636dfad27, server == local, dry PASS, NOT GPU-tested); ERR-143836/143837.
- No rerun needed. Final report sent as text to team-lead.

## STATUS: DONE / ACCEPTED (2026-12-08 ~19:20Z+)
Team-lead accepted the decision "no own IMMA GEMM kernel" after recomputing from raw window data
(qkv 119.8 TOPS = 70.5 % of measured ceiling at 1522 MHz, 68.6 % vs spec). Report saved by the main agent:
tve/wp/RT8/REPORT.md; acceptance: tve/wp/RT8/LEAD-ACCEPT.md. No rerun. Package closed; executor does not touch GPU.
Open (optional, only on request): GPU check of fixed bench gates (rt8_bench.py md5 ce928d0b...).
