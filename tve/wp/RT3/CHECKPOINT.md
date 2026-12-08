# RT3 checkpoint (исполнитель Opus 5.5, пакет RT3+RT4 «кадры на карте»)

## 18:45Z 2026-12-08
- Прочитаны BRIEF-COMMON, COMMON-RULES, RUNTIME-DRIVER-PLAN (1.2, 3.1-3.3), TURING-VAE-ENGINE-PLAN, PERF-PROGRAM п.5.
- Серверный каталог `/data/ep01/ops4k/RT3/` создан (sudo, владелец lmserver). Копии исходников прод-дерева (только чтение)
  в `tve/wp/RT3/ref/` (md5 совпадают с /opt/ai/ComfyUI): nodes.py ae29cd8a, comfy/utils.py 0974d2b4, comfy/sd.py bc49646f,
  model_management 36e8d69a, seedvr/vae.py 22b1da26 (= tve/ref/vae_live.py), nodes_seedvr c4e7a460, color_fix ed29f577,
  nodes_frame_interpolation 210332ca, video_types 10b51adf, nodes_video 13f539c3.
- Версии на сервере: PIL 13.0.0, numpy 2.5.4, torch 2.11.0+cu130. CPU E5-2696 v3 18c/36t, ОЗУ 121 ГБ (71 доступно).
- Прод: SR4K_CHUNK=21/1, воркеры env CMP50_TVE=1 SEEDVR2_RESIDENT=1 expandable_segments.
- ПК: CUDA-torch есть в `C:/Users/ONYX/miniconda3/envs/dronecv/python.exe` (torch 2.5.1+cu121) — для лёгких проверок 3070.
- Следующий шаг: таблица фактов (a), затем rt3_patch.py (склейка на карте), rt3_lanczos.py, хвост LAB+RIFE+квант.

## 18:58Z 2026-12-08 (после сброса лимита 18:50Z)
- Факты (a) собраны: переходы хост<->карта по узлам (sd.py _decode_tiled_owned/_encode_tiled_owned, tiled_vae склейка на CPU
  в fp32, PostProcessing LAB per-frame .to(cuda)/.to(cpu), RIFE per-frame fp16 туда / fp32 обратно, SaveVideo квант CPU).
  P0 partial: 4.649 с/кадр окна; decode 2.074 (GPU 99 %), encode 0.815, KSampler 0.587, SaveVideo 0.748, RIFE 0.161,
  post 0.132, lanczos 0.109 (GPU 0 %, CPU 162 %). Оценка выигрыша RT3 ~0.2-0.3 с/кадр (честно: decode уже 99 % GPU).
- Решения дизайна: склейка на карте — потоковая финализация клеток в исходном порядке плиток (память: запас ~0.4 ГБ при
  пике 19.5), веса/рампы считаются на CPU как в оригинале и переносятся; деление — тензор/тензор (не скаляр: CUDA
  умножает на обратное). Lanczos — целочисленная копия Pillow Resample.c (PRECISION_BITS 22, коэффициенты в double).
- Ведущий 18:50Z: SR детерминирован (008 151/151 framemd5) => ворота RT3 при сохранённом порядке операций — ПОЛНОЕ совпадение.
- Следующий шаг: rt3_core.py (lanczos/квант) + CPU-тест против PIL 13 на сервере; затем tve/rt3/rt3_patch.py.

## 19:26Z 2026-12-08
- rt3_core.py (comfy_nodes/cmp50_turing): Pillow LANCZOS int32 replica + quant_u8/u8_to_f32/quant_u16 + PinnedStager.
  CPU gate on server (PIL 13.0.0, torch 2.11): image_scale_lanczos == stock ImageScaleBy bit+stride on 6 real 040 frames
  (rgb24/255 and rgb48/65535 floats) + 7 synthetic cases; negative controls caught (coef +1 -> 1 element of 66M differs).
  Log /data/ep01/ops4k/RT3/logs/test_lanczos_cpu_20261208T190853Z.log.
- tve/rt3/rt3_blend_block.py + rt3_patch.py: patch applies to live vae.py (22b1da26 -> af15c40e) and V1 output
  (3cbe8236 -> 2f2104f1); reverse transform reproduces both inputs byte for byte. Block md5 b2c950e3 (may change).
- test_blend_cpu.py: stock tiled_vae extracted from the live vae.py; bitwise equal on 11 cases (decode/encode, prod
  geometry, park modes, tchunk, processed, batch 2, fp32), negative controls (1 px tile shift, 1 ulp weight, reverse
  order, reciprocal division, bad tile shape -> fallback) caught. Server log test_blend_cpu_20261208T191715Z.log.
  Same test on RTX 3070 (--cuda, stub VAE on card, pinned stager): all PASS bitwise.
- Next: rt3_nodes.py (Lanczos node, Decode node processed fp32, Tail post-LAB+RIFE+quant16), tests, GPU gate script.

## 19:36Z 2026-12-08
- rt3_nodes.py (comfy_nodes/cmp50_turing, md5 7e848d69): Cmp50RT3ImageScaleBy, Cmp50RT3VAEEncodeTiled,
  Cmp50RT3VAEDecodeTiled (rt3=True, rt3_out=processed), Cmp50RT3Tail (LAB+RIFE+quant16 -> S2 raw .rgb48+.json),
  Cmp50RT3DumpStock (stock quant reference), Cmp50RT3Probe (sha256 per frame + peak mem). register() for __init__.py.
- Found + fixed: stock LAB content frame has strides (HW,HW,W,1) (infer_dense_strides of the non-dense slice), plain
  .contiguous() gives (3HW,HW,W,1) -> tail now builds content/style with the stock strides (meta replay
  stock_lab_frame_strides). Verified vs real .to("cuda") on 3070 for 4 layouts. RIFE input type is INTERP_MODEL.
  RawWriter: O_BINARY (Windows text mode broke bytes on PC). Lanczos table cache key normalized (cuda -> cuda:0).
  PinnedStager direct path only for contiguous pinned dst+src.
- test_tail_cpu.py (server, real ComfyUI modules, CPU): 6 cases bitwise (post sha, out float, u16, layouts) + 5 neg
  controls detected + RawWriter checks. Log test_tail_cpu_20261208T193505Z.log RESULT PASS.
- check_3070.py (PC, torch 2.5.1): strides replay, fp32->fp16 CPU==CUDA==cross-device, quant_u16 CUDA==numpy
  (all u16 boundaries), lanczos CUDA==CPU, stager 7.9 GB/s (pageable 6.1), RawWriter.put_gpu bytes. RESULT PASS.
  Log tve/wp/RT3/logs/check_3070_20261208T193431Z.log.
- Block md5 still b2c950e3 = server; patch outputs regenerated identical (af15c40e, 2f2104f1).
- test_lanczos_cpu rerun on final core b462d139: PASS (logs/test_lanczos_cpu_20261208T193518Z.log).
- Next: GPU gate script (gpuwin+devcomfy, stock vs RT3 graph, 040 + long shot), REPORT.md.

## 19:56Z 2026-12-08
- Blend block default park mode -> "all" (open strip cells parked in pinned host memory after each tile, stock VRAM
  peak; "next" keeps ~T x 1.5 MB per open cell on the card). Block md5 e33fc277. Patch outputs regenerated:
  vae_live_rt3.py b7bc8a39 (= server preflight output, same md5), vae_v1_rt3.py 8e6d4d3a.
- test_blend_cpu rerun on server (17 PASS incl. park all/next/none, 4 neg controls) log test_blend_cpu_20261208T194738Z;
  on 3070 --quick --cuda PASS (logs/test_blend_3070_20261208T194752Z.log).
- GPU gate written: tve/rt3/rt3_gate.sh (04e8e233), rt3_gate_run.py (44c26193), rt3_bw.py (4505c865),
  rt3_verdict.py (ef3d7004), rt3_gate_init.py (58df2736). Uploaded to /data/ep01/ops4k/RT3/{rt3_gate.sh,code/}.
  Preflight (RT3_GATE_PREFLIGHT=1, mock dev tree, CPU): PASS, install+restore md5 verified, graphs 19/17 nodes.
- test_gate_cpu.py: mock ComfyUI (aiohttp) + real rt3_nodes Probe/RawWriter: driver timing/caching/foreign events OK,
  verdict PASS on equal outputs, 10 negative controls each FAIL exactly the expected check, 1 positive control.
  Log test_gate_cpu_20261208T195302Z.log RESULT PASS.
- rt3_nodes.py now 68a3ed58 (probe records device/pinned). test_tail_cpu rerun in progress.
- Next: REPORT.md, message to team-lead with GPU window commands.
