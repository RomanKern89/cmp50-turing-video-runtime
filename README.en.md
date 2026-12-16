# CMP 50HX Turing Runtime

[Русская версия](README.md)

**Makes AI video and image models run fast on NVIDIA CMP 50HX, a former mining card.**
It installs on top of a regular ComfyUI. Video detail upscaling (SeedVR2, 720p → 1440p) is about 2.5 times faster with the
same model, and a MiniMax H3 step takes 42 s instead of 515 s.

## Why it exists

The CMP 50HX is cheap, and it carries an almost complete TU102 chip with 20 GB of memory. AI software is written for newer
cards, so on the CMP it runs at a fraction of what the card can do:

| Problem | What happens | What this project does |
|---|---|---|
| No bf16 on the card | Software silently falls back to fp32: 10.7 TFLOPS instead of ~70 | Computes in fp16 and guards against overflow |
| Generic convolutions (cuDNN) | Over half of the time goes to encoding and decoding frames (VAE) | Own convolution kernel for this chip |
| Intermediate data travels to host memory and back | The card waits for PCIe | Keeps the data on the card |
| Part of the frame processing runs on the CPU | The card idles | Moves that work to the card |
| No hardware video encoder | The card waits for the CPU to write the file | Hands raw frames to a separate process and takes the next shot |

## Results

Measured on a CMP 50HX at its 225 W limit, per card.

| Task | Before | After | Date |
|---|---|---|---|
| SeedVR2 **7B**, 720p → 1440p, with interpolation to 60 fps | 8.6 s per frame | **3.4 s** per frame | 8–9 Dec 2026 |
| Same with the RT3 package, one 68-frame shot | 242 s | **219 s** | 9 Dec 2026 |
| SeedVR2 **3B**, 81–89 frames, no interpolation | 347 s (89 frames) | **≈ 255 s** (81 frames), 279 s (89 frames) | 16 Dec 2026 |
| MiniMax H3, 1344×768, 124 frames | 515 s per step | **42 s** per step | 6 Dec 2026 |
| Wan 2.2, 1280×720, 81 frames, 4 steps | 997 s | **457 s** | 6 Dec 2026 |

For comparison, an RTX 3090 with stock ComfyUI takes 696 s on the same 89-frame SeedVR2 3B shot. This is not a strict
comparison: the 3090 used 512 tiles, the CMP 1024.

Where the last two come from:

- **H3:** our `Cmp50HalfSafe` node, int8 weights and the INT8 attention of [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen).
  With our node and exact attention alone a step takes 100 s.
- **Wan:** entirely the INT8 attention of comfy-kitchen. There is no Wan-specific code here yet.

## Does it change the picture?

| Part | Accuracy |
|---|---|
| TVE convolution kernels v5 and v6 | v6 = v5 = v4, **bit for bit** |
| RT3 (frames on the card) | **Bit for bit** equal to stock ComfyUI: 0 of 188,006,400 bytes differ on 17 frames at 1440p; the control with a shifted frame gave 146 million |
| VAE cache on the card | Lossy packing of the cache is switched off, so the result is closer to exact but not bit-equal to the old one |
| Folded upsamplers (RT6) | Not bit-equal. ≥ 63 dB PSNR against the previous master, invisible by eye; closer to fp32 than before |
| `Cmp50HalfSafe` for H3 | 1.0–1.6 % error against fp32. About 10 % with INT8 attention: same scene, different phase of motion |

## How it works

```mermaid
flowchart LR
  A[720p video] --> B[Lanczos upscale<br/>on the card, RT3]
  B --> C[VAE encode<br/>own TVE kernel]
  C --> D[SeedVR2<br/>int8, 1 step]
  D --> E[VAE decode<br/>TVE + RT6]
  E --> F[Colour, 60 fps<br/>on the card, RT3]
  F --> G[Raw frames<br/>in memory, S2]
  G --> H[ProRes writing<br/>in a separate process]
```

**1. Safe fp16 (`Cmp50HalfSafe`).** fp16 cannot hold numbers above 65504, and newer models exceed that, which gives a black
frame. The node divides the input of a block by a power of two, computes fast in fp16 and multiplies the result back. Dividing
by a power of two loses no precision. If a number still does not fit, the node raises the divisor, recomputes the block and
remembers the value. Sums and norms stay in fp32.

**2. Own convolution kernel (TVE).** Written in CUDA for Turing tensor cores. A 3×3×3 convolution runs in one pass together with
the residual sum, without intermediate copies. Kernel v6 reaches 61–70 TFLOPS. Before this work the whole VAE ran at 17–20, mostly
because its cache was moved over PCIe, not because of the convolution itself. Unsupported shapes fall back to cuDNN.

**3. Folded upsamplers (RT6).** The decoder used to enlarge a frame and then convolve it. Mathematically one convolution on the
small frame does the same: 21 % less arithmetic in the decoder.

**4. Frames on the card (RT3).** Upscaling, tile blending, colour correction, frame interpolation and rounding run on the card,
reproducing the original algorithms to the bit.

**5. Encoding outside the graph (S2).** ComfyUI dumps raw frames to memory and is free at once. Another process encodes them.

**6. Qwen-Image in fp16 (`Cmp50QwenSafe`).** Stock ComfyUI runs this model in fp32, because fp16 gives NaN. The node does three things:
it keeps the multiplications inside safe limits, like `Cmp50HalfSafe`; it subtracts the common mean from the attention keys before rounding
(the answer does not change, and the error of the first step drops four times); it adds the LoRA as a separate branch instead of adding it to rounded
weights. GGUF weights are unpacked by our own kernel.
The cast to fp16, the scale, the bias, the LoRA and GELU are fused into kernels that go through memory once; the answer does not change by a single bit.

| Qwen-Image 2512, Q5_K_M, 1664×928, 8 steps | Stock, fp32 | With the node |
|---|---|---|
| All 8 steps | 123.1 s | 31.7 s (×3.9) |
| One step | 15.5 s | 3.7 s |
| Error of step 1 / 2 / 8 against fp32 | – | 1.3 % / 0.8 % / 0.2 % |

In a regular ComfyUI graph an image takes 32–33 s including decoding, against 126 s without the node; the very first one, with model loading, about 50 s.

Where to put the node: GGUF loader → LoRA → `Cmp50QwenSafe` → `ModelSamplingAuraFlow` → KSampler. The variables of `cmp50.env` are needed:
without them the node works but is slower, without its own unpacking kernel and the LoRA branch.

Run log: `tve/qwen/q1f_cmp50hx_20261216.log`. The picture is not pixel-identical to fp32: small background details differ, the composition,
the face and the sign are the same.

**7. The limit.** The card sits at its 225 W cap 78 % of the time, and the cap cannot be raised. Speed comes from doing less
work, not from overclocking. We estimate another 20–30 % is left in SeedVR2.

## What it touches

- **Two ComfyUI files are patched:** `comfy/ldm/seedvr/vae.py` and `constants.py`. The installer keeps copies.
- **Added:** nodes in `custom_nodes/cmp50_turing`, kernels in `comfy/ldm/seedvr/`, and `cmp50.env`.
- **Faster without changing a graph** (once `cmp50.env` is loaded): anything that uses the SeedVR2 VAE.
- **Needs a node in the graph:** H3 (`Cmp50HalfSafe`), frames on the card (`Cmp50RT3…`), raw dump (`Cmp50ProResRaw`).
- **Not touched:** other models, the driver, the firmware, the clocks.
- **Memory:** 2560×1440 with 1024 tiles needs a 20 GB card.
- **Updating ComfyUI** may restore the stock `vae.py`. Roll back before an update and check compatibility after it.

## Installation

**Required:** Linux, a Turing card (`sm_75`), ComfyUI at commit `bb878b9` (v0.43.0-27), PyTorch 2.11 with CUDA 13, ffmpeg.
Tested on the CMP 50HX only. A stock CMP 50HX has its compute speed heavily limited and has to be unlocked first:
[cmp50hx-unlock](https://github.com/RomanKern89/cmp50hx-unlock).

```bash
# 1. The right ComfyUI version
git clone https://github.com/comfyanonymous/ComfyUI && cd ComfyUI && git checkout bb878b9 && cd ..

# 2. This project
git clone https://github.com/RomanKern89/cmp50-turing-video-runtime
cd cmp50-turing-video-runtime

# 3. Show what would change. Writes nothing
python3 install.py --comfy ../ComfyUI --check

# 4. Install
python3 install.py --comfy ../ComfyUI

# 5. Switch it on and start ComfyUI
cd ../ComfyUI
set -a; . ./cmp50.env; set +a
python main.py --port 8188
```

For a systemd service add `EnvironmentFile=/path/ComfyUI/cmp50.env`.

With two cards, run one ComfyUI per card (`CUDA_VISIBLE_DEVICES=0` and `1`, different ports) and hand out shots in turn. Cards do
not exchange data directly.

**How to tell that it works.** While SeedVR2 runs, the ComfyUI log shows:

```
CMP50 TVE UPFOLD on: upfold-1 round=sum kernel=True
CMP50 TVE RT6 dispatcher rt6-dispatch-1: v6 on ...
CMP50 TVE RT6 calls {'v6': ..., 'v5': ...}
```

**Rollback:** `python3 install.py --comfy ../ComfyUI --rollback`, then restart ComfyUI.

If SeedVR2 stops with `failed to open libnvrtc-builtins.so.13.0`, add `site-packages/nvidia/cu13/lib` of your Python environment
to `LD_LIBRARY_PATH`.

## First run

Download the models from [Comfy-Org/SeedVR2](https://huggingface.co/Comfy-Org/SeedVR2): `seedvr2_3b_int8_convrot.safetensors` (or 7B)
to `models/diffusion_models`, `seedvr2_ema_vae_fp16.safetensors` to `models/vae`. Then:

```bash
python3 examples/sr_upscale.py --comfy /path/ComfyUI --url http://127.0.0.1:8188 in.mp4 out.mov
```

A 1280×720 clip becomes a 2560×1440 ProRes with added detail. Audio is not copied. Split clips longer than about 100 frames into
shots first: the raw frames have to fit into `/dev/shm`.

Tip: the 3B model sometimes draws a fine grid on motion-blurred areas. In our clips we mix its result half and half with a plain
upscale: the detail stays and the grid mostly disappears.

## Nodes

| Node | What it does |
|---|---|
| `Cmp50HalfSafe` | Safe fp16 for MiniMax H3. Other models pass through unchanged |
| `Cmp50RT3ImageScaleBy` | Lanczos on the card, bit-equal to Pillow |
| `Cmp50RT3VAEEncodeTiled`, `Cmp50RT3VAEDecodeTiled` | Tiled VAE with blending on the card |
| `Cmp50RT3Tail` | Colour correction, RIFE interpolation and frame dump in one pass |
| `Cmp50ProResRaw` | Dumps raw 16-bit frames to `/dev/shm/cmp50sr` |
| `Cmp50VaeTurbo`, `Cmp50LatentDump`, `Cmp50RT3Probe`, `Cmp50RT3DumpStock` | Measurements and checks |
| `Cmp50QwenSafe` | Safe fp16 for Qwen-Image 2512: 32 s per image instead of 123 s (8 Lightning steps) |

## Environment variables

| Variable | Value | Meaning |
|---|---|---|
| `CMP50_TVE` | `1` | Own convolution kernels |
| `CMP50_TVE6` | `1` / `0` | Kernel v6 for large frames, or v5 only |
| `CMP50_TVE6_MIN_PIXELS` | `10000` | Frame size from which v6 is used; v5 is faster on small ones |
| `CMP50_TVE_UPFOLD` | `1` | Folded upsamplers |
| `SEEDVR2_RESIDENT` | `1` | The VAE cache stays on the card |
| `SEEDVR2_CACHE_QUANT_BYTES` | a large number | Do not pack the cache |
| `CMP50_QWEN_GGUF_KERNEL` | `1` | Qwen-Image: our own GGUF unpacking kernel, bit-identical to the stock code |
| `CMP50_QWEN_LORA_BRANCH` | `1` | Qwen-Image: LoRA as a side branch, no precision loss; +1.1 GB of card memory |
| `CMP50_QWEN_FUSED` | `1` | Qwen-Image: fused elementwise kernels, bit-identical to the node without them, 0.6 s less per step |
| `CMP50_RAW_ROOTS` | `/dev/shm/cmp50sr` | Where raw frames may be written |

Without these variables the patched `vae.py` behaves like the stock one.

## What not to do

- **Do not use `--fast fp16_accumulation`.** On Turing the convolution fails with `Xid 43` and the ComfyUI process dies.
- **Do not overclock without checking.** At 2010 MHz and a +240 offset we got 6 silent calculation errors in 4 minutes: the picture
  changed, no error was reported. We run 1970 MHz and +200.
- **Do not copy data directly between cards.** On our server it arrived corrupted without an error.
- **Do not expect much from a custom int8 kernel for SeedVR2.** The existing ones reach 67–73 % of the card's limit; the gain would
  be at most 1.6 %.

## Not tested

- Other Turing cards (RTX 2080 Ti, Quadro RTX, T4): the kernels are built for `sm_75` and should load, but we have not run them.
- Cards of other generations: the prebuilt kernels will not load.
- Other ComfyUI versions. The installer refuses them; `--force` overrides that at your own risk.
- `Cmp50QwenSafe` on a card with Qwen-Image-Edit, CFG, a mask or a batch larger than one: all of that was tested on the CPU only.

Tested: installing into a clean ComfyUI `bb878b9` gives a `vae.py` byte-identical to the one running on our cards; all 11 nodes
load; rollback restores the original files.

## Repository layout

| Path | What it is |
|---|---|
| `install.py` | Install, check, roll back |
| `runtime/` | Prebuilt kernels and their loaders, used by the installer |
| `comfy_nodes/cmp50_turing/` | ComfyUI nodes |
| `examples/` | Usage example |
| `tve/tve_conv_v5.cu`, `tve/rt6/tve_conv_v6.cu` | Kernel sources |
| `tve/tve_patch.py`, `tve/rt6/fold_patch.py`, `tve/rt3/rt3_patch.py` | The `vae.py` edits, step by step |
| `tve/wp/*/REPORT.md` | Detailed reports with measurements and negative controls (in Russian) |
| `tve/qwen/` | Source of the GGUF kernel, tests of the Qwen-Image node and the log of the card run |
| `ops/`, the rest of `tve/` | Test scripts from our server. Their paths are ours; not needed for installation |

Building the kernels yourself (CUDA 12.8, g++-13) gives the same machine code as the prebuilt files:

```bash
nvcc -ccbin g++-13 -O3 -arch=sm_75 -cubin -o runtime/tve_conv_v5.cubin tve/tve_conv_v5.cu
nvcc -ccbin g++-13 -O3 -arch=sm_75 -cubin -o runtime/tve_conv_v6.cubin tve/rt6/tve_conv_v6.cu
```

## Next

1. Qwen-Image: break down where the remaining 3.7 s of a step go.
2. Wan 2.2: attention takes two thirds of a step; speed it up and guard against black tiles.
3. One command for the whole chain: images, video, detail, interpolation, master.

## Third-party code

The project patches files of [ComfyUI](https://github.com/comfyanonymous/ComfyUI) (GPL-3.0). `tve/ref`, `tve/wp/*/ref`, `tve/wp/*/src`
and `tve/rt8/src` hold copies of ComfyUI and comfy-kitchen (Apache-2.0) files needed by the tests; they stay under the licences
of their authors.
