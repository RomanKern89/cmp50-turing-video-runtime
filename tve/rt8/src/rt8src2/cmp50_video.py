#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cmp50-video: shot pipeline for lmserver (2x CMP 50HX, sm_75) on top of the ComfyUI workers.

Workers: comfyui@0 -> GPU0 :8188, comfyui@1 -> GPU1 :8189 (--gpu auto picks an idle one).
A shot is ONE ComfyUI graph: generation -> [SeedVR2 upscale] -> [RIFE interpolation] -> ProRes 4444 master (.mov),
frames never leave the GPU worker in between, so there is no generational loss. The master is then encoded once
with libx264 on the CPU (CMP 50HX has no NVENC: "No capable devices found").

Engines
  wan      Wan2.2 I2V A14B Q8_0 GGUF + lightx2v 4-step LoRA, INT8 attention, 16 fps, needs a start image
  wan-t2v  Wan2.2 T2V A14B Q6_K GGUF + lightx2v 4-step LoRA, INT8 attention, 16 fps
  h3       MiniMax H3 pruned int8_convrot + turbo 8-step LoRA (6 steps, res_multistep, as the official template),
           Cmp50HalfSafe (FP32 residual + FP16 tensor cores) + INT8 attention, 24 fps + audio
           (measured 1344x768x124: 42 s/step INT8 attention, 100 s/step SDPA; ComfyUI default FP32 515 s/step)
           licence: MiniMax H3 forbids use/display of outputs in the USA/EU/UK/KR without a separate licence
Keyframe   FLUX.2 klein 4B distilled, 4 steps
Upscale    SeedVR2 3B/7B int8_convrot, x2 (one step)
Interp     RIFE 4.26, integer multiplier

usage (as root on lmserver):
  cmp50-video keyframe --prompt "..." [--w 1280 --h 720] [--seed N] [--gpu auto|0|1] --out DIR
  cmp50-video shot --engine wan|wan-t2v|h3 --prompt "..." [--image key.png | --keyframe-prompt "..."]
                   [--seconds 5] [--w 1280 --h 720] [--seed N] [--gpu auto|0|1] [--upscale none|3b|7b] [--vae-tile 1024|512|full]
                   [--interp 0|2|3|4|5] [--fps 0|N] [--h3-steps 6] [--attn int8|sdpa] [--crf 16] --out DIR
  cmp50-video encode --src master.mov [--fps N] [--crf 16] --out DIR
Every stage prints "STAGE <name> <seconds>s <file>"; DIR gets job.json, master.mov and final.mp4.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
COMFY_IN = "/opt/ai/ComfyUI/input"
COMFY_OUT = "/data/comfy-out/%d"
NEG = "blurry, low quality, distorted, jpeg artifacts, watermark, text, logo, static frame, deformed, flicker, shaky camera"


class G:
    """Tiny ComfyUI API graph builder: add() returns the node id; out(id, slot) makes a link."""

    def __init__(self):
        self.nodes = {}
        self.n = 0

    def add(self, cls, **inputs):
        self.n += 1
        nid = str(self.n)
        self.nodes[nid] = {"class_type": cls, "inputs": inputs}
        return nid

    @staticmethod
    def out(nid, slot=0):
        return [nid, slot]


# ---------------------------------------------------------------- generation stages (return IMAGE link [, AUDIO link], fps)

def add_keyframe(g, prompt, w, h, seed):
    unet = g.add("UNETLoader", unet_name="flux-2-klein-4b.safetensors", weight_dtype="default")
    clip = g.add("CLIPLoader", clip_name="qwen_3_4b.safetensors", type="flux2")
    vae = g.add("VAELoader", vae_name="flux2-vae.safetensors")
    pos = g.add("CLIPTextEncode", clip=G.out(clip), text=prompt)
    neg = g.add("ConditioningZeroOut", conditioning=G.out(pos))
    guider = g.add("CFGGuider", model=G.out(unet), positive=G.out(pos), negative=G.out(neg), cfg=1.0)
    sig = g.add("Flux2Scheduler", steps=4, width=w, height=h)
    lat = g.add("EmptyFlux2LatentImage", width=w, height=h, batch_size=1)
    smp = g.add("KSamplerSelect", sampler_name="euler")
    noise = g.add("RandomNoise", noise_seed=seed)
    s = g.add("SamplerCustomAdvanced", noise=G.out(noise), guider=G.out(guider), sampler=G.out(smp), sigmas=G.out(sig),
              latent_image=G.out(lat))
    return G.out(g.add("VAEDecode", samples=G.out(s), vae=G.out(vae)))


def add_wan(g, prompt, image, w, h, frames, seed, i2v=True, attn="int8"):
    if i2v:
        hi, lo = "Wan2.2-I2V-A14B-HighNoise-Q8_0.gguf", "Wan2.2-I2V-A14B-LowNoise-Q8_0.gguf"
        lhi, llo = "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors", "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"
    else:
        hi, lo = "Wan2.2-T2V-A14B-HighNoise-Q6_K.gguf", "Wan2.2-T2V-A14B-LowNoise-Q6_K.gguf"
        lhi, llo = ("wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors",
                    "wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors")
    models = []
    for unet, lora in ((hi, lhi), (lo, llo)):
        m = g.add("UnetLoaderGGUF", unet_name=unet)
        m = g.add("LoraLoaderModelOnly", model=G.out(m), lora_name=lora, strength_model=1.0)
        if attn == "int8":
            m = g.add("ModelAttentionBackend", model=G.out(m), attention="comfy kitchen attention")
        models.append(g.add("ModelSamplingSD3", model=G.out(m), shift=5.0))
    clip = g.add("CLIPLoaderGGUF", clip_name="umt5-xxl-encoder-Q4_K_M.gguf", type="wan")
    pos = g.add("CLIPTextEncode", clip=G.out(clip), text=prompt)
    neg = g.add("CLIPTextEncode", clip=G.out(clip), text=NEG)
    vae = g.add("VAELoader", vae_name="wan_2.1_vae.safetensors")
    if i2v:
        img = g.add("LoadImage", image=image)
        cond = g.add("WanImageToVideo", positive=G.out(pos), negative=G.out(neg), vae=G.out(vae), width=w, height=h,
                     length=frames, batch_size=1, start_image=G.out(img))
        p, n, lat = G.out(cond, 0), G.out(cond, 1), G.out(cond, 2)
    else:
        lat = G.out(g.add("EmptyHunyuanLatentVideo", width=w, height=h, length=frames, batch_size=1))
        p, n = G.out(pos), G.out(neg)
    k1 = g.add("KSamplerAdvanced", model=G.out(models[0]), add_noise="enable", noise_seed=seed, steps=4, cfg=1.0,
               sampler_name="euler", scheduler="simple", positive=p, negative=n, latent_image=lat,
               start_at_step=0, end_at_step=2, return_with_leftover_noise="enable")
    k2 = g.add("KSamplerAdvanced", model=G.out(models[1]), add_noise="disable", noise_seed=seed, steps=4, cfg=1.0,
               sampler_name="euler", scheduler="simple", positive=p, negative=n, latent_image=G.out(k1),
               start_at_step=2, end_at_step=10000, return_with_leftover_noise="disable")
    img = g.add("VAEDecodeTiled", samples=G.out(k2), vae=G.out(vae), tile_size=512, overlap=64, temporal_size=64, temporal_overlap=8)
    return G.out(img), None, 16


def add_h3(g, prompt, image, w, h, frames, seed, steps=6, attn="int8"):
    m = g.add("UNETLoader", unet_name="minimax_h3_fl2va_pruned_int8_convrot.safetensors", weight_dtype="default")
    m = g.add("LoraLoaderModelOnly", model=G.out(m), strength_model=1.0,
              lora_name="minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors")
    m = g.add("Cmp50HalfSafe", model=G.out(m), mode="fp16-safe", check_finite=True)
    if attn == "int8":
        m = g.add("ModelAttentionBackend", model=G.out(m), attention="comfy kitchen attention")
    clip = g.add("CLIPLoaderGGUF", clip_name="qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf", type="minimax")
    vae = g.add("VAELoader", vae_name="minimax_h3_video_vae_fp16.safetensors")
    avae = g.add("VAELoader", vae_name="minimax_h3_audio_vae_fp32.safetensors")
    inp = dict(clip=G.out(clip), vae=G.out(vae), prompt=prompt, width=w, height=h, length=frames)
    if image:
        inp["first_frame"] = G.out(g.add("LoadImage", image=image))
    cond = g.add("MiniMaxH3ImageToVideo", **inp)
    guider = g.add("BasicGuider", model=G.out(m), conditioning=G.out(cond, 0))
    smp = g.add("KSamplerSelect", sampler_name="res_multistep")
    sig = g.add("BasicScheduler", model=G.out(m), scheduler="simple", steps=steps, denoise=1.0)
    noise = g.add("RandomNoise", noise_seed=seed)
    s = g.add("SamplerCustomAdvanced", noise=G.out(noise), guider=G.out(guider), sampler=G.out(smp), sigmas=G.out(sig),
              latent_image=G.out(cond, 1))
    img = g.add("VAEDecodeTiled", samples=G.out(s), vae=G.out(vae), tile_size=512, overlap=64, temporal_size=32, temporal_overlap=4)
    aud = g.add("VAEDecodeAudio", samples=G.out(s), vae=G.out(avae))
    return G.out(img), G.out(aud), 24


# ---------------------------------------------------------------- post stages (IMAGE -> IMAGE)

def vae_tile_px(mode, w, h):
    """SeedVR2 VAE spatial tile in output pixels (the upscaled frame is 2w x 2h).
    full: one tile per frame - no tile seams and the fastest (2026-12-06, 21 frames 2560x1440: decode 84.6 s,
    encode 36.7 s, peak 14.9 GB); 1024: decode 100.6 s / encode 41.8 s, peak 5.6 GB; 512: 170.5 s / 66.2 s and
    the farthest from the whole-frame reference (encode 38.8 dB vs 41.5 dB for 1024)."""
    if mode == "full":
        return -(-max(2 * w, 2 * h) // 32) * 32
    return int(mode)


def add_upscale(g, images, model, seed, tile=1024):
    unet = {"3b": "seedvr2_3b_int8_convrot.safetensors", "7b": "seedvr2_7b_int8_convrot.safetensors"}[model]
    big = g.add("ImageScaleBy", image=images, upscale_method="lanczos", scale_by=2.0)
    m = g.add("UNETLoader", unet_name=unet, weight_dtype="default")
    vae = g.add("VAELoader", vae_name="seedvr2_ema_vae_fp16.safetensors")
    pre = g.add("SeedVR2Preprocess", resized_images=G.out(big))
    enc = g.add("VAEEncodeTiled", pixels=G.out(pre), vae=G.out(vae), tile_size=tile, overlap=128, temporal_size=64, temporal_overlap=8)
    ch = g.add("SeedVR2TemporalChunk", latent=G.out(enc), temporal_overlap=0, chunking_mode="auto")
    cond = g.add("SeedVR2Conditioning", model=G.out(m), vae_conditioning=G.out(ch))
    ks = g.add("KSampler", model=G.out(m), seed=seed, steps=1, cfg=1.0, sampler_name="euler", scheduler="simple",
               positive=G.out(cond, 0), negative=G.out(cond, 1), latent_image=G.out(ch), denoise=1.0)
    mg = g.add("SeedVR2TemporalMerge", latents=G.out(ks), temporal_overlap=G.out(ch, 1))
    dec = g.add("VAEDecodeTiled", samples=G.out(mg), vae=G.out(vae), tile_size=tile, overlap=128, temporal_size=64, temporal_overlap=8)
    return G.out(g.add("SeedVR2PostProcessing", images=G.out(dec), original_resized_images=G.out(big),
                       color_correction_method="lab"))


def add_interp(g, images, mult, model="rife_v4.26.safetensors"):
    m = g.add("FrameInterpolationModelLoader", model_name=model)
    return G.out(g.add("FrameInterpolate", interp_model=G.out(m), images=images, multiplier=mult))


def add_master(g, images, audio, fps, prefix):
    v = dict(images=images, fps=float(fps))
    if audio is not None:
        v["audio"] = audio
    vid = g.add("CreateVideo", **v)
    g.add("SaveVideo", video=G.out(vid), filename_prefix=prefix, format="auto", **{"format.codec": "prores"})


# ---------------------------------------------------------------- runner

def pick_gpu(want):
    if want in ("0", "1"):
        return int(want)
    best = None
    for gpu in (0, 1):
        try:
            q = json.loads(urllib.request.urlopen("http://127.0.0.1:%d/queue" % (8188 + gpu), timeout=5).read())
        except Exception:  # noqa: BLE001
            continue
        load = len(q.get("queue_running", [])) + len(q.get("queue_pending", []))
        if best is None or load < best[0]:
            best = (load, gpu)
    if best is None:
        raise SystemExit("no ComfyUI worker answers on :8188/:8189 (studio-cards take?)")
    return best[1]


def free_worker(srv):
    """Unload models on the worker before a new job. Without it a second H3 job on the same card ran out of VRAM in the
    text encoder (Qwen3-VL 32B, ~15 GB) while the previous H3 weights were still resident (measured 2026-12-06)."""
    req = urllib.request.Request(srv + "/free", data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
                                 headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=30).read()
    q = json.loads(urllib.request.urlopen(srv + "/queue", timeout=10).read())
    if not q.get("queue_running") and not q.get("queue_pending"):
        time.sleep(5)   # idle worker: let it consume the flag before our prompt can be dequeued


def _queued(srv, pid):
    """True while the prompt is running or pending on the worker."""
    q = json.loads(urllib.request.urlopen(srv + "/queue", timeout=30).read())
    return any(item[1] == pid for key in ("queue_running", "queue_pending") for item in q.get(key, []))


def run_graph(gpu, graph, timeout=14400):
    srv = "http://127.0.0.1:%d" % (8188 + gpu)
    free_worker(srv)
    req = urllib.request.Request(srv + "/prompt", data=json.dumps({"prompt": graph}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        pid = json.loads(urllib.request.urlopen(req, timeout=60).read())["prompt_id"]
    except urllib.error.HTTPError as e:
        raise SystemExit("ComfyUI rejected the graph: %s" % e.read().decode("utf-8", "replace")[:3000])
    t0 = time.time()
    # 2026-12-08 (PERF-PROGRAM S1.1): /history is polled every 0.5 s (was 3 s = 1.5 s of idle wait per graph on
    # average). The full /queue is still read at most every 3 s, and the prompt counts as lost only after it has been
    # neither queued nor in the history for 6 s - the same as the former three checks 3 s apart. ComfyUI moves a
    # finished prompt from the running set to the history under one mutex (execution.PromptQueue.task_done), so a
    # history check and the next queue check can straddle the move at most once, and the next poll then finds it.
    poll, queue_every, lost_after = 0.5, 3.0, 6.0
    lost_since, down_since, next_queue = None, None, 0.0
    while time.time() - t0 < timeout:
        time.sleep(poll)
        try:
            h = json.loads(urllib.request.urlopen(srv + "/history/" + pid, timeout=30).read())
        except Exception:  # noqa: BLE001
            down_since = down_since or time.time()
            if time.time() - down_since > 180:
                raise SystemExit("GPU%d worker has not answered for 180 s (crashed?); prompt %s lost. "
                                 "See: journalctl -u comfyui@%d" % (gpu, pid, gpu))
            continue
        down_since = None
        if pid not in h:
            # a worker that crashed and was restarted by systemd has neither the prompt in its queue
            # nor in its history: without this check the wait would last the whole timeout
            now = time.time()
            if now < next_queue:
                continue
            next_queue = now + queue_every
            try:
                lost_since = None if _queued(srv, pid) else (lost_since or now)
            except Exception:  # noqa: BLE001
                lost_since = None
            if lost_since is not None and now - lost_since >= lost_after:
                raise SystemExit("GPU%d worker lost prompt %s (not queued, no history): the worker crashed or was "
                                 "restarted. See: journalctl -u comfyui@%d" % (gpu, pid, gpu))
            continue
        st = h[pid].get("status", {})
        if st.get("status_str") != "success":
            for m in st.get("messages", []):
                if m[0] == "execution_error":
                    raise SystemExit("ComfyUI error in %s: %s" % (m[1].get("node_type"), str(m[1].get("exception_message"))[:1500]))
            raise SystemExit("ComfyUI run failed: %s" % st)
        files = []
        for v in h[pid].get("outputs", {}).values():
            for items in v.values():
                if isinstance(items, list):
                    for it in items:
                        if isinstance(it, dict) and "filename" in it:
                            files.append(os.path.join(COMFY_OUT % gpu, it.get("subfolder", ""), it["filename"]))
        return files, time.time() - t0
    raise SystemExit("timeout after %ds (prompt %s still queued/running on GPU%d)" % (timeout, pid, gpu))


def to_input(path, tag):
    os.makedirs(os.path.join(COMFY_IN, "cmp50v"), exist_ok=True)
    name = "cmp50v/%s_%s" % (tag, os.path.basename(path))
    shutil.copy2(path, os.path.join(COMFY_IN, name))
    return name


def stage(name, gpu, graph, out_dir, exts):
    files, sec = run_graph(gpu, graph)
    src = [f for f in files if f.lower().endswith(exts)]
    if not src:
        raise SystemExit("stage %s produced no %s file: %s" % (name, exts, files))
    dst = os.path.join(out_dir, name + os.path.splitext(src[0])[1].lower())
    shutil.copy2(src[0], dst)
    print("STAGE %s %.1fs GPU%d %s" % (name, sec, gpu, dst), flush=True)
    return dst


def frames_for(engine, seconds):
    if engine == "h3":
        k = max(1, round((seconds * 24 - 5) / 17))
        return 17 * k + 5            # H3 wants 17k+5 frames at 24 fps
    k = max(1, round((seconds * 16 - 1) / 4))
    return 4 * k + 1                 # Wan wants 4k+1 frames at 16 fps


def probe_fps(src):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                          "-of", "csv=p=0", src], capture_output=True, text=True, check=True).stdout.strip()
    num, den = out.split("/")
    return float(num) / float(den)


def encode(src, out_dir, fps=0, crf=16):
    """One CPU encode of the ProRes master. fps>0 only as an exact integer decimation (no duplicated frames)."""
    dst = os.path.join(out_dir, "final.mp4")
    vf = []
    if fps:
        sfps = probe_fps(src)
        ratio = sfps / fps
        if abs(ratio - round(ratio)) > 1e-6 or round(ratio) < 1:
            raise SystemExit("--fps %s is not an integer divisor of the master rate %.3f (would duplicate frames)" % (fps, sfps))
        if round(ratio) > 1:
            vf = ["-vf", "fps=%s" % fps]
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", src] + vf + ["-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
                                                             "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                                                             "-c:a", "aac", "-b:a", "256k", dst]
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print("STAGE encode %.1fs CPU %s" % (time.time() - t0, dst), flush=True)
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["keyframe", "shot", "encode"])
    ap.add_argument("--prompt", default="")
    ap.add_argument("--engine", choices=["wan", "wan-t2v", "h3"], default="wan")
    ap.add_argument("--image", default="")
    ap.add_argument("--keyframe-prompt", default="")
    ap.add_argument("--src", default="")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--w", type=int, default=1280)
    ap.add_argument("--h", type=int, default=720)
    ap.add_argument("--seed", type=int, default=int(time.time()) % 1000000)
    ap.add_argument("--gpu", default="auto", choices=["auto", "0", "1"])
    ap.add_argument("--upscale", choices=["none", "3b", "7b"], default="none")
    ap.add_argument("--vae-tile", default="1024", choices=["512", "1024", "full"],
                    help="SeedVR2 VAE tile: full = whole frame (fastest, no seams, ~15 GB VRAM at 1440p), 1024 = default")
    ap.add_argument("--interp", type=int, default=0, choices=[0, 2, 3, 4, 5])
    ap.add_argument("--fps", type=float, default=0, help="final fps, exact integer decimation of the master only")
    ap.add_argument("--h3-steps", type=int, default=6)
    ap.add_argument("--attn", choices=["int8", "sdpa"], default="int8",
                    help="int8 = comfy-kitchen INT8 attention (x2.4-2.7 faster, same look); sdpa = FP16 SDPA (max precision)")
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "encode":
        encode(a.src, a.out, a.fps, a.crf)
        return
    if not a.prompt:
        raise SystemExit("--prompt is required")
    gpu = pick_gpu(a.gpu)
    tag = "%d_%d" % (int(time.time()), a.seed)
    json.dump(dict(vars(a), gpu_used=gpu), open(os.path.join(a.out, "job.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    key = a.image
    if a.cmd == "keyframe" or a.keyframe_prompt:
        g = G()
        img = add_keyframe(g, a.prompt if a.cmd == "keyframe" else a.keyframe_prompt, a.w, a.h, a.seed)
        g.add("SaveImage", images=img, filename_prefix="cmp50v/" + tag + "_key")
        key = stage("keyframe", gpu, g.nodes, a.out, (".png",))
        if a.cmd == "keyframe":
            return
    if a.engine == "wan" and not key:
        raise SystemExit("--engine wan (I2V) needs --image or --keyframe-prompt; use --engine wan-t2v for text only")
    img_in = to_input(key, tag) if key else ""
    frames = frames_for("h3" if a.engine == "h3" else "wan", a.seconds)
    g = G()
    if a.engine == "h3":
        images, audio, fps = add_h3(g, a.prompt, img_in, a.w, a.h, frames, a.seed, a.h3_steps, a.attn)
    else:
        images, audio, fps = add_wan(g, a.prompt, img_in, a.w, a.h, frames, a.seed, i2v=(a.engine == "wan"), attn=a.attn)
    if a.upscale != "none":
        images = add_upscale(g, images, a.upscale, a.seed, vae_tile_px(a.vae_tile, a.w, a.h))
    if a.interp:
        images = add_interp(g, images, a.interp)
        fps *= a.interp
    add_master(g, images, audio, fps, "cmp50v/" + tag + "_master")
    master = stage("master", gpu, g.nodes, a.out, (".mov", ".mp4"))
    encode(master, a.out, a.fps, a.crf)


if __name__ == "__main__":
    main()
