#!/usr/bin/env python3
"""Adds detail to one clip with SeedVR2 (x2) through the CMP 50HX nodes. Standard library + ffmpeg, run on the ComfyUI host.

  python3 sr_upscale.py --comfy /opt/ComfyUI --url http://127.0.0.1:8188 in.mp4 out.mov

1280x720 -> 2560x1440. The card part ends with a raw 16 bit dump in /dev/shm (about 22 MB a frame at 1440p), ffmpeg then
writes ProRes 4444. Input longer than about 100 frames: split it into shots first, the dump must fit into /dev/shm.
"""
import argparse
import json
import subprocess
import time
import urllib.request
import uuid
from pathlib import Path

RAW = Path("/dev/shm/cmp50sr")   # the node writes only here (CMP50_RAW_ROOTS changes it)


def graph(video: str, raw: str, a: argparse.Namespace, fps: float) -> dict:
    n = lambda kind, **i: {"class_type": kind, "inputs": i}
    tile = {"tile_size": a.tile, "overlap": 128, "temporal_size": 64, "temporal_overlap": 8}
    return {
        "1": n("LoadVideo", file=video),
        "2": n("GetVideoComponents", video=["1", 0]),
        "3": n("Cmp50RT3ImageScaleBy", image=["2", 0], upscale_method="lanczos", scale_by=2.0),
        "4": n("SeedVR2Preprocess", resized_images=["3", 0]),
        "5": n("VAELoader", vae_name=a.vae),
        "6": n("Cmp50RT3VAEEncodeTiled", pixels=["4", 0], vae=["5", 0], **tile),
        "7": n("UNETLoader", unet_name=a.model, weight_dtype="default"),
        "8": n("SeedVR2TemporalChunk", latent=["6", 0], temporal_overlap=a.chunk_overlap, chunking_mode="manual",
               **{"chunking_mode.frames_per_chunk": a.chunk}),
        "9": n("SeedVR2Conditioning", model=["7", 0], vae_conditioning=["8", 0]),
        "10": n("KSampler", model=["7", 0], positive=["9", 0], negative=["9", 1], latent_image=["8", 0], seed=a.seed, steps=1,
                cfg=1.0, sampler_name="euler", scheduler="simple", denoise=1.0),
        "11": n("SeedVR2TemporalMerge", latents=["10", 0], temporal_overlap=["8", 1]),
        "12": n("Cmp50RT3VAEDecodeTiled", samples=["11", 0], vae=["5", 0], **tile),
        "13": n("SeedVR2PostProcessing", images=["12", 0], original_resized_images=["3", 0], color_correction_method="lab"),
        "14": n("Cmp50ProResRaw", images=["13", 0], fps=fps, path=raw),
    }


def call(url: str, data: dict | None = None) -> dict:
    req = urllib.request.Request(url, json.dumps(data).encode() if data else None, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path, help="*.mov")
    ap.add_argument("--comfy", required=True, type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:8188", help="one ComfyUI process per card")
    ap.add_argument("--model", default="seedvr2_3b_int8_convrot.safetensors")
    ap.add_argument("--vae", default="seedvr2_ema_vae_fp16.safetensors")
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--chunk", type=int, default=13, help="frames per DiT chunk, 4n+1; fixed, so that runs are repeatable")
    ap.add_argument("--chunk-overlap", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    job = f"sr_{uuid.uuid4().hex[:8]}"
    video = a.comfy / "input" / f"{job}.mkv"
    raw = RAW / job
    RAW.mkdir(exist_ok=True)
    t = time.time()
    try:
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(a.src), "-an", "-vf", "format=gbrp", "-c:v", "libx264rgb",
                        "-qp", "0", "-preset", "ultrafast", str(video)], check=True)
        num, den = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                                            "-of", "csv=p=0", str(video)], text=True).strip().strip(",").split("/")
        pid = call(a.url + "/prompt", {"prompt": graph(video.name, str(raw), a, int(num) / int(den))})["prompt_id"]
        while pid not in (h := call(f"{a.url}/history/{pid}")):
            time.sleep(1)
        if h[pid]["status"]["status_str"] != "success":
            raise SystemExit("ComfyUI: " + json.dumps(h[pid]["status"]["messages"][-1])[:800])
        info = json.loads(Path(f"{raw}.json").read_text())
        when = {m[0]: m[1].get("timestamp", 0) / 1000 for m in h[pid]["status"]["messages"]}
        print(f"card: {info['frames']} frames {info['width']}x{info['height']}, {when['execution_success'] - when['execution_start']:.0f} s without the queue")
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{info['width']}x{info['height']}",
                        "-framerate", f"{num}/{den}", "-i", info["raw"], "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv444p12le,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
                        "-c:v", "prores_ks", "-profile:v", "4444", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                        str(a.out)], check=True)
        print(f"DONE {a.out}, {time.time() - t:.0f} s")
    finally:
        for p in (video, Path(f"{raw}.rgb48"), Path(f"{raw}.json"), Path(f"{raw}.rgb48.part")):
            p.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
