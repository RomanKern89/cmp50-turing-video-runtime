"""RT3 GPU gate driver: ONE render of the prod SR window graph on the dev ComfyUI (:8190), stock or RT3 variant.

usage: rt3_gate_run.py stock|rt3 SHOT GATE_DIR RAW_BASE [--len L] [--hash] [--timeout S]

The graph is the one sr4k.py builds (LoadVideo -> GetVideoComponents -> ImageFromBatch(window) -> cmp50_video.add_upscale
-> manual DiT chunk from prod4k_chunk.txt -> add_interp x3), with sr4k.py's window rule and chunk law taken from the prod
sr4k.py itself (ast), and these changes:
  both:  input = a copy of master.mov in the dev output dir (LoadVideo "rt3gate/NNN.mov [output]");
         Cmp50RT3Probe after the upscale and after the VAE decode (per-frame sha256, strides, node stats, peak memory);
         instead of CreateVideo + SaveVideo the master is dumped raw (uint16, the SaveVideo expression):
  stock: ... FrameInterpolate -> Cmp50RT3DumpStock (stock quantization on the CPU)   [--hash: + Probe after PostProcessing]
  rt3:   ImageScaleBy, VAEEncodeTiled, VAEDecodeTiled -> the Cmp50RT3 nodes; PostProcessing + FrameInterpolate +
         quantization -> Cmp50RT3Tail (same raw format)                               [--hash: verify_hashes=True]
Per-node times come from the websocket events of our own client id; card load / memory from `nvidia-smi -lms 500` on
the GPU that holds the dev process's CUDA context; CPU from /proc/<dev pid>/stat. Writes GATE_DIR/run_<variant>.json.
"""
import argparse
import ast
import asyncio
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
import uuid

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
PORT = int(os.environ.get("RT3_GATE_PORT", "8190"))
URL = "http://127.0.0.1:%d" % PORT
SR4K = os.environ.get("RT3_GATE_SR4K", "/home/lmserver/mf1207/sr4k.py")
CVP = "/data/studio-video/bin/cmp50_video.py"
PLAN = "/data/ep01/edit_plan.json"
CHUNKF = "/home/lmserver/mf1207/prod4k_chunk.txt"
PIDF = "/data/ep01/gpuwin/devcomfy.pid"
INPUT_SUB = "rt3gate"
CLK = os.sysconf("SC_CLK_TCK")


def say(*a):
    print(time.strftime("%H:%M:%S", time.gmtime()), "[rt3run]", *a, flush=True)


def load_cv():
    spec = importlib.util.spec_from_file_location("cv", CVP)
    cv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cv)
    return cv


def load_sr4k_rules():
    """MARGIN, MIN_CHUNK, node_chunks, even_chunks exactly as in the prod sr4k.py (its main loop is not run)."""
    src = open(SR4K, encoding="utf-8").read()
    ns = {}
    for n in ast.parse(src).body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("MARGIN", "MIN_CHUNK") for t in n.targets):
            exec(compile(ast.Module([n], []), SR4K, "exec"), ns)
        elif isinstance(n, ast.FunctionDef) and n.name in ("node_chunks", "even_chunks"):
            exec(compile(ast.Module([n], []), SR4K, "exec"), ns)
    for k in ("MARGIN", "MIN_CHUNK", "node_chunks", "even_chunks"):
        if k not in ns:
            raise SystemExit("prod sr4k.py has no %s" % k)
    return ns


def get_json(path, timeout=30):
    return json.loads(urllib.request.urlopen(URL + path, timeout=timeout).read())


def build(cv, rules, variant, key, s0, s1, chunk, raw_base, gate_dir, hash_):
    g = cv.G()
    vid = g.add("LoadVideo", file="%s/%s.mov [output]" % (INPUT_SUB, key))
    comp = g.add("GetVideoComponents", video=cv.G.out(vid))
    cut = g.add("ImageFromBatch", image=cv.G.out(comp, 0), batch_index=s0, length=s1 - s0)
    up = cv.add_upscale(g, cv.G.out(cut), "7b", 7, cv.vae_tile_px("1024", 1280, 720))
    info = {"chunk": chunk}
    if chunk != "auto":
        f, ov = (chunk.split("/") + ["0"])[:2]
        fpc, ovl, sizes = rules["even_chunks"](s1 - s0, int(f), int(ov))
        nodes = [x for x in g.nodes.values() if x["class_type"] == "SeedVR2TemporalChunk"]
        if len(nodes) != 1:
            raise SystemExit("expected one SeedVR2TemporalChunk node, found %d" % len(nodes))
        nodes[0]["inputs"].update({"chunking_mode": "manual", "chunking_mode.frames_per_chunk": fpc,
                                   "temporal_overlap": ovl})
        info.update(frames_per_chunk=fpc, overlap=ovl, latent_sizes=sizes)
    img = cv.add_interp(g, up, 3)
    ids = {}
    for nid, n in g.nodes.items():
        ids.setdefault(n["class_type"], []).append(nid)

    def one(c):
        if len(ids.get(c, [])) != 1:
            raise SystemExit("graph: expected one %s, found %s" % (c, ids.get(c)))
        return ids[c][0]

    big, enc, dec = one("ImageScaleBy"), one("VAEEncodeTiled"), one("VAEDecodeTiled")
    pp, fi, fil = one("SeedVR2PostProcessing"), one("FrameInterpolate"), one("FrameInterpolationModelLoader")
    if img != [fi, 0]:
        raise SystemExit("graph: add_interp output %s is not FrameInterpolate %s" % (img, fi))
    probe = lambda src, tag: g.add("Cmp50RT3Probe", images=cv.G.out(src), tag="%s_%s" % (variant, tag), out_dir=gate_dir)
    if variant == "stock":
        probe(big, "up")
        probe(dec, "dec")
        if hash_:
            probe(pp, "post")
        g.add("Cmp50RT3DumpStock", images=img, fps=60.0, path=raw_base + "_stock")
    else:
        g.nodes[big]["class_type"] = "Cmp50RT3ImageScaleBy"
        g.nodes[enc]["class_type"] = "Cmp50RT3VAEEncodeTiled"
        g.nodes[dec]["class_type"] = "Cmp50RT3VAEDecodeTiled"
        del g.nodes[pp]
        del g.nodes[fi]
        probe(big, "up")
        probe(dec, "dec")
        g.add("Cmp50RT3Tail", images=cv.G.out(dec), original_resized_images=cv.G.out(big), interp_model=cv.G.out(fil),
              multiplier=3, fps=60.0, path=raw_base + "_rt3", verify_hashes=bool(hash_))
        for nid, n in g.nodes.items():
            for v in n["inputs"].values():
                if isinstance(v, list) and len(v) == 2 and v[0] in (pp, fi):
                    raise SystemExit("graph: node %s still links to a removed node %s" % (nid, v))
    return g.nodes, info


def dev_pid():
    p = open(PIDF).read().split()[0]
    cmd = open("/proc/%s/cmdline" % p, "rb").read().replace(b"\0", b" ").decode("utf-8", "replace")
    if "--port %d" % PORT not in cmd:
        raise SystemExit("pid %s from %s is not the :%d ComfyUI (%s)" % (p, PIDF, PORT, cmd[:200]))
    return int(p)


def gpu_uuid_of(pid):
    out = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                                  text=True, timeout=30)
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2 and parts[1] == str(pid):
            return parts[0]
    raise SystemExit("dev pid %d has no CUDA context (nvidia-smi compute apps: %s)" % (pid, out.strip()[:300]))


class Samplers:
    """nvidia-smi -lms 500 (card), compute-apps every 1 s (dev process memory), /proc/<pid>/stat every 0.5 s (CPU)."""

    def __init__(self, uuid_, pid):
        self.pid, self.stop = pid, threading.Event()
        self.card, self.pmem, self.cpu = [], [], []
        self.smi = subprocess.Popen(["nvidia-smi", "-i", uuid_, "--query-gpu=utilization.gpu,memory.used,memory.total,"
                                     "power.draw,clocks.sm", "--format=csv,noheader,nounits", "-lms", "500"],
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.th = [threading.Thread(target=f, daemon=True) for f in (self._card, self._pmem, self._cpu)]
        for t in self.th:
            t.start()

    def _card(self):
        for line in self.smi.stdout:
            try:
                u, m, tot, pw, clk = [x.strip() for x in line.split(",")]
                self.card.append((time.monotonic(), float(u), float(m), float(tot),
                                  float(pw) if pw not in ("[N/A]", "N/A") else -1.0, float(clk)))
            except ValueError:
                pass
            if self.stop.is_set():
                return

    def _pmem(self):
        while not self.stop.is_set():
            try:
                out = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                               "--format=csv,noheader,nounits"], text=True, timeout=10)
                for line in out.splitlines():
                    p, m = [x.strip() for x in line.split(",")]
                    if p == str(self.pid):
                        self.pmem.append((time.monotonic(), float(m)))
            except Exception:  # noqa: BLE001
                pass
            self.stop.wait(1.0)

    def _cpu(self):
        while not self.stop.is_set():
            try:
                f = open("/proc/%d/stat" % self.pid).read().rsplit(")", 1)[1].split()
                self.cpu.append((time.monotonic(), int(f[11]) + int(f[12])))
            except Exception:  # noqa: BLE001
                pass
            self.stop.wait(0.5)

    def close(self):
        self.stop.set()
        self.smi.terminate()
        try:
            self.smi.wait(5)
        except subprocess.TimeoutExpired:
            self.smi.kill()
        for t in self.th:
            t.join(5)


def summarize(s, t0, t1):
    c = [x for x in s.card if t0 <= x[0] <= t1]
    pm = [x[1] for x in s.pmem if t0 <= x[0] <= t1]
    cp = [x for x in s.cpu if t0 - 0.5 <= x[0] <= t1 + 0.5]
    r = {"samples": len(c)}
    if c:
        r.update(util_mean=round(sum(x[1] for x in c) / len(c), 1), util_max=max(x[1] for x in c),
                 mem_max_mib=max(x[2] for x in c), mem_total_mib=max(x[3] for x in c), power_mean=round(sum(x[4] for x in c) / len(c), 1),
                 sm_clock_mean=round(sum(x[5] for x in c) / len(c)))
    if pm:
        r["proc_mem_max_mib"] = max(pm)
    if len(cp) >= 2 and cp[-1][0] > cp[0][0]:
        r["cpu_pct"] = round(100.0 * (cp[-1][1] - cp[0][1]) / CLK / (cp[-1][0] - cp[0][0]), 1)
    return r


async def run_prompt(graph, timeout):
    import aiohttp
    cid = "rt3gate-" + uuid.uuid4().hex
    ev = []
    pid = None
    async with aiohttp.ClientSession() as s:
        async with s.ws_connect("%s/ws?clientId=%s" % (URL, cid), max_msg_size=0, heartbeat=30) as ws:
            async with s.post(URL + "/prompt", json={"prompt": graph, "client_id": cid}) as r:
                body = await r.json(content_type=None)
                if r.status != 200 or "prompt_id" not in body:
                    raise SystemExit("ComfyUI rejected the graph: %s" % json.dumps(body)[:3000])
                pid = body["prompt_id"]
            t_post = time.monotonic()
            ev.append((t_post, "posted", {}))
            while True:
                left = t_post + timeout - time.monotonic()
                if left <= 0:
                    urllib.request.urlopen(urllib.request.Request(URL + "/interrupt", data=b"{}"), timeout=10).read()
                    ev.append((time.monotonic(), "timeout", {}))
                    break
                try:
                    msg = await ws.receive(timeout=min(left, 30))
                except asyncio.TimeoutError:
                    continue
                if msg.type == aiohttp.WSMsgType.TEXT:
                    d = json.loads(msg.data)
                    typ, data = d.get("type"), d.get("data") or {}
                    if data.get("prompt_id") not in (None, pid):
                        continue
                    if typ in ("execution_start", "execution_cached", "executing", "executed", "execution_success",
                               "execution_error", "execution_interrupted"):
                        keep = {k: data.get(k) for k in ("node", "nodes", "node_type", "exception_message",
                                                          "exception_type") if k in data}
                        if typ == "executed":
                            keep["output"] = data.get("output")
                        ev.append((time.monotonic(), typ, keep))
                    if typ in ("execution_success", "execution_error", "execution_interrupted"):
                        break
                    if typ == "executing" and data.get("node") is None and data.get("prompt_id") == pid:
                        break
                elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    ev.append((time.monotonic(), "ws_closed", {}))
                    break
    return pid, ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=("stock", "rt3"))
    ap.add_argument("shot")
    ap.add_argument("gate_dir")
    ap.add_argument("raw_base")
    ap.add_argument("--len", type=int, default=0)
    ap.add_argument("--hash", action="store_true")
    ap.add_argument("--timeout", type=float, default=3000)
    ap.add_argument("--dry", action="store_true", help="build and save the graph only (no ComfyUI, no GPU)")
    a = ap.parse_args()
    key = "%03d" % int(a.shot)
    cv, rules = load_cv(), load_sr4k_rules()
    plan = json.load(open(PLAN, encoding="utf-8"))
    if key not in plan:
        raise SystemExit("no plan for %s" % key)
    m = "/data/ep01/wan/%s/master.mov" % key
    nb = int(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v", "-count_packets", "-show_entries",
                                      "stream=nb_read_packets", "-of", "csv=p=0", m]).strip())
    pa, pb = plan[key]
    s0, s1 = max(0, pa - rules["MARGIN"]), min(nb, pb + rules["MARGIN"])
    if a.len:
        s1 = min(s1, s0 + a.len)
    chunk = (open(CHUNKF).read().strip() if os.path.exists(CHUNKF) else "auto") or "auto"
    graph, cinfo = build(cv, rules, a.variant, key, s0, s1, chunk, a.raw_base, a.gate_dir, a.hash)
    classes = sorted({n["class_type"] for n in graph.values()})
    if a.dry:
        json.dump(graph, open(os.path.join(a.gate_dir, "graph_%s.json" % a.variant), "w"), indent=1)
        say("DRY %s %s window [%d,%d) %d frames (nb %d, plan %s), chunk %s, %d nodes: %s" % (
            a.variant, key, s0, s1, s1 - s0, nb, [pa, pb], cinfo, len(graph), ", ".join(classes)))
        return 0
    missing = [c for c in classes if c not in get_json("/object_info/%s" % c)]
    if missing:
        raise SystemExit("dev ComfyUI does not know %s" % missing)
    json.dump(graph, open(os.path.join(a.gate_dir, "graph_%s.json" % a.variant), "w"), indent=1)
    pid_dev = dev_pid()
    gu = gpu_uuid_of(pid_dev)
    say("%s %s window [%d,%d) %d frames, chunk %s, dev pid %d on %s" % (a.variant, key, s0, s1, s1 - s0, cinfo, pid_dev, gu))
    smp = Samplers(gu, pid_dev)
    time.sleep(1.5)
    t_start = time.monotonic()
    try:
        prompt_id, ev = asyncio.run(run_prompt(graph, a.timeout))
    finally:
        t_end = time.monotonic()
        time.sleep(1.0)
        smp.close()
    hist = {}
    try:
        hist = get_json("/history/%s" % prompt_id).get(prompt_id, {})
    except Exception as e:  # noqa: BLE001
        say("history unreadable: %r" % e)
    status = (hist.get("status") or {}).get("status_str")
    # per-node intervals: from each 'executing' event to the next one
    exe = [(t, d.get("node")) for t, typ, d in ev if typ == "executing"]
    end_t = next((t for t, typ, _ in ev if typ in ("execution_success", "execution_error", "execution_interrupted",
                                                    "timeout", "ws_closed")), t_end)
    nodes = []
    for i, (t, nid) in enumerate(exe):
        if nid is None:
            continue
        t1 = exe[i + 1][0] if i + 1 < len(exe) else end_t
        rec = {"id": nid, "class": graph.get(nid, {}).get("class_type"), "start_s": round(t - t_start, 3),
               "dur_s": round(t1 - t, 3)}
        rec.update(summarize(smp, t, t1))
        nodes.append(rec)
    cached = [n for t, typ, d in ev if typ == "execution_cached" for n in (d.get("nodes") or [])]
    errors = [d for t, typ, d in ev if typ in ("execution_error", "execution_interrupted", "timeout", "ws_closed")]
    first = [x for x in smp.card if x[0] <= t_start]
    baseline = {"card_mem_mib": first[-1][2], "card_total_mib": first[-1][3]} if first else {}
    res = {"variant": a.variant, "shot": key, "window": [s0, s1], "frames": s1 - s0, "nb": nb, "plan": [pa, pb],
           "baseline_before_post": baseline,
           "chunk": cinfo, "prompt_id": prompt_id, "status": status, "errors": errors, "cached": cached,
           "wall_s": round(end_t - t_start, 3), "nodes": nodes, "whole": summarize(smp, t_start, end_t),
           "dev_pid": pid_dev, "gpu_uuid": gu, "raw_base": a.raw_base, "hash": a.hash,
           "sr4k": SR4K, "cmp50_video": CVP,
           "events": [(round(t - t_start, 3), typ, d) for t, typ, d in ev]}
    json.dump(res, open(os.path.join(a.gate_dir, "run_%s.json" % a.variant), "w"), indent=1)
    for n in nodes:
        say("  %-28s %8.2fs util %5s%% card mem %6s MiB proc mem %6s MiB cpu %6s%%" % (
            n["class"], n["dur_s"], n.get("util_mean"), n.get("mem_max_mib"), n.get("proc_mem_max_mib"), n.get("cpu_pct")))
    say("%s %s: status %s, %.1fs, %d nodes, %d cached, errors %s" % (a.variant, key, status, res["wall_s"], len(nodes),
                                                                     len(cached), json.dumps(errors)[:800]))
    return 0 if status == "success" and not errors else 1


if __name__ == "__main__":
    sys.exit(main())
