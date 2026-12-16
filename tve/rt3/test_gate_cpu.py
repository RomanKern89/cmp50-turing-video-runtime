"""CPU self-test of the RT3 GPU gate driver (rt3_gate_run.py) and verdict (rt3_verdict.py). No ComfyUI, no GPU.

usage: test_gate_cpu.py CODE_DIR WORK_DIR [SHOT]
1. A mock ComfyUI (aiohttp, 127.0.0.1:18190) speaks the protocol of the real server (execution.py / main.py):
   /object_info/<class>, POST /prompt, /ws?clientId= (execution_start, execution_cached, executing per node, executed for
   output nodes, execution_success, then executing node=None), /history/<id>, /interrupt. Events of a foreign prompt id
   are interleaved and must be ignored. Every node sleeps a known time; the RT3 output nodes really run the CODE_DIR
   rt3_nodes classes on small CPU tensors (Cmp50RT3Probe, Cmp50RT3DumpStock as the raw writer of both variants), so the
   verdict reads files in the real format.
2. rt3_gate_run.main() for "stock" and "rt3" against the mock (dev pid / GPU uuid / nvidia-smi sampler replaced):
   graph accepted, per-node times match the sleeps, cached nodes recorded, foreign events ignored.
3. rt3_verdict.py on the two runs -> RT3_GATE PASS; then negative controls, each must FAIL exactly the expected check:
   raw byte flipped (G_RAW), raw sidecar missing (G_RAW), decode frame hash changed (G_DEC), upscale stride changed (G_UP),
   decode path "stock" (G_PATH), rt3 run status error (G_RUNS), bandwidth bytes corrupt (G_BW), card peak over the
   total (G_MEM), post hashes differ (G_POST).
4. Driver negative control: the mock reports execution_error for the rt3 graph -> main() returns 1, errors recorded.
"""
import asyncio
import copy
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import types

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
CODE, WORK = sys.argv[1], sys.argv[2]
SHOT = sys.argv[3] if len(sys.argv) > 3 else "040"
os.makedirs(WORK, exist_ok=True)
RAWD = os.path.join(WORK, "raw")
os.makedirs(RAWD, exist_ok=True)
os.environ["CMP50_RT3_RAW_ROOTS"] = RAWD
os.environ["RT3_GATE_PORT"] = "18190"
sys.path.insert(0, CODE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from aiohttp import web  # noqa: E402

# comfy.model_management stand-in for rt3_nodes (CPU device; no peaks on CPU)
comfy = types.ModuleType("comfy")
mmod = types.ModuleType("comfy.model_management")
mmod.get_torch_device = lambda: torch.device("cpu")
comfy.model_management = mmod
sys.modules["comfy"] = comfy
sys.modules["comfy.model_management"] = mmod
import rt3_nodes as RN  # noqa: E402
import rt3_gate_run as GR  # noqa: E402

FAILS = []


def ok(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


SLEEP = {"LoadVideo": 0.05, "GetVideoComponents": 0.02, "ImageFromBatch": 0.02, "ImageScaleBy": 0.30,
         "Cmp50RT3ImageScaleBy": 0.10, "SeedVR2Preprocess": 0.05, "VAEEncodeTiled": 0.40, "Cmp50RT3VAEEncodeTiled": 0.35,
         "SeedVR2TemporalChunk": 0.02, "SeedVR2Conditioning": 0.05, "KSampler": 0.50, "SeedVR2TemporalMerge": 0.02,
         "VAEDecodeTiled": 0.80, "Cmp50RT3VAEDecodeTiled": 0.70, "SeedVR2PostProcessing": 0.20,
         "FrameInterpolate": 0.30, "Cmp50RT3DumpStock": 0.0, "Cmp50RT3Tail": 0.0, "Cmp50RT3Probe": 0.0}
CACHED = {"UNETLoader", "VAELoader", "FrameInterpolationModelLoader"}
MOCK = {"fail_rt3": False, "posted": []}


def frames(tag, n=5, h=24, w=40):
    g = torch.Generator().manual_seed(abs(hash(tag)) % (2 ** 31))
    return torch.rand((n, h, w, 3), generator=g, dtype=torch.float32)


def node_work(cls, inputs):
    """What the real output nodes leave on disk, made by the real rt3_nodes classes."""
    if cls == "Cmp50RT3Probe":
        tag = inputs["tag"]
        if tag.endswith("_dec") and tag.startswith("rt3"):
            RN.LAST_STATS.clear()
            RN.LAST_STATS.update({
                "Cmp50RT3ImageScaleBy": {"path": "rt3", "frames": 5, "seconds": 0.1},
                "Cmp50RT3VAEEncodeTiled": {"path": "rt3", "seconds": 0.3, "blend": {"tiles": 6, "blend_s": 0.01}},
                "Cmp50RT3VAEDecodeTiled": {"path": "rt3", "frames": 5, "seconds": 0.7,
                                           "blend": {"tiles": 6, "cells": 15, "park": "all", "run_s": 0.6,
                                                     "blend_s": 0.05, "d2h_bytes": 1e8}}})
        base = tag.split("_", 1)[1]   # up / dec / post: same content in both variants
        RN.Cmp50RT3Probe().run(frames(base, 5 if base != "post" else 5), tag, inputs["out_dir"])
    elif cls in ("Cmp50RT3DumpStock", "Cmp50RT3Tail"):
        RN.Cmp50RT3DumpStock().run(frames("master", 13), inputs["fps"], inputs["path"])
        if cls == "Cmp50RT3Tail" and inputs.get("verify_hashes"):
            json.dump({"post": json.load(open(os.path.join(G_DIR[0], "probe_stock_post.json")))["sha256"]},
                      open(inputs["path"] + ".rt3hash.json", "w"))


G_DIR = [None]


async def h_object_info(req):
    c = req.match_info["c"]
    return web.json_response({c: {"input": {}}} if c in SLEEP or c in CACHED or c.startswith("SeedVR2")
                             or c in ("UNETLoader", "VAELoader") else {})


async def h_prompt(req):
    body = await req.json()
    pid = "p%d" % (len(MOCK["posted"]) + 1)
    MOCK["posted"].append((pid, body))
    return web.json_response({"prompt_id": pid, "number": 1, "node_errors": {}})


async def h_ws(req):
    ws = web.WebSocketResponse()
    await ws.prepare(req)
    while not MOCK["posted"] or MOCK["posted"][-1][0] in MOCK.setdefault("done", set()):
        await asyncio.sleep(0.02)
    pid, body = MOCK["posted"][-1]
    graph = body["prompt"]
    variant = "rt3" if any(n["class_type"] == "Cmp50RT3Tail" for n in graph.values()) else "stock"
    send = lambda t, d: ws.send_str(json.dumps({"type": t, "data": d}))
    await send("status", {"status": {"exec_info": {"queue_remaining": 1}}})
    await send("execution_start", {"prompt_id": pid, "timestamp": 0})
    cached = sorted([k for k, n in graph.items() if n["class_type"] in CACHED], key=int)
    await send("execution_cached", {"nodes": cached, "prompt_id": pid, "timestamp": 0})
    await send("executing", {"node": "99", "display_node": "99", "prompt_id": "foreign"})   # must be ignored
    status = "success"
    for k in sorted(graph, key=int):
        if k in cached:
            continue
        c = graph[k]["class_type"]
        await send("executing", {"node": k, "display_node": k, "prompt_id": pid})
        await asyncio.sleep(SLEEP.get(c, 0.01))
        if MOCK["fail_rt3"] and variant == "rt3" and c == "Cmp50RT3VAEDecodeTiled":
            await send("execution_error", {"prompt_id": pid, "node_id": k, "node_type": c,
                                           "exception_message": "mock OOM", "exception_type": "RuntimeError"})
            status = "error"
            break
        await asyncio.get_running_loop().run_in_executor(None, node_work, c, graph[k]["inputs"])
        if c.startswith("Cmp50RT3") and c in ("Cmp50RT3Probe", "Cmp50RT3DumpStock", "Cmp50RT3Tail"):
            await send("executed", {"node": k, "display_node": k, "output": {"text": ["ok"]}, "prompt_id": pid})
    if status == "success":
        await send("execution_success", {"prompt_id": pid, "timestamp": 0})
    await send("executing", {"node": None, "prompt_id": pid})
    MOCK.setdefault("done", set()).add(pid)
    MOCK.setdefault("status", {})[pid] = status
    await asyncio.sleep(0.2)
    await ws.close()
    return ws


async def h_history(req):
    pid = req.match_info["pid"]
    return web.json_response({pid: {"status": {"status_str": MOCK.get("status", {}).get(pid, "unknown"),
                                               "completed": True}}})


async def h_interrupt(req):
    return web.json_response({})


def serve():
    app = web.Application()
    app.add_routes([web.get("/object_info/{c}", h_object_info), web.post("/prompt", h_prompt), web.get("/ws", h_ws),
                    web.get("/history/{pid}", h_history), web.post("/interrupt", h_interrupt)])
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    runner = web.AppRunner(app)
    loop.run_until_complete(runner.setup())
    loop.run_until_complete(web.TCPSite(runner, "127.0.0.1", 18190).start())
    loop.run_forever()


class FakeSamplers:
    def __init__(self, uuid_, pid):
        self.pid, self.stop = pid, threading.Event()
        self.card, self.pmem, self.cpu = [], [], []
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        i = 0
        while not self.stop.is_set():
            t = time.monotonic()
            self.card.append((t, 50.0 + (i % 3), 9000.0 + i, 20470.0, 120.0, 1970.0))
            self.pmem.append((t, 7000.0 + i))
            f = open("/proc/self/stat").read().rsplit(")", 1)[1].split()
            self.cpu.append((t, int(f[11]) + int(f[12])))
            i += 1
            self.stop.wait(0.05)

    def close(self):
        self.stop.set()
        self.th.join(2)


threading.Thread(target=serve, daemon=True).start()
time.sleep(1.0)
GR.URL = "http://127.0.0.1:18190"
GR.dev_pid = lambda: os.getpid()
GR.gpu_uuid_of = lambda pid: "GPU-mock"
GR.Samplers = FakeSamplers


def drive(variant, gdir, rawb, extra=()):
    G_DIR[0] = gdir
    old = sys.argv
    sys.argv = ["rt3_gate_run.py", variant, SHOT, gdir, rawb, "--len", "5", "--timeout", "60"] + list(extra)
    try:
        return GR.main()
    finally:
        sys.argv = old


def verdict(gdir, rawb, mode="full"):
    r = subprocess.run([sys.executable, "-B", os.path.join(CODE, "rt3_verdict.py"), gdir, rawb, mode], capture_output=True,
                       text=True, timeout=120)
    v = json.load(open(os.path.join(gdir, "verdict.json")))
    fails = sorted(c[0] for c in v["checks"] if c[1] == "FAIL")
    return r.returncode, fails, r.stdout


# ------------------------------------------------------------------ 2. driver against the mock
G = os.path.join(WORK, "gate_ok")
shutil.rmtree(G, ignore_errors=True)
os.makedirs(G)
RAWB = os.path.join(RAWD, "rt3g_test_%s" % SHOT)
json.dump({"d2h_pinned_gbs": 6.0, "d2h_pageable_gbs": 3.0, "pinned_over_pageable_d2h": 2.0, "h2d_pinned_gbs": 6.0,
           "h2d_pageable_gbs": 3.0, "stager_pageable_gbs": 4.0, "d2h_pinned_ok": True, "d2h_pageable_ok": True,
           "h2d_pinned_ok": True, "h2d_pageable_ok": True, "stager_pageable_ok": True}, open(os.path.join(G, "bw.json"), "w"))
rc_s = drive("stock", G, RAWB, ["--hash"])
rc_r = drive("rt3", G, RAWB, ["--hash"])
ok(rc_s == 0 and rc_r == 0, "driver: both mock renders rc 0 (stock %s, rt3 %s)" % (rc_s, rc_r))
rs = json.load(open(os.path.join(G, "run_stock.json")))
rr = json.load(open(os.path.join(G, "run_rt3.json")))
gs = json.load(open(os.path.join(G, "graph_stock.json")))
ok(rs["status"] == "success" and rr["status"] == "success", "driver: history status success (%s, %s)" % (rs["status"], rr["status"]))
ok(len(rs["cached"]) == 3 and len(rr["cached"]) == 3, "driver: 3 cached loaders recorded (%s / %s)" % (rs["cached"], rr["cached"]))
ok(len(rs["nodes"]) == len(gs) - 3 and all(n["id"] in gs for n in rs["nodes"]),
   "driver: one interval per executed node, foreign prompt ignored (%d of %d graph nodes)" % (len(rs["nodes"]), len(gs)))
bad = []
for r in (rs, rr):
    for n in r["nodes"]:
        want = SLEEP.get(n["class"], 0.01)
        if n["class"] not in ("Cmp50RT3Probe", "Cmp50RT3DumpStock", "Cmp50RT3Tail") and not (want - 0.02 <= n["dur_s"] <= want + 0.15):
            bad.append((n["class"], want, n["dur_s"]))
ok(not bad, "driver: node intervals match the mock sleeps within +-0.15 s %s" % (bad[:4] if bad else ""))
ok(rs["frames"] == 5 and rs["window"][1] - rs["window"][0] == 5, "driver: --len caps the window (%s)" % rs["window"])
ok(rs["whole"].get("util_mean") is not None and rs["whole"].get("proc_mem_max_mib") and "cpu_pct" in rs["whole"],
   "driver: card/process/cpu samples summarized (%s)" % rs["whole"])
ok(rs.get("baseline_before_post", {}).get("card_total_mib") == 20470.0, "driver: baseline before the post recorded (%s)"
   % rs.get("baseline_before_post"))

# ------------------------------------------------------------------ 3. verdict + negative controls
rc, fails, out = verdict(G, RAWB)
print("\n".join("    " + x for x in out.strip().splitlines()[-14:]))
ok(rc == 0 and not fails and out.strip().splitlines()[-1].startswith("RT3_GATE PASS"),
   "verdict: identical outputs -> PASS (rc %d, fails %s)" % (rc, fails))


def variant_case(name, expect, mutate, mode="full"):
    d = os.path.join(WORK, "neg_" + name)
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(G, d)
    rb = os.path.join(RAWD, "neg_%s_%s" % (name, SHOT))
    for v in ("stock", "rt3"):
        side = json.load(open(RAWB + "_%s.json" % v))
        shutil.copyfile(side["raw"], rb + "_%s.rgb48" % v)
        side["raw"] = rb + "_%s.rgb48" % v
        json.dump(side, open(rb + "_%s.json" % v, "w"))
    if os.path.exists(RAWB + "_rt3.rt3hash.json"):
        shutil.copyfile(RAWB + "_rt3.rt3hash.json", rb + "_rt3.rt3hash.json")
    mutate(d, rb)
    rc_, f_, out_ = verdict(d, rb, mode)
    last = out_.strip().splitlines()[-1] if out_.strip() else ""
    if expect:
        ok(rc_ == 1 and f_ == expect and last.startswith("RT3_GATE FAIL"),
           "negative control %-16s -> FAIL %s (got rc %d fails %s)" % (name, expect, rc_, f_))
    else:
        ok(rc_ == 0 and not f_ and last.startswith("RT3_GATE PASS"),
           "positive control %-16s -> PASS (got rc %d fails %s)" % (name, rc_, f_))
    for v in ("stock", "rt3"):
        for ext in (".rgb48", ".json", ".rt3hash.json"):
            if os.path.exists(rb + "_" + v + ext):
                os.remove(rb + "_" + v + ext)
    return last


def jedit(path, fn):
    o = json.load(open(path))
    fn(o)
    json.dump(o, open(path, "w"))


def flip_raw(d, rb):
    with open(rb + "_rt3.rgb48", "r+b") as f:
        f.seek(5 * 24 * 40 * 6 + 1001)
        b = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([b[0] ^ 0x01]))


variant_case("raw_byte", ["G_RAW"], flip_raw)
variant_case("raw_missing", ["G_RAW"], lambda d, rb: os.remove(rb + "_rt3.json"))
variant_case("dec_hash", ["G_DEC"], lambda d, rb: jedit(os.path.join(d, "probe_rt3_dec.json"),
                                                         lambda o: o["sha256"].__setitem__(2, "0" * 64)))
variant_case("up_stride", ["G_UP"], lambda d, rb: jedit(os.path.join(d, "probe_rt3_up.json"),
                                                         lambda o: o.__setitem__("stride", [1, 2, 3, 4])))
variant_case("path_stock", ["G_PATH"], lambda d, rb: jedit(os.path.join(d, "probe_rt3_dec.json"),
                                                           lambda o: o["stats"]["Cmp50RT3VAEDecodeTiled"].__setitem__("path", "stock")))
last_ = variant_case("run_error", ["G_RUNS"], lambda d, rb: jedit(os.path.join(d, "run_rt3.json"),
                                                                  lambda o: o.__setitem__("status", "error")))
ok("times n/a" in last_ and "s/frame" not in last_, "failed run -> no speed numbers in the last line: %s" % last_[:160])
variant_case("bw_corrupt", ["G_BW"], lambda d, rb: jedit(os.path.join(d, "bw.json"),
                                                         lambda o: o.__setitem__("h2d_pinned_ok", False)))
# pinned/pageable x1.05 (the CMP host measured x1.01): a measurement by default, a check with RT3_GATE_BW_CTRL=1
variant_case("bw_no_gain", [], lambda d, rb: jedit(os.path.join(d, "bw.json"),
                                                   lambda o: o.__setitem__("pinned_over_pageable_d2h", 1.05)))
os.environ["RT3_GATE_BW_CTRL"] = "1"
variant_case("bw_no_gain_ctrl", ["G_BW_CTRL"], lambda d, rb: jedit(os.path.join(d, "bw.json"),
                                                                   lambda o: o.__setitem__("pinned_over_pageable_d2h", 1.05)))
variant_case("bw_gain_ctrl", [], lambda d, rb: None)
os.environ.pop("RT3_GATE_BW_CTRL")
variant_case("bw_slow", ["G_BW"], lambda d, rb: jedit(os.path.join(d, "bw.json"),
                                                      lambda o: o.__setitem__("d2h_pinned_gbs", 1.4)))
variant_case("mem_over", ["G_MEM"], lambda d, rb: jedit(os.path.join(d, "run_rt3.json"),
                                                        lambda o: o["whole"].__setitem__("mem_max_mib", 20471.0)))
def peaks(grow):
    def m(d, rb):
        jedit(os.path.join(d, "probe_stock_dec.json"), lambda o: o.update(max_allocated=9e9, max_reserved=1e10))
        jedit(os.path.join(d, "probe_rt3_dec.json"), lambda o: o.update(max_allocated=9e9, max_reserved=1e10 + grow))
    return m


variant_case("mem_grow_300MB", ["G_MEM"], peaks(3e8))
variant_case("mem_grow_200MB", [], peaks(2e8))
variant_case("post_hash", ["G_POST"], lambda d, rb: jedit(rb + "_rt3.rt3hash.json",
                                                          lambda o: o["post"].__setitem__(0, "f" * 64)))


def rt3only_strip(d, rb):
    """rt3only gate dir: no stock run, no stock probes, no stock raw."""
    for f in ("run_stock.json", "probe_stock_up.json", "probe_stock_dec.json", "probe_stock_post.json"):
        if os.path.exists(os.path.join(d, f)):
            os.remove(os.path.join(d, f))
    for ext in (".rgb48", ".json"):
        os.remove(rb + "_stock" + ext)


def rt3only_short(d, rb):
    rt3only_strip(d, rb)
    jedit(rb + "_rt3.json", lambda o: o.update(frames=o["frames"] - 1, bytes=o["bytes"] - o["frame_bytes"]))


variant_case("rt3only_ok", [], rt3only_strip, mode="rt3only")
variant_case("rt3only_short", ["G_RAWOK"], rt3only_short, mode="rt3only")
variant_case("rt3only_runerr", ["G_RUNS"], lambda d, rb: (rt3only_strip(d, rb), jedit(
    os.path.join(d, "run_rt3.json"), lambda o: o.__setitem__("errors", [{"exception_message": "x"}]))), mode="rt3only")
variant_case("full_no_stock", ["G_DEC", "G_POST", "G_RAW", "G_RUNS", "G_RUNS_stock", "G_UP"], rt3only_strip)

# ------------------------------------------------------------------ 4. driver negative control
G2 = os.path.join(WORK, "gate_err")
shutil.rmtree(G2, ignore_errors=True)
os.makedirs(G2)
MOCK["fail_rt3"] = True
rc_e = drive("rt3", G2, os.path.join(RAWD, "rt3g_err_%s" % SHOT))
re_ = json.load(open(os.path.join(G2, "run_rt3.json")))
ok(rc_e == 1 and re_["status"] == "error" and re_["errors"] and re_["errors"][0].get("exception_message") == "mock OOM",
   "driver negative control: execution_error -> rc 1, status error, message kept (rc %s, %s)" % (rc_e, re_["errors"][:1]))
for f in os.listdir(RAWD):
    os.remove(os.path.join(RAWD, f))
print("RESULT %s fails=%d %s" % ("PASS" if not FAILS else "FAIL", len(FAILS), FAILS))
sys.exit(1 if FAILS else 0)
