# -*- coding: utf-8 -*-
"""Mock test of s2_deploy.sh / s2_rollback.sh (D1). Root, CPU only. Never touches live flags, units or trees:
mock flag dir, mock M dir (copy of prod sr4k.py), mock ComfyUI tree (copy of prod cmp50_turing/__init__.py), mock
systemctl (restart = new HTTP stand-in that registers Cmp50ProResRaw only if the tree really has the S2 files), mock
prod workers (honour pause/idle flags, log "gN 901 ok SR4K ..."), mock vfset, verify_masters on a real 19-frame shot.
usage: python3 s2_d1_mock.py WORKDIR     last line: S2_D1_MOCK PASS|FAIL k/n"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
D1 = "/data/ep01/ops4k/S2/d1"
STAGE = "/data/ep01/ops4k/S2/stage"
CPU2 = "/data/ep01/ops4k/S2/cpu2"
PROD_SR4K = "/home/lmserver/mf1207/sr4k.py"
PROD_INIT = "/opt/ai/ComfyUI/custom_nodes/cmp50_turing/__init__.py"
MD5 = {"sr4k_old": "dd72095fe3e1ca3132dfcb7574023a8f", "sr4k_new": "44ba49a5cc653791e37e5f0d2cbd8c63",
       "init_old": "299334698e94b8e6203c846cced5cb82", "init_new": "097f3855b4ac61b3249f04a016ec6d5d",
       "pa_new": "68578a4929952b039487726b903534d5"}
RES = []


def check(name, ok, detail=""):
    RES.append(bool(ok))
    print("D1MOCK %-66s %s  %s" % (name, "PASS" if ok else "FAIL", str(detail)[:500]), flush=True)


def md5(p):
    if not os.path.exists(p):
        return "absent"
    return subprocess.run(["md5sum", p], capture_output=True, text=True).stdout[:32]


def wr(p, s, mode=0o755):
    with open(p, "w") as f:
        f.write(s)
    os.chmod(p, mode)


def main():
    W = sys.argv[1]
    if os.path.exists(W):
        subprocess.run(["bash", "-c", "kill $(cat %s/state/pid0 %s/state/pid1 %s/state/loop0 %s/state/loop1 2>/dev/null) "
                        "2>/dev/null; true" % (W, W, W, W)])
        shutil.rmtree(W)
    F, M, CT, B, S, R = (W + "/flags", W + "/M", W + "/comfy/custom_nodes/cmp50_turing", W + "/bin", W + "/state",
                         W + "/sr4k")
    for d in (F, M, CT, B, S, R, W + "/rb", W + "/raw", W + "/wan/901"):
        os.makedirs(d)
    shutil.copy2(PROD_SR4K, M + "/sr4k.py")
    shutil.copy2(PROD_INIT, CT + "/__init__.py")
    shutil.copytree(STAGE, W + "/stage")
    # verify inputs: the CPU-suite shot 901 (19 real frames, window [0,7))
    shutil.copy2(CPU2 + "/vwan/901/master.mov", W + "/wan/901/master.mov")
    os.makedirs(R + "/901")
    shutil.copy2(CPU2 + "/root/real19/sr.mov", R + "/901/sr.mov")
    json.dump({"901": [4, 6]}, open(W + "/plan.json", "w"))
    json.dump({"plan": [4, 6], "src": [0, 7], "model": "7b", "tile": "1024", "chunk": "21/1",
               "master_mtime": os.path.getmtime(W + "/wan/901/master.mov")}, open(R + "/901/win.json", "w"))
    wr(B + "/worker.py", '''import http.server, json, os, sys
port, ct = int(sys.argv[1]), sys.argv[2]
reg = "_s2_register" in open(ct + "/__init__.py").read() and os.path.exists(ct + "/prores_async.py")
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/system_stats": body = b"{}"
        elif self.path == "/object_info/Cmp50ProResRaw":
            body = json.dumps({"Cmp50ProResRaw": {"name": "x"}} if reg else {}).encode()
        else:
            self.send_response(404); self.end_headers(); return
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)
http.server.HTTPServer.allow_reuse_address = True
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
''', 0o644)
    wr(B + "/ctl.py", '''import os, signal, subprocess, sys, time
W, n = sys.argv[1], int(sys.argv[2])
pf = W + "/state/pid%d" % n
try:
    os.kill(int(open(pf).read()), signal.SIGTERM); time.sleep(0.5)
except (OSError, ValueError):
    pass
env = {"PATH": "/usr/bin:/bin", "SEEDVR2_RESIDENT": "1", "CMP50_TVE": "1", "CUDA_VISIBLE_DEVICES": str(n),
       "SEEDVR2_CACHE_QUANT_BYTES": "4611686018427387904"}
if os.path.exists(W + "/state/drift"):
    env["CMP50_TVE"] = "0"
p = subprocess.Popen(["python3", W + "/bin/worker.py", str(18288 + n), W + "/comfy/custom_nodes/cmp50_turing"], env=env,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
open(pf, "w").write(str(p.pid))
open(W + "/state/restarts.log", "a").write("restart %d pid %d\\n" % (n, p.pid))
''', 0o644)
    wr(B + "/systemctl", '''#!/bin/bash
W=%s
case "$1" in
  show) u=${@: -1}; cat $W/state/pid${u#comfyui@} 2>/dev/null || echo 0 ;;
  restart) u=$2; [ -e $W/state/restart_fail ] && exit 1; python3 $W/bin/ctl.py $W ${u#comfyui@} ;;
  is-active) [ -e $W/state/prod_active ] ;;
  list-units) cat $W/state/units 2>/dev/null; true ;;
  *) echo "mock systemctl: $*" >&2; exit 1 ;;
esac
''' % W)
    wr(B + "/vfset.sh", '''#!/bin/bash
echo "MOCKVF $*" >> %s/state/vf.log
[ "$1" = get ] && echo "GPU0 offsets core/mem (200, 0) sm 1970 mem 6801"
true
''' % W)
    wr(B + "/prodloop.sh", '''#!/bin/bash
W=%s; n=$1; F=$W/flags; L=$W/prod4k.log
while [ -e $W/state/prod_active ]; do
  if [ -e $F/prod4k.pause.g$n ]; then
    echo "$(date -u +%%T) g$n paused before 901" >> $L
    while [ -e $F/prod4k.pause.g$n ] && [ -e $W/state/prod_active ]; do touch $F/prod4k.idle.g$n; sleep 1; done
    rm -f $F/prod4k.idle.g$n; echo "$(date -u +%%T) g$n resumed" >> $L
  fi
  sleep 2
  echo "$(date -u +%%T) g$n 901 ok SR4K 901 7b tile=1024 src[0,7) 7 frames in 2s" >> $L
done
''' % W)
    open(S + "/prod_active", "w").close()
    for n in (0, 1):
        subprocess.run(["python3", B + "/ctl.py", W, str(n)], check=True)
        p = subprocess.Popen(["bash", B + "/prodloop.sh", str(n)], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        open(S + "/loop%d" % n, "w").write(str(p.pid))
    time.sleep(1.5)
    env = dict(os.environ, S2D_MOCK="1", S2D_FLAGDIR=F, S2D_M=M, S2D_COMFY=W + "/comfy", S2D_STAGE=W + "/stage",
               S2D_RBROOT=W + "/rb", S2D_SYSTEMCTL=B + "/systemctl", S2D_PORT_BASE="18288",
               S2D_PROD_LOG=W + "/prod4k.log", S2D_VFSET=B + "/vfset.sh", S2D_SR4K_ROOT=R, S2D_IDLE_TIMEOUT="30",
               S2D_STATS_TIMEOUT="20", S2D_FIRST_TIMEOUT="40", S2D_VERIFY_WAIT="5", S2D_FIN_TIMEOUT="8",
               VFSET_ARGS="1970 200 200 0",
               S2D_VERIFY_ARGS="--plan %s/plan.json --wan %s/wan --chunk 21/1 --raw-dir %s/raw --model 7b" % (W, W, W))

    def run(script, *args, extra=None, drop=()):
        e = dict(env, **(extra or {}))
        for k in drop:
            e.pop(k, None)
        r = subprocess.run(["bash", "%s/%s" % (D1, script)] + list(args), capture_output=True, text=True, timeout=300,
                           env=e)
        return r.returncode, r.stdout + r.stderr

    files = {"sr4k": M + "/sr4k.py", "pa": CT + "/prores_async.py", "init": CT + "/__init__.py"}

    def state():
        return {k: md5(p)[:8] for k, p in files.items()}

    def old_state():
        return md5(files["sr4k"]) == MD5["sr4k_old"] and md5(files["init"]) == MD5["init_old"] and \
            md5(files["pa"]) == "absent"

    check("setup: mock tree = prod base (sr4k dd72095f, __init__ 29933469, no prores_async.py)", old_state(), state())

    # NEG: no V/F decision
    rc, o = run("s2_deploy.sh", "0", "--async", drop=("VFSET_ARGS",))
    check("NEG deploy without VFSET_ARGS / VFSET_SKIP refused (rc 4), nothing changed, no pause flag",
          rc == 4 and "REFUSE: set VFSET_ARGS" in o and old_state() and not os.path.exists(F + "/prod4k.pause.g0"),
          "rc=%d" % rc)
    # NEG: mock on the live flag dir
    live_before = os.path.exists("/data/ep01/prod4k.pause.g0")
    rc, o = run("s2_deploy.sh", "0", extra={"S2D_FLAGDIR": "/data/ep01"})
    check("NEG mock values on the live flag dir refused before anything (rc 4)",
          rc == 4 and "REFUSE: S2D_MOCK=1 on the live flag dir" in o and
          os.path.exists("/data/ep01/prod4k.pause.g0") == live_before, o.strip().splitlines()[-1:])
    # NEG: target changed by someone
    shutil.copy2(files["sr4k"], W + "/sr4k.keep")
    with open(files["sr4k"], "a") as f:
        f.write("# local edit\n")
    rc, o = run("s2_deploy.sh", "0", "--async")
    check("NEG target md5 neither base nor new -> refused in preflight, no pause flag",
          rc == 4 and "neither the reviewed base" in o and not os.path.exists(F + "/prod4k.pause.g0"), "rc=%d" % rc)
    shutil.copy2(W + "/sr4k.keep", files["sr4k"])
    # NEG: pause flag already set by someone
    open(F + "/prod4k.pause.g0", "w").close()
    rc, o = run("s2_deploy.sh", "0", "--async")
    check("NEG pause flag already present -> refused (rc 5), the foreign flag kept, files unchanged",
          rc == 5 and "already set by someone else" in o and os.path.exists(F + "/prod4k.pause.g0") and old_state(),
          "rc=%d" % rc)
    os.remove(F + "/prod4k.pause.g0")
    time.sleep(2)
    # NEG: env drift at restart -> automatic restore
    open(S + "/drift", "w").close()
    rc, o = run("s2_deploy.sh", "0", "--async")
    os.remove(S + "/drift")
    subprocess.run(["python3", B + "/ctl.py", W, "0"], check=True)   # back to the normal env for the next cases
    check("NEG env differs after restart -> rc 6, files restored to base, switch not set, unpaused",
          rc == 6 and "env differs after restart" in o and old_state() and not os.path.exists(M + "/sr4k_master.g0")
          and not os.path.exists(F + "/prod4k.pause.g0"), "rc=%d %s" % (rc, state()))
    time.sleep(2)
    # POS deploy card 0 --async
    rc, o = run("s2_deploy.sh", "0", "--async")
    open(W + "/deploy_pos.log", "w").write(o)
    rb = [ln.split("rollback dir ")[-1].strip() for ln in o.splitlines() if ln.startswith("DEPLOY_S2_OK")]
    log = open(W + "/prod4k.log").read()
    check("POS deploy g0 --async: rc 0, DEPLOY_S2_OK, first shot verified",
          rc == 0 and bool(rb) and "first shot 901 verified" in o and "VERIFY PASS" in o, o.strip().splitlines()[-2:])
    check("POS files new (sr4k 44ba49a5, prores_async 68578a49, __init__ 097f3855), owner/mode kept",
          md5(files["sr4k"]) == MD5["sr4k_new"] and md5(files["pa"]) == MD5["pa_new"] and
          md5(files["init"]) == MD5["init_new"] and
          oct(os.stat(files["pa"]).st_mode)[-3:] == oct(os.stat(files["init"]).st_mode)[-3:], state())
    check("POS switch sr4k_master.g0 = async, g1 and tail untouched, pause flag gone, g0 paused+resumed in log",
          open(M + "/sr4k_master.g0").read().strip() == "async" and not os.path.exists(M + "/sr4k_master.g1") and
          not os.path.exists(M + "/sr4k_tail") and not os.path.exists(F + "/prod4k.pause.g0") and
          "g0 paused before" in log and "g0 resumed" in log, "")
    check("POS comfyui@0 restarted with S2 node registered; comfyui@1 not restarted",
          "comfyui@0 registers Cmp50ProResRaw" in o and
          open(S + "/restarts.log").read().count("restart 1 ") == 1, open(S + "/restarts.log").read().split("\n")[-4:])
    check("POS vfset applied with VFSET_ARGS + read-back", "MOCKVF 1970 200 200 0" in open(S + "/vf.log").read(), "")
    rbd = rb[0] if rb else ""
    check("POS rollback dir: MANIFEST + backups of the 2 old files + switches",
          os.path.exists(rbd + "/MANIFEST.tsv") and md5(rbd + "/sr4k.py") == MD5["sr4k_old"] and
          md5(rbd + "/__init__.py") == MD5["init_old"] and not os.path.exists(rbd + "/prores_async.py") and
          "absent" in open(rbd + "/switches.tsv").read(), rbd)
    # idempotent second deploy on card 1 (files already new)
    rc, o = run("s2_deploy.sh", "1", "--no-watch")
    check("POS deploy g1 with files already deployed: no replace, restart g1, node registered, rc 0",
          rc == 0 and o.count("already deployed") == 3 and "comfyui@1 registers Cmp50ProResRaw" in o and
          "replaced " not in o, o.strip().splitlines()[-1:])
    # NEG rollback while a finalizer is active
    open(S + "/units", "w").write("sr4kfin-901-g0-1 loaded active running x\n")
    rc, o = run("s2_rollback.sh", rbd)
    os.remove(S + "/units")
    check("NEG rollback with an active finalizer: waits, gives up (rc 6), nothing restored, pauses removed",
          rc == 6 and "finalizers still active" in o and md5(files["sr4k"]) == MD5["sr4k_new"] and
          not os.path.exists(F + "/prod4k.pause.g0") and not os.path.exists(F + "/prod4k.pause.g1"), "rc=%d" % rc)
    time.sleep(2)
    # POS rollback
    rc, o = run("s2_rollback.sh", rbd)
    open(W + "/rollback_pos.log", "w").write(o)
    check("POS rollback: rc 0, ROLLBACK_S2_OK, files = base, prores_async.py removed",
          rc == 0 and "ROLLBACK_S2_OK" in o and old_state(), "rc=%d %s %s" % (rc, state(), o.strip().splitlines()[-3:]))
    check("POS rollback: switches back (sr4k_master.g0 absent), both cards restarted without the node, unpaused",
          not os.path.exists(M + "/sr4k_master.g0") and "comfyui@0: Cmp50ProResRaw not registered" in o and
          "comfyui@1: Cmp50ProResRaw not registered" in o and not os.path.exists(F + "/prod4k.pause.g0") and
          not os.path.exists(F + "/prod4k.pause.g1"), "")
    # NEG rollback a second time: files are already base -> allowed (md5 == before), nothing to do but restart
    with open(files["sr4k"], "a") as f:
        f.write("# changed after rollback\n")
    rc, o = run("s2_rollback.sh", rbd)
    check("NEG rollback when a target was changed since -> refused (rc 4)", rc == 4 and "changed since" in o,
          "rc=%d" % rc)
    shutil.copy2(W + "/sr4k.keep", files["sr4k"])
    # cleanup
    os.remove(S + "/prod_active")
    for k in ("pid0", "pid1", "loop0", "loop1"):
        try:
            os.kill(int(open(S + "/" + k).read()), signal.SIGTERM)
        except (OSError, ValueError):
            pass
    print("S2_D1_MOCK %s %d/%d" % ("PASS" if all(RES) else "FAIL", sum(RES), len(RES)))
    return 0 if all(RES) else 1


if __name__ == "__main__":
    sys.exit(main())
