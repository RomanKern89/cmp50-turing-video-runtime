#!/usr/bin/python3
"""vf_perm.py [--apply] CAP CORE - make the media V/F profile permanent (run as root).
Edits /etc/cmp50/gpu-vf.env (VIDEO_CAP_MHZ, VIDEO_CORE_OFFSET_0/1, plus a history comment) and
/usr/local/sbin/cmp50-gpu-vf (video max core offset 200 -> 250). Without --apply: dry run, prints the diff only.
Binary-safe edits, backups *.bak-vf2010-<UTC>, atomic replace (temp file + os.replace), read-back check."""
import difflib
import os
import sys
import time

ENV = "/etc/cmp50/gpu-vf.env"
TOOL = "/usr/local/sbin/cmp50-gpu-vf"


def edit_env(b, cap, core):
    lines = b.split(b"\n")
    seen = set()
    out = []
    for ln in lines:
        k = ln.split(b"=", 1)[0].strip()
        if k == b"VIDEO_CAP_MHZ":
            out.append(b"# 2026-12-08: owner asked for 2010 MHz without a voltage rise -> cap 2010 + offset 240 (the same")
            out.append(b"# V/F point +40 MHz); gate vf_win.sh: re-rendered prod shots bit-exact on both cards, 0 Xid.")
            out.append(b"# Under load the cards sit at the 225 W power cap (= max), so the offset is what speeds them up.")
            out.append(b"VIDEO_CAP_MHZ=%d" % cap)
            seen.add(k)
        elif k in (b"VIDEO_CORE_OFFSET_0", b"VIDEO_CORE_OFFSET_1"):
            out.append(k + b"=%d" % core)
            seen.add(k)
        else:
            out.append(ln)
    need = {b"VIDEO_CAP_MHZ", b"VIDEO_CORE_OFFSET_0", b"VIDEO_CORE_OFFSET_1"}
    if seen != need:
        raise SystemExit("env keys not found: %s" % (need - seen))
    return b"\n".join(out)


def edit_tool(b):
    old = b'do_policy(conf, "VIDEO", 200)'
    if b.count(old) != 1:
        raise SystemExit("tool anchor count %d" % b.count(old))
    return b.replace(old, b'do_policy(conf, "VIDEO", 250)')


def show(path, a, b):
    d = difflib.unified_diff(a.decode().splitlines(), b.decode().splitlines(), path, path + " (new)", lineterm="", n=1)
    print("\n".join(d))


def write(path, data, ts):
    bak = "%s.bak-vf2010-%s" % (path, ts)
    with open(path, "rb") as f:
        orig = f.read()
    st = os.stat(path)
    with open(bak, "wb") as f:
        f.write(orig)
    tmp = path + ".tmp-vf2010"
    with open(tmp, "wb") as f:
        f.write(data)
    os.chmod(tmp, st.st_mode & 0o7777)
    os.chown(tmp, st.st_uid, st.st_gid)
    os.replace(tmp, path)
    with open(path, "rb") as f:
        if f.read() != data:
            raise SystemExit("read-back mismatch " + path)
    print("written %s (backup %s)" % (path, bak))


def main():
    a = sys.argv[1:]
    apply = "--apply" in a
    a = [x for x in a if x != "--apply"]
    cap, core = int(a[0]), int(a[1])
    if not (1970 <= cap <= 2050 and 200 <= core <= 250):
        raise SystemExit("refused: cap %d core %d" % (cap, core))
    with open(ENV, "rb") as f:
        e0 = f.read()
    with open(TOOL, "rb") as f:
        t0 = f.read()
    e1, t1 = edit_env(e0, cap, core), edit_tool(t0)
    show(ENV, e0, e1)
    show(TOOL, t0, t1)
    if apply:
        ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        write(ENV, e1, ts)
        write(TOOL, t1, ts)
    else:
        print("DRY RUN (no --apply)")
    return 0


sys.exit(main())
