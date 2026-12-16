#!/usr/bin/env python3
"""Installs the CMP 50HX (Turing, sm_75) runtime into an existing ComfyUI tree. Standard library only, Linux.

  python3 install.py --comfy /opt/ComfyUI --check       show what would change, write nothing
  python3 install.py --comfy /opt/ComfyUI               install (a backup folder is made first)
  python3 install.py --comfy /opt/ComfyUI --rollback    put the original files back

What it changes:
  comfy/ldm/seedvr/vae.py, constants.py   patched (five steps below), every edit must match exactly once or nothing is written
  comfy/ldm/seedvr/tve*                   new: convolution kernels and their loader
  custom_nodes/cmp50_turing/              new: ComfyUI nodes
  cmp50.env                               new: environment variables that switch the kernels on

Without the variables of cmp50.env the patched vae.py runs the stock code.
"""
import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKUP = ".cmp50-backup"
STOCK_VAE = "e42ff9a4eacc702ac7293813992b9e98"   # ComfyUI bb878b9 (v0.43.0-27)
FINAL_VAE = "001cb014f65b1efafcf775bf44ff03c9"   # the file running on our cards
RUNTIME = ["tve_rt.py", "tve5_rt.py", "tve6_rt.py", "tve_upfold.py", "tve_upfold_math.py", "tve_conv_v5.cubin", "tve_conv_v6.cubin"]
NODES = ["__init__.py", "prores_async.py", "rt3_core.py", "rt3_nodes.py", "qwen_safe.py", "qwen_weights.py", "gguf_dequant_sm75.cubin", "qwen_elem.py", "qwen_elem_sm75.cubin"]

E1_VAE = (
    '    room for them, reclaiming RAM from inactive models if needed."""\n'
    '    return comfy.model_management.ensure_pin_budget(',
    '    room for them, reclaiming RAM from inactive models if needed."""\n'
    "    if __import__('os').environ.get('SEEDVR2_RESIDENT') == '1':  # cmp50 2026-12-08: 20 GB cards, PCIe Gen2\n"
    '        return False\n'
    '    return comfy.model_management.ensure_pin_budget(',
)
E1_CONST = (
    "SEEDVR2_VAE_CACHE_QUANT_BYTES = 64 * 1024 ** 2 ",
    "SEEDVR2_VAE_CACHE_QUANT_BYTES = int(__import__('os').environ.get('SEEDVR2_CACHE_QUANT_BYTES', 64 * 1024 ** 2)) ",
)
ENV = """\
# CMP 50HX runtime. Load it before ComfyUI starts: systemd "EnvironmentFile=", or  set -a; . ./cmp50.env; set +a
# caches of the SeedVR2 VAE stay on the card, unpacked (needs a 20 GB card at 2560x1440, tile 1024)
SEEDVR2_RESIDENT=1
SEEDVR2_CACHE_QUANT_BYTES=4611686018427387904
# own convolution kernels (v6 for frames >= 10000 px, v5 below)
CMP50_TVE=1
CMP50_TVE6=1
CMP50_TVE6_MIN_PIXELS=10000
# folded upsamplers of the decoder: -21 % arithmetic
CMP50_TVE_UPFOLD=1
CMP50_TVE_UPFOLD_ROUND=sum
# Qwen-Image (node Cmp50QwenSafe): own GGUF unpacking kernel, LoRA as a side branch; +1.1 GB of card memory
CMP50_QWEN_GGUF_KERNEL=1
CMP50_QWEN_LORA_BRANCH=1
# fused elementwise kernels, bit-identical to the node without them
CMP50_QWEN_FUSED=1
"""


def md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def die(text: str) -> None:
    sys.exit(f"INSTALL_STOP: {text}")


def replace_once(text: str, pair: tuple, what: str) -> str:
    old, new = pair
    if new in text:
        return text
    if text.count(old) != 1:
        die(f"{what}: the place to patch was found {text.count(old)} times; this ComfyUI version is not supported, "
            "use commit bb878b9 (see README)")
    return text.replace(old, new)


def patched_vae(src: bytes) -> bytes:
    """Stock vae.py -> E1 (resident caches) -> TVE + V1 -> folded upsamplers -> RT3 blend."""
    with tempfile.TemporaryDirectory() as tmp:
        files = [Path(tmp) / f"{i}.py" for i in range(4)]
        files[0].write_bytes(replace_once(src.decode("utf-8"), E1_VAE, "vae.py").encode("utf-8"))
        steps = [["tve/tve_patch.py"], ["tve/rt6/fold_patch.py"], ["tve/rt3/rt3_patch.py", "--block", str(HERE / "tve/rt3/rt3_blend_block.py")]]
        for i, (script, *extra) in enumerate(steps):
            r = subprocess.run([sys.executable, "-B", str(HERE / script), "--in", str(files[i]), "--out", str(files[i + 1]), *extra],
                               capture_output=True, text=True, encoding="utf-8")
            if r.returncode or not files[i + 1].exists():
                die(f"{script}: {(r.stdout + r.stderr).strip()[-400:]}")
        out = files[3].read_bytes()
    ast.parse(out)
    return out


def put(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".cmp50tmp")
    tmp.write_bytes(data)
    if path.exists():
        shutil.copymode(path, tmp)
    os.replace(tmp, path)


def rollback(comfy: Path) -> None:
    b = comfy / BACKUP
    if not (b / "manifest.json").exists():
        die(f"no {b}/manifest.json, nothing to roll back")
    man = json.loads((b / "manifest.json").read_text(encoding="utf-8"))
    for rel, sums in man["files"].items():
        p = comfy / rel
        if p.exists() and md5(p.read_bytes()) != sums["new"]:
            die(f"{rel} was changed after the installation; restore it by hand from {b}")
    for rel, sums in man["files"].items():
        p = comfy / rel
        if sums["old"]:
            put(p, (b / "files" / rel).read_bytes())
        else:
            p.unlink(missing_ok=True)
    nodes = comfy / "custom_nodes/cmp50_turing"
    shutil.rmtree(nodes / "__pycache__", ignore_errors=True)
    if nodes.exists() and not any(nodes.iterdir()):
        nodes.rmdir()
    b.rename(comfy / f"{BACKUP}.rolled-back-{time.strftime('%Y%m%d-%H%M%S')}")
    print("ROLLBACK_DONE; restart ComfyUI")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comfy", required=True, type=Path, help="ComfyUI folder")
    ap.add_argument("--check", action="store_true", help="dry run")
    ap.add_argument("--rollback", action="store_true")
    ap.add_argument("--force", action="store_true", help="install into a ComfyUI version that was never tested")
    a = ap.parse_args()
    comfy = a.comfy.resolve()
    sv = comfy / "comfy/ldm/seedvr"
    if not (sv / "vae.py").exists():
        die(f"{sv}/vae.py not found: wrong folder, or a ComfyUI without SeedVR2")
    if a.rollback:
        return rollback(comfy)
    if (comfy / BACKUP / "manifest.json").exists():
        die("already installed; run --rollback first to install again")

    vae = (sv / "vae.py").read_bytes()
    if b"CMP50 TVE" in vae or b"RT3-BLEND" in vae:
        die("vae.py is already patched, but not by this installer; restore the stock file first")
    new = {sv / "vae.py": patched_vae(vae),
           sv / "constants.py": replace_once((sv / "constants.py").read_bytes().decode("utf-8"), E1_CONST, "constants.py").encode("utf-8")}
    new.update({sv / n: (HERE / "runtime" / n).read_bytes() for n in RUNTIME})
    new.update({comfy / "custom_nodes/cmp50_turing" / n: (HERE / "comfy_nodes/cmp50_turing" / n).read_bytes() for n in NODES})
    new[comfy / "cmp50.env"] = ENV.encode("utf-8")

    if md5(vae) == STOCK_VAE:
        if md5(new[sv / "vae.py"]) != FINAL_VAE:
            die("the result differs from the tested vae.py; the repository copy is damaged (line endings?)")
        print("vae.py: the tested ComfyUI version, the result is identical to the tested file")
    else:
        print("vae.py: NOT the tested ComfyUI version. All edits found their places, but this combination was never run on a card")
        if not (a.check or a.force):
            die("use commit bb878b9, or repeat with --force at your own risk")
    for p in new:
        print(("replace " if p.exists() else "add     ") + str(p.relative_to(comfy)))
    if a.check:
        print("CHECK_OK, nothing written")
        return

    b = comfy / BACKUP
    man = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "files": {}}
    for p, data in new.items():
        rel = p.relative_to(comfy).as_posix()
        if p.exists():
            (b / "files" / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, b / "files" / rel)
        man["files"][rel] = {"old": md5(p.read_bytes()) if p.exists() else None, "new": md5(data)}
    b.mkdir(exist_ok=True)
    (b / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    for p, data in new.items():
        put(p, data)
    print(f"INSTALL_DONE, backup in {b}\nNext: load {comfy}/cmp50.env into the environment of ComfyUI and restart it")


if __name__ == "__main__":
    main()
