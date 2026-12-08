"""Why does the standalone encode not offload: print the cache policy inputs."""
import sys

sys.path.insert(0, "/opt/ai/ComfyUI")
sys.argv = [sys.argv[0]]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import comfy.model_management as mm  # noqa: E402
import comfy.system_memory as smem  # noqa: E402
import comfy.memory_management as cmm  # noqa: E402
import comfy.ldm.seedvr.vae as V  # noqa: E402
from comfy.cli_args import args  # noqa: E402

print("high_ram", args.high_ram, "RAM avail GB %.1f" % (smem.virtual_memory_available() / 1e9),
      "headroom GB %.2f" % (cmm.RAM_CACHE_HEADROOM / 1e9), "MAX_PINNED GB %.1f" % (mm.MAX_PINNED_MEMORY / 1e9))
for px in (1152 * 1152, 1440 * 2560):
    need = px * V.SEEDVR2_CACHE_BYTES_PER_FRAME_PIXEL
    print("frame px %d: cache need %.1f GB -> offload %s" % (px, need / 1e9, V._offload_caches_for(px)))
print("DIAG_DONE")
