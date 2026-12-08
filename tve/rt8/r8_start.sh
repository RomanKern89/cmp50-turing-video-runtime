#!/bin/bash
# RT8 read-only: ComfyUI startup lines of the prod workers (async offload, dynamic VRAM, pinned memory).
for u in comfyui@0 comfyui@1; do
  echo "== $u"
  journalctl -u $u --since "2026-12-08 17:27:50" --until "2026-12-08 17:28:40" --no-pager -o cat 2>/dev/null \
    | grep -i -E "async|dynamic|vram|pinned|aimdo|device:|cuda malloc|offload|stream" | cut -c1-220 | head -20
done
echo R8_DONE
