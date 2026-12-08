#!/bin/bash
# S2 probe 2 (sudo, read-only except creating /data/ep01/ops4k/S2): SaveVideo/prores code path, PyAV, ffprobe of a master.
set -u
C=/opt/ai/ComfyUI
PY=/data/ai-venv-cu130/bin/python
echo "== ops4k"
ls -la /data/ep01/ops4k/ 2>&1 | head -n 20
mkdir -p /data/ep01/ops4k/S2 && chown lmserver:lmserver /data/ep01/ops4k/S2 && ls -ld /data/ep01/ops4k/S2
echo "== venv perms"
ls -la /data/ai-venv-cu130/bin/python* | head -n 5
ls -ld /data/ai-venv-cu130
echo "== comfy git"
git -C $C log -1 --format='%H %cd' 2>&1 | head -n 2
echo "== SaveVideo / CreateVideo definitions"
grep -rn "class SaveVideo\|class CreateVideo\|node_id=\"SaveVideo\"\|node_id=\"CreateVideo\"" $C/comfy_extras $C/comfy_api 2>/dev/null | head -n 20
echo "== prores in comfy_api / comfy_extras"
grep -rn -i "prores" $C/comfy_api $C/comfy_extras $C/comfy 2>/dev/null | grep -v '\.pyc' | head -n 40
echo "== video_types files"
find $C/comfy_api -name 'video_types.py' -o -name 'util.py' -path '*video*' 2>/dev/null
echo "== pyav"
CUDA_VISIBLE_DEVICES= $PY -c "import av;print('av',av.__version__, av.__file__);print('ffmpeg libs', av.library_versions)" 2>&1
CUDA_VISIBLE_DEVICES= $PY -c "import av;c=av.codec.Codec('prores_ks','w');print(c.name,c.long_name,[str(f) for f in (c.video_formats or [])])" 2>&1
echo "== masters ffprobe"
ls -la /data/ep01/sr4k/*/ 2>&1 | head -n 40
f=$(ls -1 /data/ep01/sr4k/*/sr.mov 2>/dev/null | head -n 1)
echo "file=$f"
if [ -n "$f" ]; then
  ffprobe -v error -show_streams -show_format "$f" 2>&1 | grep -v '^DISPOSITION' | head -n 90
  ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 "$f"
fi
echo PROBE2_END
