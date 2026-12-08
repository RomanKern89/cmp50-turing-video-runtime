#!/bin/bash
# S2 probe 4 (sudo, read-only): can comfy_api.latest be imported on CPU without writing into the prod tree?
set -u
C=/opt/ai/ComfyUI
PY=/data/ai-venv-cu130/bin/python
echo "== comfy_api/latest/__init__ imports"
grep -n "^import\|^from" $C/comfy_api/latest/__init__.py | head -n 40
grep -n "^import\|^from" $C/comfy_api/__init__.py 2>/dev/null | head -n 10
echo "== pycache count before"
find $C -name '*.pyc' -newer /tmp -mmin -60 2>/dev/null | wc -l
cd /data/ep01/ops4k/S2
echo "== import test"
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 nice -n 19 $PY -B -c "
import sys,time
sys.path.insert(0,'/opt/ai/ComfyUI')
t=time.time()
from comfy_api.latest import InputImpl, Types
print('import ok %.1fs' % (time.time()-t))
import torch; print('cuda avail', torch.cuda.is_available())
print(InputImpl.VideoFromComponents, Types.VideoContainer('mov'), Types.VideoCodec('prores'))
import av
from comfy_api.latest._input_impl import video_types as vt
print('pix_fmt for prores 8bit:', vt.video_pixel_format(Types.VideoCodec('prores'), 8, None, False))
print('opts:', vt.video_encoder_options(Types.VideoCodec('prores'), None, None, 'yuv444p10le'))
print('cfg:', vt.video_output_config('/x/a.mov.part', Types.VideoContainer('mov'), Types.VideoCodec('prores')))
" 2>&1 | tail -n 20
echo "== pycache after (files newer than 60 min in prod tree)"
find $C -name '*.pyc' -mmin -10 2>/dev/null | head -n 5
which python3; python3 -c "import av" 2>&1 | tail -n 1
echo PROBE4_END
