#!/bin/bash
# RT3: own artifact dir on the server (ops4k is root-owned); nothing else is touched
set -e
mkdir -p /data/ep01/ops4k/RT3/ref
chown -R lmserver:lmserver /data/ep01/ops4k/RT3
ls -ld /data/ep01/ops4k/RT3 /data/ep01/ops4k/RT3/ref
/data/ai-venv-cu130/bin/python -c "import PIL, numpy, torch; print('PIL', PIL.__version__, 'numpy', numpy.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)" < /dev/null
/data/ai-venv-cu130/bin/python -c "from PIL import features; print('pillow simd?', features.check_feature('libimagequant'), [k for k in ('webp','jpg','zlib') if features.check(k)])" < /dev/null 2>&1 | head -3
/data/ai-venv-cu130/bin/python -c "import PIL, os; print(os.path.dirname(PIL.__file__))" < /dev/null
echo MKDIR_DONE
