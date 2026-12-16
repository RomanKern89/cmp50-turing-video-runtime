"""RT6 TVE runtime dispatcher, installed as comfy/ldm/seedvr/tve_rt.py (vae.py's TVE patch imports tve_rt and calls only
supported() and conv3x3()). Every call goes to
  v6  (tve6_rt + tve_conv_v6.cubin, halo kernel) when the output frame has >= CMP50_TVE6_MIN_PIXELS pixels (default
      10000), the variant is "e" or "" (v3), no explicit cubin / filter_k2 is given and the v6 checks accept the call.
      The K-walk table of the filter is built for the call (a permute copy of the weights), or taken from the v5 K-2
      cache when TVE_K2_CACHE_MB > 0;
  v5  (tve5_rt = K1's TVE v5 runtime, tve_conv_v5.cubin) otherwise, and whenever v6 refuses a call (ValueError).
Output: v6 == v5 K-2 table kernels == v4 bit for bit (CMP 50HX gates: RT6 2026-12-08 19:43Z, 10 decoder shapes x
variants e/v3 x raster 0/1; K1 19:14Z E1/E2 80/80). Speed (same gate, 225 W cap): v6/v5 x1.10-1.16 on shapes >= 96x160,
x0.89 at 45x77 and x0.68 at 37x101 -> the pixel threshold.
env: CMP50_TVE6=0 -> always v5 (kill switch); CMP50_TVE6_MIN_PIXELS=N.
"""
import logging
import os
import sys

from . import tve5_rt as _v5
from . import tve6_rt as _v6

VERSION = "rt6-dispatch-1"
ON = os.environ.get("CMP50_TVE6", "1") == "1"
try:
    MIN_PIXELS = int(os.environ.get("CMP50_TVE6_MIN_PIXELS") or "10000")
except ValueError:
    MIN_PIXELS = 10000
stats = {"v6": 0, "v5": 0, "v6_refused": 0}
supported = _v5.supported
logging.warning("CMP50 TVE RT6 dispatcher %s: v6 %s (min %d px); v5 runtime %s; v6 runtime %s", VERSION,
                "on" if ON else "off", MIN_PIXELS, _v5.__file__, _v6.__file__)


def __getattr__(name):   # everything else (k2_cache_info, clear_cache, VARIANTS, ...) is the v5 runtime's
    return getattr(_v5, name)


def _count(key):
    stats[key] += 1
    if (key == "v6" and stats["v6"] == 1) or sum(stats.values()) % 5000 == 1:   # + the first v6 call (post-check marker)
        up = sys.modules.get((__package__ or "") + ".tve_upfold")
        logging.warning("CMP50 TVE RT6 calls %s upfold %s", stats, getattr(up, "stats", None))


def conv3x3(frames, weight, bias=None, residual=None, out=None, filter_cl=None, raster=None, variant=None,
            filter_k2=None, cubin=None, k2=None):
    var = _v5.DEFAULT_VARIANT if variant is None else variant
    kt = len(frames)
    if ON and cubin is None and filter_k2 is None and var in ("e", "") and 1 <= kt <= 3:
        f0 = frames[0]
        hp, wp = f0.shape[3], f0.shape[4]
        src = filter_cl if filter_cl is not None else weight
        n, c = weight.shape[0], weight.shape[1]
        if ((hp - 2) * (wp - 2) >= MIN_PIXELS and c % 32 == 0 and n % 128 == 0 and tuple(src.shape) == (n, c, kt, 3, 3)
                and tuple(weight.shape) == (n, c, kt, 3, 3) and f0.shape[1] == c):   # else v5 decides / refuses
            try:
                tbl = None
                if _v5.K2_CACHE_BYTES > 0:
                    r = raster if raster is not None else (1 if n * c * kt * 9 * 2 > _v5.RASTER_WEIGHT_BYTES else 0)
                    tbl = _v5._k2_lookup(src, _v5.k2_score((hp - 2) * (wp - 2), f0.shape[2], int(r)))
                if tbl is None:
                    tbl = _v6.table_from(src)
                y = _v6.conv3x3h(frames, tbl, bias, residual=residual, out=out, raster=raster, variant=var)
                _count("v6")
                return y
            except ValueError:
                _count("v6_refused")
    _count("v5")
    return _v5.conv3x3(frames, weight, bias, residual=residual, out=out, filter_cl=filter_cl, raster=raster,
                       variant=variant, filter_k2=filter_k2, cubin=cubin, k2=k2)
