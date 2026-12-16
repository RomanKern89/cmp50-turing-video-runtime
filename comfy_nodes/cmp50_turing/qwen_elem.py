# -*- coding: utf-8 -*-
"""Слитные поэлементные ядра для Cmp50QwenSafe (Turing, sm_75). Включаются CMP50_QWEN_FUSED=1, без неё модуль даже не загружается.

Узел держит поток, масштабы и смещения в fp32, а умножения и внимание считает в fp16. Между ними — цепочки поэлементных операций,
и каждая операция torch — отдельный проход по памяти с временным тензором. Здесь каждая цепочка — одно ядро (qwen_elem.cu):
  absmax       максимум модуля                                         вместо aminmax + maximum
  scale_cast   x32 / s -> fp16                                         вместо умножения и перевода
  center_cast  k32 - среднее по ключам -> fp16, с максимумом модуля    вместо вычитания, перевода и проверки fits
  maxes        максимум модуля и максимум со знаком суммы y + c z      вместо перевода, прибавки ветки LoRA и aminmax
  out_true     (y + c z) s + b -> fp32, с максимумом модуля y + c z    вместо add_lora, aminmax и _Runner.true
  gelu_scale   gelu((y + c z) s + b) / pre -> fp16 на месте y          вместо add_lora, true и GELU кусками
Порядок действий и округления те же, ответ совпадает с прежним путём бит в бит. Степени двойки по-прежнему выбирает узел; ядро читает
их с карты по адресу, потому что чтение на хост остановило бы очередь карты.

Отказ ядра (не тот тип, вид не непрерывный, адрес не выровнен, процессор, нет файла) — прежняя цепочка torch и тот же ответ; причина и
число отказов — в report(). Переменная CMP50_ELEM_CUBIN — другой файл ядра, для проверок.
"""
import ctypes
import logging
import os
import sys
import threading

import torch
import torch.nn.functional as F

LOG = logging.getLogger("cmp50_turing")
HERE = os.path.dirname(os.path.abspath(__file__))
ENV_FUSED, ENV_CUBIN = "CMP50_QWEN_FUSED", "CMP50_ELEM_CUBIN"
CUBIN = os.path.join(HERE, "qwen_elem_sm75.cubin")
NAMES = ("el_absmax_f32", "el_absmax_f16", "el_maxes", "el_cast", "el_out", "el_gelu", "el_gelu32")
KINDS = ("absmax", "scale_cast", "center_cast", "maxes", "out_true", "gelu_scale")
NT, PER_BLOCK = 256, 256 * 16 * 4        # потоков и значений в блоке ядра
ALIGN = {torch.float32: 16, torch.float16: 8}
POOL = 4096                              # ячеек максимумов, обнуляемых одним вызовом

if __package__:
    from . import qwen_weights as qw
else:
    import importlib.util

    def _weights():
        """Тот же экземпляр qwen_weights.py, что загружает узел."""
        path = os.path.join(HERE, "qwen_weights.py")
        name = "cmp50_qwen_weights:" + path
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, path)
            sys.modules[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(sys.modules[name])
        return sys.modules[name]
    qw = _weights()


class Driver(qw.Driver):
    """Загрузка и запуск через CUDA Driver API из qwen_weights.Driver; другие имена ядер и список аргументов."""

    def load(self, device, path):
        with self.lock:
            if (device.index, path, NAMES[0]) in self.fn:
                return
            with torch.cuda.device(device):
                torch.zeros(1, device=device)
                with open(path, "rb") as f:
                    data = f.read()
                mod = ctypes.c_void_p()
                self.check(self.lib.cuModuleLoadData(ctypes.byref(mod), data), "cuModuleLoadData %s" % path)
                self.keep.append((mod, data))
                got = {}
                for name in NAMES:
                    fn = ctypes.c_void_p()
                    self.check(self.lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode()), "cuModuleGetFunction " + name)
                    got[(device.index, path, name)] = fn
                self.fn.update(got)

    def launch(self, path, name, device, n, *args):
        """Тензор -> адрес, None -> 0, число -> u32. Память аргументов освобождается в порядке этого же потока torch."""
        vals = [ctypes.c_void_p(a.data_ptr() if torch.is_tensor(a) else 0) if a is None or torch.is_tensor(a) else ctypes.c_uint(a) for a in args]
        ptrs = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream(device).cuda_stream
            self.check(self.lib.cuLaunchKernel(self.fn[(device.index, path, name)], -(-n // PER_BLOCK), 1, 1, NT, 1, 1, 0, stream, ptrs, None),
                       "cuLaunchKernel " + name)


_DRIVER = None
_READY = {}                # (карта, файл) -> (путь, слитная ли addcmul) | None
_LOCK = threading.Lock()


def _probe(device, path):
    """Как этот torch считает addcmul: слитно (1) или с двумя округлениями (0)? GELU обязан совпасть до 1 единицы последнего разряда."""
    g = torch.Generator().manual_seed(5)
    r = lambda: torch.randn(PER_BLOCK, generator=g)  # noqa: E731
    y, z, c = (r() * 100).half().to(device), r().half().to(device), r().to(device)
    want = y.float().addcmul_(z.float(), c)
    one, got = torch.ones((), device=device), []
    for fma in (0, 1):
        out, top = torch.empty_like(want), torch.zeros((), dtype=torch.int32, device=device)
        _DRIVER.launch(path, "el_out", device, PER_BLOCK, y, z, c, one, None, out, top, PER_BLOCK, PER_BLOCK, fma)
        got.append(torch.equal(out, want))
    if got[0] == got[1]:
        raise RuntimeError("torch.addcmul matches neither rounding: %s" % got)
    x = (r() * 4).to(device)
    out, want = torch.empty_like(x), F.gelu(x, approximate="tanh")
    _DRIVER.launch(path, "el_gelu32", device, PER_BLOCK, x, out, PER_BLOCK)
    ulp = int((out.view(torch.int32).long() - want.view(torch.int32).long()).abs().max())
    if ulp > 1:
        raise RuntimeError("GELU differs from torch by %d ulp" % ulp)
    LOG.info("Cmp50QwenSafe fused kernels: %s, addcmul %s, GELU %s", path, "fused" if got[1] else "two roundings",
             "bit-exact on the probe" if ulp == 0 else "within 1 ulp")
    return got[1]


def ready(device):
    """(путь, fma) либо None (причина в журнале)."""
    global _DRIVER
    path = os.environ.get(ENV_CUBIN) or CUBIN
    with _LOCK:
        if (device, path) not in _READY:
            got = None
            try:
                if path == CUBIN and torch.cuda.get_device_capability(device) != (7, 5):
                    raise RuntimeError("the kernels are built for sm_75, this card is sm_%d%d" % torch.cuda.get_device_capability(device))
                if _DRIVER is None:
                    _DRIVER = Driver()
                _DRIVER.load(device, path)
                got = (path, int(_probe(device, path)))
            except Exception as e:  # noqa: BLE001 — без ядер работает прежний путь
                LOG.warning("Cmp50QwenSafe: fused kernels are off, the torch path is used: %s: %s", type(e).__name__, e)
            _READY[(device, path)] = got
        return _READY[(device, path)]


class Pending:
    """Выход fp16-умножения, ещё не собранный: истинное / s = y + c z. Максимум для стража запишет тот, кто его соберёт."""
    __slots__ = ("y", "z", "c", "key", "ain")

    def __init__(self, y, z, c, key, ain):
        self.y, self.z, self.c, self.key, self.ain = y, z, c, key, ain


def from_env():
    return Fused() if qw.switch(ENV_FUSED) else None


class Fused:
    """Состояние одной подключённой модели (живёт в _State узла): счётчики и ячейки максимумов."""

    def __init__(self):
        self.n = dict.fromkeys(KINDS, 0)     # запусков ядер
        self.why = {}                        # (вид, причина) -> отказов
        self.pool = {}                       # карта -> [нулевые ячейки, сколько занято]

    @property
    def fallbacks(self):
        return sum(self.why.values())

    def report(self):
        return "fused_fallbacks=%d %s%s" % (self.fallbacks, " ".join("%s=%d" % kv for kv in self.n.items()),
                                            "" if not self.why else " why=%s" % {"%s: %s" % k: v for k, v in self.why.items()})

    # ---- пригодность входа

    def refuse(self, kind, why):
        self.why[(kind, why)] = self.why.get((kind, why), 0) + 1

    def fit(self, kind, *tensors, axis=()):
        """(путь, fma), если все тензоры годны ядру; иначе None и причина. axis — векторы по последней оси первого тензора."""
        x = tensors[0]
        why = None
        if not x.is_cuda:
            why = "not on the card"
        elif not 0 < x.numel() < 2 ** 31:
            why = "size %d" % x.numel()
        for t in (*tensors, *axis):
            if why is None and t is not None:
                if t.dtype not in ALIGN or t.device != x.device:
                    why = "%s on %s" % (t.dtype, t.device)
                elif not t.is_contiguous():
                    why = "not contiguous"
                elif t.data_ptr() % (ALIGN[t.dtype] if t.ndim else 4):
                    why = "address is not aligned"
        if why is None and any(t is not None and t.shape != x.shape[-1:] for t in axis):
            why = "vector shape"
        got = ready(x.device) if why is None else None
        if got is None:
            self.refuse(kind, why or "kernels are off")
        return got

    def cell(self, device):
        p = self.pool.get(device)
        if p is None or p[1] >= POOL:
            p = self.pool[device] = [torch.zeros(POOL, dtype=torch.int32, device=device), 0]
        p[1] += 1
        return p[0][p[1] - 1]

    def go(self, kind, kernel, path, x, *args):
        _DRIVER.launch(path, kernel, x.device, x.numel(), x, *args)
        self.n[kind] += 1

    # ---- операции

    def absmax(self, t):
        got = self.fit("absmax", t)
        if got is None:
            return _absmax(t)
        top = self.cell(t.device)
        self.go("absmax", "el_absmax_f32" if t.dtype == torch.float32 else "el_absmax_f16", got[0], t, top, t.numel())
        return top.view(torch.float32)

    def cast(self, x, s=None):
        """x / s -> fp16."""
        got = self.fit("scale_cast", x, s) if x.dtype == torch.float32 else self.refuse("scale_cast", "input %s" % x.dtype)
        if got is None:
            return (x if s is None else x * (1.0 / s)).to(torch.float16)
        out = torch.empty(x.shape, dtype=torch.float16, device=x.device)
        self.go("scale_cast", "el_cast", got[0], x, None, s, out, None, x.numel(), x.shape[-1], 1)
        return out

    def qk(self, q, k):
        """q -> fp16; k - среднее по ключам -> fp16; наибольший модуль обоих результатов (что проверяет _Runner.fits)."""
        mean = k.mean(dim=2, keepdim=True)
        ok = q.dtype == k.dtype == torch.float32 and k.ndim == 4
        got = self.fit("center_cast", k, mean, q) if ok else self.refuse("center_cast", "input %s %s" % (q.dtype, k.dtype))
        if got is None:
            q, k = q.to(torch.float16), (k - mean).to(torch.float16)
            return q, k, torch.stack([_absmax(q), _absmax(k)]).max()
        top = self.cell(k.device)
        q16, k16 = (torch.empty(t.shape, dtype=torch.float16, device=t.device) for t in (q, k))
        self.go("scale_cast", "el_cast", got[0], q, None, None, q16, top, q.numel(), q.shape[-1], 1)
        self.go("center_cast", "el_cast", got[0], k, mean, None, k16, top, k.numel(), k.shape[-1], k.shape[-1] * k.shape[-2])
        return q16, k16, top.view(torch.float32)

    def pending(self, ext, x16, y, gemm, key, ain):
        """Замена ext.add_lora: ветка LoRA считается, но не складывается."""
        z = c = None
        if ext is not None:
            br, ext._now = ext._now, None
            if br is not None:
                ext.n_branch += 1
                if not ext.drop_branch:
                    z, c = gemm(gemm(x16, br.a), br.b), br.c
        return Pending(y, z, c, key, ain)

    def _fit(self, kind, p, *scalars, b=None):
        if p.y.dtype != torch.float16 or (p.z is not None and (p.z.dtype != torch.float16 or p.z.shape != p.y.shape)):
            return self.refuse(kind, "input %s" % p.y.dtype)
        return self.fit(kind, p.y, p.z, *scalars, axis=(p.c, b))

    @staticmethod
    def plain(p):
        """y + c z в fp32 — как qwen_weights.add_lora."""
        y = p.y.to(torch.float32, copy=True)       # p.y ещё понадобится: максимум и GELU собирают сумму каждый сам
        return y if p.z is None else y.addcmul_(p.z.to(torch.float32), p.c)

    def maxes(self, p):
        """(максимум модуля, максимум со знаком) суммы y + c z."""
        got = self._fit("maxes", p)
        if got is None:
            lo, hi = _minmax(self.plain(p))
            return torch.maximum(-lo, hi), hi
        top, hi = self.cell(p.y.device), self.cell(p.y.device)
        self.go("maxes", "el_maxes", got[0], p.y, p.z, p.c, top, hi, p.y.numel(), p.y.shape[-1], got[1])
        return top.view(torch.float32), torch.where(hi < 0, hi & 0x7FFFFFFF, ~hi).view(torch.float32)

    def out(self, p, s, b):
        """((y + c z) s + b в fp32, максимум модуля y + c z)."""
        got = self._fit("out_true", p, s, b=b)
        if got is None:
            y = self.plain(p)
            top = _absmax(y)
            y = y.mul_(s)
            return (y if b is None else y.add_(b)), top
        out, top = torch.empty(p.y.shape, dtype=torch.float32, device=p.y.device), self.cell(p.y.device)
        self.go("out_true", "el_out", got[0], p.y, p.z, p.c, s, b, out, top, p.y.numel(), p.y.shape[-1], got[1])
        return out, top.view(torch.float32)

    def gelu(self, p, s, b, pre, chunk):
        """gelu((y + c z) s + b) / pre -> fp16 на месте y."""
        got = self._fit("gelu_scale", p, s, pre, b=b)
        if got is None:
            out = torch.empty(p.y.shape, dtype=torch.float16, device=p.y.device)
            for i in range(0, out.shape[1], chunk):
                part = Pending(p.y[:, i:i + chunk], None if p.z is None else p.z[:, i:i + chunk], p.c, None, None)
                t = self.plain(part).mul_(s)
                t = F.gelu(t if b is None else t.add_(b), approximate="tanh")
                out[:, i:i + chunk] = t.mul_(1.0 / pre).to(torch.float16)
            return out
        self.go("gelu_scale", "el_gelu", got[0], p.y, p.z, p.c, s, b, pre, p.y, p.y.numel(), p.y.shape[-1], got[1])
        return p.y


# Прежняя арифметика узла (дословно из qwen_safe.py): нужна при отказе ядра

def _minmax(t):
    if t.numel() == 0:
        z = torch.zeros((), dtype=torch.float32, device=t.device)
        return z, z
    lo, hi = torch.aminmax(t)
    return lo.float(), hi.float()


def _absmax(t):
    lo, hi = _minmax(t)
    return torch.maximum(-lo, hi)
