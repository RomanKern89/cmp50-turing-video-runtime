# -*- coding: utf-8 -*-
"""Работа с весами для Cmp50QwenSafe: LoRA боковой веткой и своё ядро распаковки GGUF (Turing, sm_75).

Обе части выключены, пока не задана переменная окружения; без них узел идёт прежним путём (этот модуль даже не загружается).
  CMP50_QWEN_LORA_BRANCH=1   y = W x + c * B (A x) вместо «прибавить LoRA к весу и округлить до fp16» на каждом проходе;
  CMP50_QWEN_GGUF_KERNEL=1   Q5_K, Q6_K, Q8_0 -> fp16 ядром CUDA, бит в бит с torch-кодом ComfyUI-GGUF;
  CMP50_QWEN_LORA_CACHE_MB   сколько видеопамяти можно занять матрицами A и B (2048); что не влезло, лежит в ОЗУ;
  CMP50_GGUF_CUBIN           другой файл ядра (для проверок). Обычно gguf_dequant_sm75.cubin рядом с этим файлом.

Ветка LoRA. ComfyUI-GGUF всегда распаковывает вес в fp16 (и для счёта в fp32 тоже), то есть базовый вес у узла точный, а
портит его округление после прибавки LoRA. Здесь вес остаётся нетронутым. Строки A и строки B умножены на точные степени
двойки так, что сумма модулей строки <= 1/2, поэтому |A x| и |B A x| не превышают половины |x|: ветка не может переполниться
ни при каком входе, уже приведённом узлом к fp16. Обратный множитель c (число на каждый выход) применяется в fp32, там же
складываются W x и ветка. Максимум суммы проверяет тот же страж, что и раньше.
В ветку идут только простые LoRA (up, down, alpha) линейного слоя; dora, loha, lokr, mid, свёртки, сдвиги, «diff», «set»,
сила модели не 1 — штатный путь для всего слоя, одна строка в журнале.

Ядро подключается к функции dequantize_tensor самого ComfyUI-GGUF, но действует только внутри прохода модели с этим узлом
(scope): так ускоряются и слои вне узла (модуляция — около трети весов). Прочие типы, другая карта, нет файла ядра — штатный путь.

Не использует bf16, FP8 и fp16_accumulation.
"""
import contextlib
import ctypes
import inspect
import logging
import os
import sys
import threading
import weakref

import torch

LOG = logging.getLogger("cmp50_turing")
HERE = os.path.dirname(os.path.abspath(__file__))
ENV_LORA, ENV_KERNEL, ENV_CACHE, ENV_CUBIN = ("CMP50_QWEN_LORA_BRANCH", "CMP50_QWEN_GGUF_KERNEL", "CMP50_QWEN_LORA_CACHE_MB",
                                              "CMP50_GGUF_CUBIN")
CUBIN = os.path.join(HERE, "gguf_dequant_sm75.cubin")
FREE_MARGIN = 512 * 1024 * 1024      # столько свободной видеопамяти оставляем, раскладывая A и B
#        тип GGUF: (ядро, значений в блоке, байтов в блоке, выравнивание входа)
KERNELS = {"Q5_K": ("dq_q5_k", 256, 176, 4), "Q6_K": ("dq_q6_k", 256, 210, 2), "Q8_0": ("dq_q8_0", 32, 34, 2)}
BLOCKS_PER_GROUP, THREADS = 32, 256
_TLS = threading.local()             # .ext — чей проход идёт сейчас в этом потоке
_LIVE = weakref.WeakSet()            # все живые WeightExt


def switch(name):
    v = os.environ.get(name) or "0"
    if v not in ("0", "1"):
        raise ValueError("%s must be 0 or 1, got %r" % (name, v))
    return v == "1"


def from_env():
    """None, если обе части выключены."""
    lora, kernel = switch(ENV_LORA), switch(ENV_KERNEL)
    return WeightExt(lora, kernel) if lora or kernel else None


def _plain(t):
    return t.as_subclass(torch.Tensor) if type(t) is not torch.Tensor else t


# ---------------------------------------------------------------- ядро CUDA

class Driver:
    """Загрузка cubin и запуск через CUDA Driver API — тот же способ, что в tve5_rt.py."""

    def __init__(self):
        vp, u = ctypes.c_void_p, ctypes.c_uint
        lib = self.lib = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
        lib.cuGetErrorName.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        lib.cuModuleLoadData.argtypes = [ctypes.POINTER(vp), ctypes.c_char_p]
        lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(vp), vp, ctypes.c_char_p]
        lib.cuLaunchKernel.argtypes = [vp, u, u, u, u, u, u, u, vp, vp, vp]
        self.fn = {}       # (номер карты, файл, имя) -> функция
        self.keep = []     # образы и модули живут, пока жив процесс
        self.lock = threading.Lock()

    def check(self, rc, what):
        if rc:
            name = ctypes.c_char_p()
            self.lib.cuGetErrorName(rc, ctypes.byref(name))
            raise RuntimeError("%s: %d %s" % (what, rc, name.value))

    def load(self, device, path):
        """Все ядра файла для карты device (контекст — основной контекст torch)."""
        with self.lock:
            if (device.index, path, "dq_q5_k") in self.fn:
                return
            with torch.cuda.device(device):
                torch.zeros(1, device=device)        # делает контекст torch текущим в этом потоке
                with open(path, "rb") as f:
                    data = f.read()
                mod = ctypes.c_void_p()
                self.check(self.lib.cuModuleLoadData(ctypes.byref(mod), data), "cuModuleLoadData %s" % path)
                self.keep.append((mod, data))
                got = {}
                for name, *_ in KERNELS.values():
                    fn = ctypes.c_void_p()
                    self.check(self.lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode()), "cuModuleGetFunction " + name)
                    got[(device.index, path, name)] = fn
                self.fn.update(got)

    def run(self, path, name, src, out, n):
        dev = src.device
        vals = (ctypes.c_void_p(src.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_longlong(n))
        args = (ctypes.c_void_p * 3)(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
        with torch.cuda.device(dev):
            # на текущем потоке torch: память входа и выхода освобождается в порядке этого же потока
            stream = torch.cuda.current_stream(dev).cuda_stream
            self.check(self.lib.cuLaunchKernel(self.fn[(dev.index, path, name)], -(-n // BLOCKS_PER_GROUP), 1, 1, THREADS, 1, 1, 0,
                                               stream, args, None), "cuLaunchKernel " + name)


_DRIVER = None


def kernel_ready(device):
    """Загрузить ядро для карты. Возвращает путь к файлу либо None (причина в журнале)."""
    global _DRIVER
    path = os.environ.get(ENV_CUBIN) or CUBIN
    try:
        if path == CUBIN and torch.cuda.get_device_capability(device) != (7, 5):
            raise RuntimeError("the kernel is built for sm_75, this card is sm_%d%d" % torch.cuda.get_device_capability(device))
        if _DRIVER is None:
            _DRIVER = Driver()
        _DRIVER.load(device, path)
        return path
    except Exception as e:  # noqa: BLE001 — без ядра работает штатная распаковка
        LOG.warning("Cmp50QwenSafe: GGUF kernel is off, stock unpacking is used: %s: %s", type(e).__name__, e)
        return None


def kernel_dequant(raw, qname, shape, path):
    """raw — байты GGUF на карте. fp16-тензор формы shape либо None, если вход не подходит ядру."""
    name, n_val, n_byte, align = KERNELS[qname]
    if raw.dtype not in (torch.uint8, torch.int8) or raw.ndim == 0 or not raw.is_contiguous() or raw.data_ptr() % align:
        return None
    size, total = raw.numel(), 1
    for s in shape:
        total *= int(s)
    if size == 0 or size % n_byte or size // n_byte * n_val != total:
        return None
    out = torch.empty(tuple(shape), dtype=torch.float16, device=raw.device)
    _DRIVER.run(path, name, raw, out, size // n_byte)
    return out


def _hook(g):
    """Обёртка вокруг dequantize_tensor в модуле ComfyUI-GGUF (g — его globals). Вне scope она отдаёт всё штатной функции."""
    stock = g["dequantize_tensor"]
    if getattr(stock, "cmp50_stock", None) is not None:
        if stock.__globals__ is globals():
            return
        stock = stock.cmp50_stock        # обёртка другой загруженной копии этого модуля: заменяем своей, а не вкладываем

    def dequantize_tensor(tensor, dtype=None, dequant_dtype=None):
        ext = getattr(_TLS, "ext", None)
        out = ext.dequant(tensor, dtype, dequant_dtype) if ext is not None and ext.kernel else None
        return stock(tensor, dtype, dequant_dtype) if out is None else out
    dequantize_tensor.cmp50_stock = stock
    g["dequantize_tensor"] = dequantize_tensor


def _gguf_globals(mod):
    """globals модуля ComfyUI-GGUF, которому принадлежит get_weight слоя (в том числе обёрнутый functools.wraps), либо None."""
    f = getattr(getattr(mod, "get_weight", None), "__func__", None)
    g = getattr(inspect.unwrap(f), "__globals__", {}) if f is not None else {}
    return g if "dequantize_tensor" in g else None


# ---------------------------------------------------------------- ветка LoRA

_P2 = {}


def _pow2(e):
    """2^e в fp32 по таблице: torch.ldexp и pow на карте не обязаны быть точными."""
    t = _P2.get(e.device)
    if t is None:
        t = _P2[e.device] = torch.tensor([2.0 ** i for i in range(-126, 127)], dtype=torch.float32, device=e.device)
    return torch.take(t, (e.long() + 126).clamp(0, 252))


def _row_exp(m):
    """k для каждой строки: сумма модулей строки * 2^k лежит в [1/4, 1/2)."""
    return -(torch.frexp(m.abs().sum(dim=1))[1] + 1).clamp(-125, 125)


class Branch:
    def __init__(self, loras, device):
        """loras: [(up [out, r], down [r, in], множитель)]; несколько LoRA складываются в одну по рангу."""
        c0 = loras[0][2]
        a = torch.cat([_plain(d).to(device, torch.float32) for _, d, _ in loras], dim=0)
        b = torch.cat([_plain(u).to(device, torch.float32) * (s / c0) for u, _, s in loras], dim=1)
        ka = _row_exp(a)
        self.a = (a * _pow2(ka)[:, None]).to(torch.float16)
        b = b * _pow2(-ka)[None, :]
        kb = _row_exp(b)
        self.b = (b * _pow2(kb)[:, None]).to(torch.float16)
        self.c = _pow2(-kb) * c0
        self.ok = bool(torch.stack([torch.isfinite(t).all() for t in (self.a, self.b, self.c)]).all())
        self.bytes = sum(t.numel() * t.element_size() for t in (self.a, self.b, self.c))

    def to(self, device):
        n = object.__new__(Branch)
        n.a, n.b, n.c = (t.to(device, non_blocking=device.type == "cuda") for t in (self.a, self.b, self.c))
        n.ok, n.bytes = self.ok, self.bytes
        return n


def plain_loras(patches, shape):
    """([(up, down, множитель)], None), если все заплаты — простые LoRA линейного слоя; иначе (None, причина)."""
    from comfy.weight_adapter.lora import LoRAAdapter
    out = []
    for strength, v, strength_model, offset, function in patches:
        if type(v) is not LoRAAdapter:
            return None, "patch %s" % (getattr(v, "name", None) or type(v).__name__)
        if offset is not None or function is not None or strength_model != 1.0:
            return None, "offset, function or model strength"
        if len(v.weights) != 6 or any(x is not None for x in v.weights[3:]):
            return None, "mid, dora or reshape"
        up, down, alpha = v.weights[:3]
        if up.ndim != 2 or down.ndim != 2 or (up.shape[0], down.shape[1]) != tuple(shape) or up.shape[1] != down.shape[0]:
            return None, "factor shapes %s x %s for weight %s" % (tuple(up.shape), tuple(down.shape), tuple(shape))
        scale = float(strength) * (float(alpha) / down.shape[0] if alpha is not None else 1.0)
        if scale != scale or abs(scale) == float("inf"):
            return None, "scale %s" % scale
        if scale != 0.0:
            out.append((up, down, scale))
    return out, None


class WeightExt:
    """Состояние одной подключённой модели (живёт в _State узла)."""

    def __init__(self, lora, kernel):
        self.lora, self.kernel = lora, kernel
        self.budget = int(float(os.environ.get(ENV_CACHE) or 2048) * 1048576)
        self.cache = {}          # ключ слоя -> (подпись заплат, карта, Branch | None, ссылки на заплаты)
        self.on_card = 0         # байтов A и B на карте
        self.in_ram = 0
        self.why = {}            # ключ слоя -> почему LoRA идёт штатным путём
        self.n_branch = 0        # умножений с веткой
        self.n_kernel = {}       # тип -> распаковок ядром
        self.n_stock = {}        # тип -> распаковок штатным кодом внутри scope
        self.path = {}           # карта -> путь к ядру | None
        _LIVE.add(self)
        self.drop_branch = False  # только для контроля: ветка не прибавляется, вес без LoRA
        self._now = None

    # ---- подключение

    def attach(self, patcher, dm):
        self.hook(dm)
        from comfy.patcher_extension import CallbacksMP
        # unpatch_all=False — ComfyUI лишь меняет одну ветку той же модели на другую (так начинается каждый новый сэмплер)
        patcher.add_callback(CallbacksMP.ON_DETACH, lambda _, unpatch_all=True: self.release() if unpatch_all else None)

    def hook(self, dm):
        for mod in dm.modules():
            g = _gguf_globals(mod)
            if g is not None:
                _hook(g)

    @contextlib.contextmanager
    def scope(self):
        for other in [e for e in _LIVE if e is not self]:
            other.release()              # A и B на карте держит только модель, которая сейчас считается
        prev = getattr(_TLS, "ext", None)
        _TLS.ext = self
        try:
            yield self
        finally:
            _TLS.ext = prev

    def release(self):
        self.cache.clear()
        self.on_card = self.in_ram = 0

    # ---- распаковка

    def dequant(self, tensor, dtype, dequant_dtype):
        """Результат штатной dequantize_tensor, посчитанный ядром, либо None."""
        q = getattr(getattr(tensor, "tensor_type", None), "name", None)
        if q in (None, "F32", "F16"):
            return None
        out = None
        if q in KERNELS and tensor.is_cuda and (dequant_dtype in (None, torch.float16)
                                                or (dequant_dtype == "target" and dtype in (None, torch.float16))):
            raw = tensor.as_subclass(torch.Tensor)
            dev = raw.device
            if dev not in self.path:
                self.path[dev] = kernel_ready(dev)
            if self.path[dev]:
                out = kernel_dequant(raw, q, getattr(tensor, "tensor_shape", raw.shape), self.path[dev])
        n = self.n_stock if out is None else self.n_kernel
        n[q] = n.get(q, 0) + 1
        return out if out is None or dtype is None else out.to(dtype)

    # ---- LoRA

    def branch_for(self, mod, key, device):
        groups = getattr(mod.weight, "patches", None)
        if not groups:
            return None
        if _gguf_globals(mod) is None or not mod.is_ggml_quantized():
            if key not in self.why:
                self.why[key] = "not a ComfyUI-GGUF layer"
                LOG.info("Cmp50QwenSafe: %s: LoRA is added to the weight the stock way (%s)", key, self.why[key])
            return None
        patches = [p for ps, _ in groups for p in ps]
        if not patches:
            return None
        ident = tuple((id(p[1]), p[0], p[2], p[3], id(p[4])) for p in patches)
        hit = self.cache.get(key)
        if hit is None or hit[0] != ident or hit[1] != device:
            old = self.cache.pop(key, (0, 0, None))[2]      # заплату сменили без выгрузки модели: место прежних A и B свободно
            if old is not None and device.type == "cuda":
                if old.a.is_cuda:
                    self.on_card -= old.bytes
                else:
                    self.in_ram -= old.bytes
            self.why.pop(key, None)
            hit = self.cache[key] = (ident, device, self._make(mod, key, patches, device), patches)
        br = hit[2]
        return br if br is None or br.a.device == device else br.to(device)

    def _make(self, mod, key, patches, device):
        shape = getattr(mod.weight, "tensor_shape", mod.weight.shape)
        loras, why = plain_loras(patches, shape)
        if why is None and mod.dequant_dtype not in (None, "target", torch.float16, torch.float32):
            why = "dequant_dtype %s" % mod.dequant_dtype
        br = None
        if why is None:
            # все множители нулевые: LoRA нет, но и штатный путь прибавил бы ноль
            br = Branch(loras, device) if loras else None
            if br is not None and not br.ok:
                br, why = None, "factors are not finite"
            elif br is None:
                why = "zero strength"
        if why is not None:
            self.why[key] = why
            LOG.info("Cmp50QwenSafe: %s: LoRA is added to the weight the stock way (%s)", key, why)
            return None
        if device.type == "cuda":
            import comfy.model_management as mm
            if self.on_card + br.bytes > self.budget or mm.get_free_memory(device) < br.bytes + FREE_MARGIN:
                if not self.in_ram:
                    LOG.warning("Cmp50QwenSafe: no room on the card for LoRA factors after %d MiB, the rest stays in RAM (slower)",
                                self.on_card >> 20)
                self.in_ram += br.bytes
                return br.to(torch.device("cpu"))
            self.on_card += br.bytes
        return br

    @contextlib.contextmanager
    def weight_bias(self, mod, key, device, stock):
        """Замена _weight_bias узла: (вес fp16, смещение fp32). Если LoRA пойдёт веткой, вес отдаётся без неё."""
        self._now = None
        br = self.branch_for(mod, key, device) if self.lora else None
        if br is None:
            with stock(mod, device) as wb:
                yield wb
            return
        w = _gguf_globals(mod)["dequantize_tensor"](mod.weight.to(device), torch.float16, mod.dequant_dtype)
        b = None if mod.bias is None else _plain(mod.get_weight(mod.bias.to(device), torch.float32)).to(device, torch.float32)
        self._now = br
        yield _plain(w), b

    def add_lora(self, x16, y, gemm):
        """y = W x / s (fp16) -> (W x + c B A x) / s в fp32. Без ветки y возвращается как есть."""
        br, self._now = self._now, None
        if br is None:
            return y
        self.n_branch += 1
        y = y.to(torch.float32)
        if self.drop_branch:
            return y
        return y.addcmul_(gemm(gemm(x16, br.a), br.b).to(torch.float32), br.c)

    def report(self):
        return "lora_branch=%d lora_stock_layers=%d lora_card=%dMiB lora_ram=%dMiB kernel=%s stock_unpack=%s" % (
            self.n_branch, len(self.why), self.on_card >> 20, self.in_ram >> 20, self.n_kernel or 0, self.n_stock or 0)
