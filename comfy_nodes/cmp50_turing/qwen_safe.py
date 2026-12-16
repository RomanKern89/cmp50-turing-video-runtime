# -*- coding: utf-8 -*-
"""Cmp50QwenSafe v4 — Qwen-Image (20B, 2512 / Edit-2511) with FP16 tensor-core GEMMs on Turing (CMP 50HX).

Почему: у sm_75 нет bf16, ComfyUI считает Qwen-Image целиком в fp32 (~10.7 TFLOPS вместо ~70 у fp16-GEMM),
а чистый fp16 даёт inf/NaN — поток и выходы проекций выходят за 65504.

Что делает узел (CMP50-ENGINE-PLAN-2026-12-16.md, 5.3, версия 1):
  * подменяются только attn.forward, img_mlp.forward и txt_mlp.forward каждого блока. Они принимают и возвращают
    ИСТИННЫЕ значения в fp32, поэтому остаточный поток, LayerNorm, модуляция, gate и сложение остаются штатным кодом
    ComfyUI в fp32;
  * каждое матричное умножение считается в fp16 как W * (x / s), s = 2^(d + e): d >= 0 — динамическая часть, она
    приводит вход к 2^15; e — показатель слоя, запас СВЕРХ неё на усиление самого слоя (от величины входа не зависит).
    У проекций Qwen есть смещение, а W(x/s) + b != (Wx + b)/s, поэтому слой вызывается без смещения:
    y = fp32(W16 @ x16) * s + b32;
  * RMSNorm для q/k и RoPE — fp32 на истинных значениях, внимание — fp16 (или INT8, если выбран ModelAttentionBackend);
    v делится на свою степень двойки (внимание линейно по v), множитель возвращается на выходной проекции;
  * веса (v4), модуль qwen_weights.py рядом с этим файлом, обе части включаются переменными окружения и по умолчанию выключены
    (тогда счёт побитно как в v3): CMP50_QWEN_GGUF_KERNEL=1 — распаковка Q5_K/Q6_K/Q8_0 своим ядром, бит в бит со штатной;
    CMP50_QWEN_LORA_BRANCH=1 — LoRA боковой веткой вместо прибавки к весу с округлением до fp16;
  * слитные ядра (Q1f), модуль qwen_elem.py рядом: CMP50_QWEN_FUSED=1 — цепочки поэлементных операций (масштаб, перевод типа,
    прибавка ветки LoRA и смещения, GELU, максимумы для стража) одним проходом по памяти вместо нескольких; ответ тот же. Без
    переменной счёт идёт прежними строками;
  * внимание (v3), параметр attention_mode либо переменная CMP50_QWEN_ATTN_MODE (сильнее параметра):
      center (по умолчанию) — fp16, но из ключей до округления в fp32 вычтено их среднее по ключам, своё у каждой головы и
        каждого примера батча. q(k - c) = qk - qc, а qc — одно число на всю строку, поэтому softmax не меняется ни с маской,
        ни с референсами. У блока 0 Qwen-Image общая часть ключей огромна: без вычитания её округление давало 56 % ошибки
        внимания и почти всю ошибку узла на первых шагах (замер Q1c, 2026-12-16: шаг 1 — 0.109 без него, 0.026 с ним, 0.024 с
        вниманием в fp32; время как у обычного fp16);
      sigma — запасной: внимание в fp32, пока сигма шага >= attn_fp32_sigma (переменная CMP50_QWEN_ATTN_FP32_SIGMA), затем
        обычное fp16;
      off — обычное fp16, побитно как в v1.
    Если q или k - c не помещается в fp16, под-блок считается штатным fp32-кодом. Чужая подмена внимания
    (optimized_attention_override: выбор INT8-ядра, разрежённое внимание) получает те же fp16-тензоры с вычтенным средним. В
    fp32 ей отдавать нельзя: Block Sparse Attention из ComfyUI переводит fp32 в bf16, а он на CMP роняет карту. Поэтому при
    такой подмене режим sigma остаётся в fp16;
  * GELU — fp32 кусками по токенам;
  * страж: для каждого слоя запоминается максимум модуля входа и выхода, раз на под-блок делается одно чтение с карты.
    Слой, у которого вход конечен, а fp16-выход нет, получает e += 4, под-блок пересчитывается. При e = 16 слой
    навсегда считается в fp32 (fp32_layers). Если поднимать нечего, а результат не конечен — весь под-блок считается
    штатным fp32-кодом (fp32_fallbacks);
  * показатели хранятся в user/cmp50_qwen_scales.json: второй прогон сразу идёт с верным масштабом. Они только растут,
    поэтому и разовый сбой карты навсегда оставит слой в fp32 (в журнале будет WARNING). Сброс: задать узлу новый
    table_tag, либо остановить ComfyUI, удалить файл (или строки слоя) и запустить снова.

Диагностика (Q1b), только через переменные окружения, по умолчанию выключена и ничего не меняет:
  CMP50_QWEN_ATTN_FP32=1    внимание в fp32 (слои остаются в fp16);
  CMP50_QWEN_LINEAR_FP32=1  все 12 слоёв каждого блока в fp32 (внимание остаётся в fp16);
  CMP50_QWEN_TEXT_FP32=1    в fp32 только слои текстового потока: add_q/add_k/add_v_proj, to_add_out, txt_mlp fc1/fc2.
Читаются при подключении узла к модели (patch), а не при каждом счёте.

Не использует bf16, FP8 и fp16_accumulation. Прочие модели проходят без изменений.
"""
import contextlib
import inspect
import json
import logging
import os
import threading
import time
import types

import torch
import torch.nn.functional as F

LOG = logging.getLogger("cmp50_turing")
VERSION = 4
TABLE_VERSION = 2        # смысл показателя в таблице: 1 — абсолютный пол масштаба, 2 — запас сверх динамической части
LAYERS_PER_BLOCK = 12    # внимание: 3 + 3 проекции и 2 выходные; MLP: 2 x 2
E_STEP = 4
E_FP32 = 16              # показатель, при котором слой уходит в fp32
IN_LIMIT = 32768.0       # вход fp16-умножения держим не выше 2^15 (запас 2x до 65504)
GELU_CHUNK = 4096        # токенов за раз
_POW2_N = 64
DIAG_ENV = {"attn32": "CMP50_QWEN_ATTN_FP32", "lin32": "CMP50_QWEN_LINEAR_FP32", "txt32": "CMP50_QWEN_TEXT_FP32"}
SIGMA_ENV = "CMP50_QWEN_ATTN_FP32_SIGMA"
SIGMA_DEFAULT = 0.95     # режим sigma: внимание в fp32, пока сигма шага не ниже; 0 — никогда
MODE_ENV = "CMP50_QWEN_ATTN_MODE"
ATTN_MODES = ("center", "sigma", "off")
_TXT_KEYS = (".attn.add_q", ".attn.add_k", ".attn.add_v", ".attn.to_add_out", ".txt_mlp.fc1", ".txt_mlp.fc2")
_LOCK = threading.Lock()
_ATTN_ARGS = ["self", "hidden_states", "encoder_hidden_states", "encoder_hidden_states_mask", "attention_mask",
              "image_rotary_emb", "transformer_options"]


# ---------------------------------------------------------------- таблица показателей

def _scale_file():
    p = os.environ.get("CMP50_QWEN_SCALES")
    if p:
        return p
    try:
        import folder_paths
        d = folder_paths.get_user_directory()
    except Exception:  # noqa: BLE001
        d = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(d, "cmp50_qwen_scales.json")


def _load_scales():
    p = _scale_file()
    try:
        with open(p, encoding="utf-8") as f:
            return {str(k): int(v) for k, v in json.load(f).items()}
    except FileNotFoundError:
        return {}
    except Exception:  # noqa: BLE001
        LOG.warning("Cmp50QwenSafe: scale table %s is unreadable, starting from zero", p, exc_info=True)
        return {}


def _save_scales(table):
    p = _scale_file()
    with _LOCK:
        cur = _load_scales()
        for k, v in table.items():
            cur[k] = max(int(v), int(cur.get(k, 0)))
        tmp = "%s.%d.tmp" % (p, os.getpid())
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(cur, f, indent=0, sort_keys=True)
        os.replace(tmp, p)


def _diag_switches():
    out = {}
    for name, var in DIAG_ENV.items():
        v = os.environ.get(var) or "0"
        if v not in ("0", "1"):
            raise ValueError("%s must be 0 or 1, got %r" % (var, v))
        out[name] = v == "1"
    return out


def _sigma_threshold(value):
    """Порог сигмы: переменная окружения сильнее значения узла. Непонятное значение — ошибка, а не молчаливое «выключено»."""
    env = (os.environ.get(SIGMA_ENV) or "").strip().lower()
    if env:
        value = 0.0 if env == "off" else env
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = -1.0
    if not 0.0 <= v <= 1.0:
        raise ValueError("%s must be a number from 0 (off) to 1%s, got %r" % (
            SIGMA_ENV if env else "attn_fp32_sigma", " or off" if env else "", value))
    return v


def _attn_mode(value):
    """Режим внимания: переменная окружения сильнее значения узла."""
    env = (os.environ.get(MODE_ENV) or "").strip().lower()
    mode = env or value
    if mode not in ATTN_MODES:
        raise ValueError("%s must be one of %s, got %r" % (MODE_ENV if env else "attention_mode", ", ".join(ATTN_MODES), mode))
    return mode


def _weight_ext():
    """qwen_weights.py (ветка LoRA, ядро распаковки GGUF) — только если он включён переменной окружения; иначе None."""
    if all((os.environ.get(v) or "0") == "0" for v in ("CMP50_QWEN_LORA_BRANCH", "CMP50_QWEN_GGUF_KERNEL")):
        return None
    if __package__:
        from . import qwen_weights
    else:
        import importlib.util
        import sys
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen_weights.py")
        name = "cmp50_qwen_weights:" + path      # один модуль на процесс: у него общее состояние с подменой в ComfyUI-GGUF
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, path)
            sys.modules[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(sys.modules[name])
        qwen_weights = sys.modules[name]
    return qwen_weights.from_env()


def _fused():
    """qwen_elem.py (слитные поэлементные ядра) — только если включён CMP50_QWEN_FUSED; иначе None."""
    if (os.environ.get("CMP50_QWEN_FUSED") or "0") == "0":
        return None
    if __package__:
        from . import qwen_elem
    else:
        import importlib.util
        import sys
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen_elem.py")
        name = "cmp50_qwen_elem:" + path.replace(".", "_")      # с точкой в имени модуль считал бы себя частью пакета
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, path)
            sys.modules[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(sys.modules[name])
        qwen_elem = sys.modules[name]
    return qwen_elem.from_env()


class _State:
    def __init__(self, prefix, guard=True, persist=True, attn_sigma=0.0, center=False):
        self.prefix = prefix
        self.guard = guard
        self.persist = persist
        self.exp = {k[len(prefix):]: v for k, v in _load_scales().items() if k.startswith(prefix)} if persist else {}
        self.calls = 0            # под-блоков
        self.recomputes = 0       # пересчётов под-блока из-за inf
        self.fallbacks = 0        # под-блоков, посчитанных штатным fp32-кодом
        self.fp32_layer_calls = 0  # вызовов слоёв с e = 16
        self.fp16_calls = 0       # умножений, действительно посчитанных в fp16
        self.native_calls = 0     # слоёв с int8-весами, отданных штатному коду
        self.peak_in = {}         # ключ слоя -> максимум |входа| (истинные значения)
        self.peak_out = {}        # ключ слоя -> максимум |W x| без смещения (истинные значения)
        self.test_e_shift = 0     # только для тестов: намеренно занизить показатель
        self.diag = _diag_switches()
        self.ext = _weight_ext()  # ветка LoRA и ядро распаковки; None = прежний путь
        self.fused = _fused()     # слитные поэлементные ядра; None = цепочки torch
        self.attn_sigma = attn_sigma
        self.center = center
        self.centered = 0                          # из них в fp16 с вычтенным средним ключей
        self.attn_calls = {"fp32": 0, "fp16": 0}   # попыток посчитать внимание (пересчёты стража входят)
        self._sigma = (None, None)                 # (тензор sigmas этого шага, его максимум): одно чтение с карты на шаг
        self._warned = False
        self.fp32_keys = set()    # слои, хотя бы раз посчитанные в fp32 (стражем или переключателем)
        self.dirty = False
        self.new_fp32 = []        # слои, ушедшие в fp32 после последней записи таблицы

    def e(self, key):
        return self.exp.get(key, 0)

    def is32(self, key):
        """Слой считается в fp32: так решил страж (показатель 16) либо диагностический переключатель."""
        return self.e(key) >= E_FP32 or self.diag["lin32"] or (self.diag["txt32"] and key.endswith(_TXT_KEYS))

    def attn32(self, transformer_options):
        """Считать ли внимание в fp32: диагностический переключатель либо (режим sigma) сигма шага не ниже порога."""
        if self.diag["attn32"]:
            return True
        if self.center or self.attn_sigma <= 0:
            return False
        if "optimized_attention_override" in transformer_options:      # см. описание: fp32 там может стать bf16
            if not self._warned:
                LOG.warning("Cmp50QwenSafe: attention is overridden by another node, sigma mode stays in FP16. Use mode center")
                self._warned = True
            return False
        t = transformer_options.get("sigmas")
        if t is None:
            if not self._warned:
                LOG.warning("Cmp50QwenSafe: the sampler gives no sigmas, attention stays in FP32 on every step (slower, safe)")
                self._warned = True
            return True
        if self._sigma[0] is not t:                # ссылка на сам тензор: сравнение по is не спутает новый со старым
            self._sigma = (t, float(t.max()))
        return self._sigma[1] >= self.attn_sigma

    def bump(self, key):
        e = self.e(key)
        if e >= E_FP32:
            return False
        self.exp[key] = min(e + E_STEP, E_FP32)
        self.dirty = True
        if self.exp[key] >= E_FP32:
            self.new_fp32.append(key)
        LOG.info("Cmp50QwenSafe: %s overflowed in FP16 -> %s", key,
                 "FP32 layer" if self.exp[key] >= E_FP32 else "scale 2^%d" % self.exp[key])
        return True

    def flush(self):
        if self.dirty and self.persist:
            _save_scales({self.prefix + k: v for k, v in self.exp.items()})
            if self.new_fp32:
                LOG.warning("Cmp50QwenSafe: layers switched to FP32 PERMANENTLY in %s: %s. If this was a one-off card fault, "
                            "use a new table_tag, or stop ComfyUI and delete these entries", _scale_file(),
                            ", ".join(self.new_fp32))
        self.dirty = False
        self.new_fp32 = []

    def counters(self):
        return {"calls": self.calls, "recomputes": self.recomputes, "fp32_fallbacks": self.fallbacks,
                "fp16_calls": self.fp16_calls, "fp32_layer_calls": self.fp32_layer_calls, "native_calls": self.native_calls,
                "scaled_layers": sum(1 for v in self.exp.values() if 0 < v < E_FP32),
                "fp32_layers": sum(1 for v in self.exp.values() if v >= E_FP32)}

    def report(self):
        return " ".join("%s=%d" % kv for kv in self.counters().items())


# ---------------------------------------------------------------- арифметика

_POW2 = {}


def _pow2_table(device):
    t = _POW2.get(device)
    if t is None:
        # таблица, а не torch.exp2/pow: степень двойки обязана быть точной на любом устройстве
        t = _POW2[device] = torch.tensor([2.0 ** i for i in range(_POW2_N)], dtype=torch.float32, device=device)
    return t


def _minmax(t):
    if t.numel() == 0:
        z = torch.zeros((), dtype=torch.float32, device=t.device)
        return z, z
    lo, hi = torch.aminmax(t)        # NaN распространяется, inf виден
    return lo.float(), hi.float()


def _absmax(t):
    lo, hi = _minmax(t)
    return torch.maximum(-lo, hi)


def _scale_for(amax, extra):
    """s = 2^(max(d, 0) + extra), d = ceil(log2(amax / IN_LIMIT)) — 0-мерный тензор на карте, без чтения на хост."""
    e = torch.ceil(torch.log2(amax / IN_LIMIT))
    e = torch.nan_to_num(e, nan=0.0, posinf=_POW2_N - 1, neginf=0.0).clamp(min=0)
    e = (e + max(extra, 0)).clamp(max=_POW2_N - 1)
    return torch.take(_pow2_table(amax.device), e.long())


def _center_keys(k):
    """k (B, H, ключи, D) минус среднее по ключам: один и тот же сдвиг для всех ключей головы, softmax не меняется."""
    return k - k.mean(dim=2, keepdim=True)


def _gemm16(x16, w16):
    """Единственное место, где считается fp16-умножение (тензорные ядра, накопление FP32 внутри cuBLAS)."""
    return F.linear(x16, w16)


def _plain(t):
    return t.as_subclass(torch.Tensor) if type(t) is not torch.Tensor else t


@contextlib.contextmanager
def _weight_bias(mod, device, dtype=torch.float16):
    """Вес слоя в fp16 и смещение в fp32 — тем же путём (распаковка GGUF, LoRA, подкачка), что у штатного слоя.
    Другой dtype (fp32) берёт только сценарий диагностики."""
    import comfy.ops
    if hasattr(mod, "is_ggml_quantized") and mod.is_ggml_quantized():
        # cast_bias_weight() из ComfyUI-GGUF сначала округляет смещение до типа веса, поэтому берём раздельно
        w = mod.get_weight(mod.weight.to(device), dtype).to(device=device, dtype=dtype)
        b = None
        if mod.bias is not None:
            b = mod.get_weight(mod.bias.to(device), torch.float32).to(device=device, dtype=torch.float32)
        yield _plain(w), (None if b is None else _plain(b))
        return
    with comfy.ops.CastBiasWeightContext(mod, None, dtype=dtype, device=device, bias_dtype=torch.float32,
                                         offloadable=True) as (w, b):
        w = w.to(dtype=dtype)
        if isinstance(w, comfy.ops.QuantizedTensor):
            w = w.dequantize().to(dtype)
        # клон: при подкачке смещение лежит в общем буфере, который после выхода из контекста переиспользуется
        yield _plain(w), (None if b is None else _plain(b).to(torch.float32, copy=True))


def _is_native_int8(mod):
    """int8-веса (W8A8 и т. п.) уже считаются на тензорных ядрах штатным кодом с fp32-входом."""
    return getattr(mod, "layout_type", None) is not None and "int8" in str(getattr(mod, "quant_format", "")).lower()


class _Src:
    """fp32-вход нескольких слоёв: максимум модуля и fp16-копии считаются один раз."""

    def __init__(self, x, fused=None):
        self.x = x
        self.fused = fused
        self.amax = _absmax(x) if fused is None else fused.absmax(x)
        self.cache = {}

    def scaled(self, e):
        r = self.cache.get(e)
        if r is None:
            s = _scale_for(self.amax, e)
            x16 = (self.x * (1.0 / s)).to(torch.float16) if self.fused is None else self.fused.cast(self.x, s)
            r = self.cache[e] = (x16, s)
        return r


class _Runner:
    """Одна попытка посчитать под-блок."""

    def __init__(self, st):
        self.st = st
        self.keys = []
        self.vals = []

    def _note(self, key, ain, aout, s):
        self.keys.append(key)
        self.vals.append(torch.stack((ain.float(), aout.float(), s.float())))

    def absmax(self, t):
        return _absmax(t) if self.st.fused is None else self.st.fused.absmax(t)

    def fits(self, key, *t16):
        """Операнды без своего масштаба: inf после округления до fp16 виден стражу как негодный вход -> под-блок в fp32.
        Нужна именно проверка операнда: -inf в ключе может тихо обнулить вес ключа, и ответ останется конечным."""
        top = torch.stack([_absmax(t) for t in t16]).max()
        self._note(key, top, top, torch.ones((), device=top.device))

    def _fp32(self, mod, key, x32, ain):
        y = _plain(mod(x32)).to(torch.float32)
        self._note(key, ain, _absmax(y), torch.ones((), device=y.device))
        return y

    def lin(self, mod, key, src=None, x16=None, pre=None, ain=None):
        """Слой без смещения в fp16. Вход: src (fp32, истинные значения) либо x16 = истинное/pre.
        Выход: (y, s, b): истинное = y * s + b; при s = None выход y уже истинный (fp32)."""
        st = self.st
        e = st.e(key)
        native = _is_native_int8(mod)
        if native or st.is32(key):
            if native:
                st.native_calls += 1
            else:
                st.fp32_layer_calls += 1
                st.fp32_keys.add(key)
            if src is not None:
                return self._fp32(mod, key, src.x, src.amax), None, None
            return self._fp32(mod, key, x16.float() * pre, ain * pre), None, None
        e = max(e + st.test_e_shift, 0)
        if src is not None:
            x, s = src.scaled(e)
            ain = src.amax
        else:
            x, s = (x16, pre) if e == 0 else (x16 * (2.0 ** -e), pre * (2.0 ** e))
            ain = ain * pre
        ext = st.ext
        with (_weight_bias(mod, x.device) if ext is None else ext.weight_bias(mod, key, x.device, _weight_bias)) as (w, b):
            y = _gemm16(x, w)
            st.fp16_calls += int(x.dtype == w.dtype == y.dtype == torch.float16)
            if st.fused is not None:                 # сумму, масштаб, смещение и максимум для стража даст одно ядро: true() или _mlp_fp16
                return st.fused.pending(ext, x, y, _gemm16, key, ain), s, b
            if ext is not None:
                y = ext.add_lora(x, y, _gemm16)      # с веткой y уже в fp32, масштаб и смещение — как обычно, в true()
        self._note(key, ain, _absmax(y), s)
        return y, s, b

    def true(self, y, s, b):
        if s is None:
            return y
        if self.st.fused is not None:
            out, top = self.st.fused.out(y, s, b)
            self._note(y.key, y.ain, top, s)
            return out
        y = y.to(torch.float32).mul_(s)
        return y if b is None else y.add_(b)

    def analyse(self):
        """Чтение с карты: список (ключ, вход конечен, выход конечен)."""
        st = self.st
        res = []
        for key, (ain, aout, s) in zip(self.keys, torch.stack(self.vals).tolist()):
            fin_in, fin_out = abs(ain) < float("inf"), abs(aout) < float("inf")   # NaN < inf -> False
            if fin_in:
                st.peak_in[key] = max(st.peak_in.get(key, 0.0), ain)
            if fin_in and fin_out:
                st.peak_out[key] = max(st.peak_out.get(key, 0.0), aout * s)
            res.append((key, fin_in, fin_out))
        return res


def _attn_fp16(run, name, qm, attn, img, txt, txt_mask, rope, transformer_options):
    """Attention.forward из qwen_image/model.py: те же шаги, умножения в fp16, остальное в fp32."""
    b, n_img, n_txt, heads = img.shape[0], img.shape[1], txt.shape[1], attn.heads
    transformer_patches = transformer_options.get("patches", {})
    extra_options = transformer_options.copy()
    si, st_ = _Src(img, run.st.fused), _Src(txt, run.st.fused)

    def proj(mod, key, src, n):
        y = run.true(*run.lin(mod, name + "." + key, src=src))
        return y.view(b, n, heads, -1).transpose(1, 2)

    q = torch.cat([attn.norm_added_q(proj(attn.add_q_proj, "add_q", st_, n_txt).contiguous()),
                   attn.norm_q(proj(attn.to_q, "to_q", si, n_img).contiguous())], dim=2)
    k = torch.cat([attn.norm_added_k(proj(attn.add_k_proj, "add_k", st_, n_txt).contiguous()),
                   attn.norm_k(proj(attn.to_k, "to_k", si, n_img).contiguous())], dim=2)
    v = torch.cat([proj(attn.add_v_proj, "add_v", st_, n_txt), proj(attn.to_v, "to_v", si, n_img)], dim=2)
    del si, st_

    mask = None
    if txt_mask is not None:
        mask = torch.zeros((b, 1, n_txt + n_img), dtype=torch.float32, device=img.device)
        mask[:, 0, :n_txt] = txt_mask

    extra_options["img_slice"] = [n_txt, q.shape[2]]
    for p in transformer_patches.get("attn1_patch", ()):     # заплатки видят истинные fp32-значения
        out = p(q, k, v, pe=rope, attn_mask=txt_mask, extra_options=extra_options)
        q, k, v, rope, txt_mask = (out.get("q", q), out.get("k", k), out.get("v", v), out.get("pe", rope),
                                   out.get("attn_mask", txt_mask))

    attn32 = run.st.attn32(transformer_options)
    run.st.attn_calls["fp32" if attn32 else "fp16"] += 1
    dt = torch.float32 if attn32 else torch.float16
    center = run.st.center and not attn32
    fused = None if attn32 else run.st.fused
    if fused is not None and center:
        q, k, top = fused.qk(qm.apply_rope1(q, rope), qm.apply_rope1(k, rope))
        run.st.centered += 1
        run._note(name + ".qk", top, top, torch.ones((), device=top.device))
    else:
        q = qm.apply_rope1(q, rope).to(dt)
        k = qm.apply_rope1(k, rope)
        k = (_center_keys(k) if center else k).to(dt)
        if center:
            run.st.centered += 1
            run.fits(name + ".qk", q, k)
    sv = _scale_for(run.absmax(v), 0)
    if not attn32:
        v = (v * (1.0 / sv)).to(torch.float16) if fused is None else fused.cast(v, sv)
    if mask is not None:
        mask = mask.clamp(min=torch.finfo(dt).min).to(dt)
    box = qm.AttentionTensorContainer
    q, k, v = box(q), box(k), box(v)
    out = qm.optimized_attention_masked(q, k, v, heads, mask, transformer_options=transformer_options,
                                        skip_reshape=True, preferred_attention=attn.comfy_attention)
    del q, k, v
    out = out.to(dt)
    o_txt, o_img = out[:, :n_txt, :], out[:, n_txt:, :]

    def proj_out(mod, key, o):
        if attn32:                # выход внимания истинный (fp32); масштаб для слоя — тот же sv, чтобы менялось одно внимание
            if run.st.is32(name + key):
                return run.true(*run.lin(mod, name + key, src=_Src(o, run.st.fused)))
            o = (o * (1.0 / sv)).to(torch.float16)
        return run.true(*run.lin(mod, name + key, x16=o, pre=sv, ain=run.absmax(o)))
    y_img = attn.to_out[1](proj_out(attn.to_out[0], ".to_out", o_img))
    y_txt = proj_out(attn.to_add_out, ".to_add_out", o_txt)
    return y_img, y_txt


def _mlp_fp16(run, name, ff, x):
    """FeedForward: fc1 (fp16) -> GELU на истинных значениях (fp32, кусками) -> fc2 (fp16)."""
    act, fc2 = ff.net[0], ff.net[2]
    y, s, b = run.lin(act.proj, name + ".fc1", src=_Src(x, run.st.fused))
    k2 = name + ".fc2"
    fused = None if s is None else run.st.fused
    if fused is not None:
        amax, hi = fused.maxes(y)
        run._note(y.key, y.ain, amax, s)
        if run.st.is32(k2) or _is_native_int8(fc2) or act.approximate != "tanh":
            fused.refuse("gelu_scale", "fc2 is not FP16 or GELU is not tanh")
            y, fused = fused.plain(y), None
    n = x.shape[1]

    def gelu(i):
        t = y[:, i:i + GELU_CHUNK]
        if s is not None:
            t = t.to(torch.float32).mul_(s)
            t = t if b is None else t.add_(b)
        return F.gelu(t, approximate=act.approximate)

    # gelu(t) <= max(t, 0), |gelu| < 0.2 при t < 0: по максимуму t масштаб второго слоя известен до счёта GELU
    if fused is None:
        hi = _minmax(y)[1]
    if s is not None:
        hi = hi * s
        hi = hi if b is None else hi + b.max()
    top = hi.clamp(min=0.2)
    if run.st.is32(k2) or _is_native_int8(fc2):
        a = torch.cat([gelu(i) for i in range(0, n, GELU_CHUNK)], dim=1)
        one = torch.ones((), device=a.device)
        y2, s2, b2 = run.lin(fc2, k2, x16=a, pre=one, ain=top)
    else:
        pre = _scale_for(top, 0)
        if fused is not None:
            a = fused.gelu(y, s, b, pre, GELU_CHUNK)
        else:
            a = y if y.dtype == torch.float16 else torch.empty(y.shape, dtype=torch.float16, device=y.device)
            for i in range(0, n, GELU_CHUNK):
                a[:, i:i + GELU_CHUNK] = gelu(i).mul_(1.0 / pre).to(torch.float16)
        del y
        y2, s2, b2 = run.lin(fc2, k2, x16=a, pre=pre, ain=top / pre)
    return run.true(y2, s2, b2)


def _run_sub(st, name, fn16, fn32):
    st.calls += 1
    while True:
        run = _Runner(st)
        out = fn16(run)
        if not st.guard:
            return out
        res = run.analyse()
        if all(fi and fo for _, fi, fo in res):
            return out
        del out
        bumped = [st.bump(key) for key, fi, fo in res if fi and not fo]
        if not any(bumped):
            break
        st.recomputes += 1
    st.fallbacks += 1
    LOG.warning("Cmp50QwenSafe: %s is not finite for a reason scaling cannot fix -> stock FP32 sub-block", name)
    return fn32()


# ---------------------------------------------------------------- подмена методов

def _check_layout(qm, dm):
    """Код повторяет шаги Attention.forward, поэтому незнакомую версию модели не трогаем."""
    if list(inspect.signature(qm.Attention.forward).parameters) != _ATTN_ARGS:
        return "unknown Attention.forward signature"
    for need in ("apply_rope1", "AttentionTensorContainer", "optimized_attention_masked"):
        if not hasattr(qm, need):
            return "qwen_image.model has no %s" % need
    for i, blk in enumerate(dm.transformer_blocks):
        if type(blk.attn) is not qm.Attention:
            return "block %d: attention class %s" % (i, type(blk.attn).__name__)
        for ff in (blk.img_mlp, blk.txt_mlp):
            if type(ff) is not qm.FeedForward or len(ff.net) != 3 or type(ff.net[0]) is not qm.GELU:
                return "block %d: MLP class %s" % (i, type(ff).__name__)
    return None


def _make_forwards(qm, st, idx, noscale):
    def attn_forward(self, hidden_states, encoder_hidden_states=None, encoder_hidden_states_mask=None,
                     attention_mask=None, image_rotary_emb=None, transformer_options={}):
        def stock(h, e, r):
            return qm.Attention.forward(self, h, e, encoder_hidden_states_mask, attention_mask, r, transformer_options)

        if noscale:
            st.calls += 1
            a, c = stock(hidden_states.half(), encoder_hidden_states.half(), image_rotary_emb.half())
            return a.float(), c.float()
        name = "b%d.attn" % idx
        return _run_sub(st, name,
                        lambda run: _attn_fp16(run, name, qm, self, hidden_states, encoder_hidden_states,
                                               encoder_hidden_states_mask, image_rotary_emb, transformer_options),
                        lambda: stock(hidden_states, encoder_hidden_states, image_rotary_emb))

    def mlp_forward_for(kind):
        name = "b%d.%s" % (idx, kind)

        def mlp_forward(self, hidden_states, *args, **kwargs):
            if noscale:
                st.calls += 1
                return qm.FeedForward.forward(self, hidden_states.half()).float()
            return _run_sub(st, name, lambda run: _mlp_fp16(run, name, self, hidden_states),
                            lambda: qm.FeedForward.forward(self, hidden_states))
        return mlp_forward

    return attn_forward, mlp_forward_for("img_mlp"), mlp_forward_for("txt_mlp")


def iter_patches(dm, st, noscale=False):
    """(путь внутри diffusion_model, связанный метод) для всех под-блоков; используется узлом и тестами."""
    import comfy.ldm.qwen_image.model as qm
    for i, blk in enumerate(dm.transformer_blocks):
        fa, fi, ft = _make_forwards(qm, st, i, noscale)
        base = "transformer_blocks.%d." % i
        yield base + "attn.forward", types.MethodType(fa, blk.attn)
        yield base + "img_mlp.forward", types.MethodType(fi, blk.img_mlp)
        yield base + "txt_mlp.forward", types.MethodType(ft, blk.txt_mlp)


class Cmp50QwenSafe:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "mode": (["fp16-safe", "off", "fp16-noscale-test"], {"default": "fp16-safe",
                     "tooltip": "fp16-noscale-test = negative control: plain FP16 sub-blocks, no scaling, no checks."}),
            "check_finite": ("BOOLEAN", {"default": True,
                                         "tooltip": "Guard: check every FP16 layer, rescale and recompute on overflow."}),
        }, "optional": {
            "table_tag": ("STRING", {"default": "default",
                                     "tooltip": "Separate exponent table per checkpoint (e.g. 2512, edit2511). "
                                                "A new tag starts an empty table (reset)."}),
            "attn_fp32_sigma": ("FLOAT", {"default": SIGMA_DEFAULT, "min": 0.0, "max": 1.0, "step": 0.01,
                                          "tooltip": "Only for attention_mode = sigma: attention runs in FP32 while the step "
                                                     "sigma is >= this value. CMP50_QWEN_ATTN_FP32_SIGMA overrides it."}),
            "attention_mode": (list(ATTN_MODES), {"default": ATTN_MODES[0],
                               "tooltip": "center = FP16 with the mean key subtracted first (exact for softmax, accurate, "
                                          "fast). sigma = FP32 attention on the first steps (slower). off = plain FP16. "
                                          "CMP50_QWEN_ATTN_MODE overrides it."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "cmp50/turing"
    DESCRIPTION = ("Qwen-Image on Turing: FP32 residual stream, norms, modulation and biases; FP16 tensor-core GEMMs "
                   "and attention with exact power-of-two scaling and an overflow guard. Learned exponents only grow; to "
                   "reset them use a new table_tag, or stop ComfyUI and delete user/cmp50_qwen_scales.json.")

    @staticmethod
    def _compute_dtype(m):
        """Тип счёта ЭТОЙ ветки модели. m.model общий для всех веток: на нём может остаться тип, выставленный соседней
        (ModelComputeDtype fp16), поэтому спрашиваем ModelPatcher — он знает и свои заплатки, и исходное значение.
        Лишний set_model_compute_dtype стоит полной перезагрузки весов (6-10 с)."""
        forced = m.get_model_object("manual_cast_dtype") if hasattr(m.model, "manual_cast_dtype") else None
        if forced is not None:
            return forced
        for name in ("get_dtype", "get_dtype_inference"):
            if hasattr(m.model, name):
                return getattr(m.model, name)()
        return torch.float32

    def patch(self, model, mode, check_finite=True, table_tag="default", attn_fp32_sigma=SIGMA_DEFAULT,
              attention_mode=ATTN_MODES[0]):
        if mode == "off":
            return (model,)
        att = _attn_mode(attention_mode)
        sigma = _sigma_threshold(attn_fp32_sigma) if att == "sigma" else 0.0
        if att != "sigma" and os.environ.get(SIGMA_ENV):
            LOG.warning("Cmp50QwenSafe: %s is ignored, attention mode is %s", SIGMA_ENV, att)
        dm = model.get_model_object("diffusion_model")
        name = type(dm).__name__
        if name != "QwenImageTransformer2DModel":
            LOG.warning("Cmp50QwenSafe: model %s is not supported, passing through unchanged", name)
            return (model,)
        import comfy.ldm.qwen_image.model as qm
        why = _check_layout(qm, dm)
        if why:
            LOG.warning("Cmp50QwenSafe: %s, passing through unchanged", why)
            return (model,)
        m = model.clone()
        dtype = self._compute_dtype(m)
        if dtype != torch.float32:
            LOG.warning("Cmp50QwenSafe: compute dtype was %s, switching the residual stream to FP32", dtype)
            m.set_model_compute_dtype(torch.float32)
        noscale = mode == "fp16-noscale-test"
        st = _State("v%d/%s/%d/%s/" % (TABLE_VERSION, name, len(dm.transformer_blocks), table_tag), guard=check_finite and not noscale,
                    persist=not noscale, attn_sigma=sigma, center=att == "center")
        if any(st.diag.values()):
            LOG.warning("Cmp50QwenSafe: DIAGNOSTIC switches on: %s (slower, not for production)",
                        ", ".join(DIAG_ENV[k] for k, v in st.diag.items() if v))
        if noscale:
            LOG.warning("Cmp50QwenSafe: NEGATIVE CONTROL mode, plain FP16 sub-blocks (results are expected to break)")
        n = 0
        for path, fn in iter_patches(dm, st, noscale):
            m.add_object_patch("diffusion_model." + path, fn)
            n += 1
        prev_wrapper = m.model_options.get("model_function_wrapper")

        def step_wrapper(apply_model, args):
            r0, f0, t0, c0 = st.recomputes, st.fallbacks, time.time(), dict(st.attn_calls)
            with contextlib.nullcontext() if st.ext is None else st.ext.scope():
                if prev_wrapper is not None:
                    out = prev_wrapper(apply_model, args)
                else:
                    out = apply_model(args["input"], args["timestep"], **args["c"])
            if st.ext is not None:
                LOG.info("Cmp50QwenSafe weights: %s", st.ext.report())
            if st.fused is not None:
                LOG.info("Cmp50QwenSafe fused: %s", st.fused.report())
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            st.flush()
            LOG.info("Cmp50QwenSafe step: %.2fs %s (this step: +%d recomputes, +%d fp32 fallbacks, attention %s fp32/fp16 %d/%d)",
                     time.time() - t0, st.report(), st.recomputes - r0, st.fallbacks - f0, att,
                     st.attn_calls["fp32"] - c0["fp32"], st.attn_calls["fp16"] - c0["fp16"])
            return out

        m.set_model_unet_function_wrapper(step_wrapper)
        m.set_attachments("cmp50_qwen_state", st)
        if st.ext is not None:
            st.ext.attach(m, dm)
        LOG.info("Cmp50QwenSafe v%d: patched %d sub-blocks of %s; %d layers start scaled, %d in FP32 (table %s); "
                 "attention: %s", VERSION, n, name, st.counters()["scaled_layers"],
                 st.counters()["fp32_layers"], _scale_file(), "sigma >= %g in FP32" % sigma if sigma else att)
        return (m,)


def register(class_mappings, display_mappings):
    class_mappings["Cmp50QwenSafe"] = Cmp50QwenSafe
    display_mappings["Cmp50QwenSafe"] = "CMP50 Qwen FP16-safe (Turing)"
