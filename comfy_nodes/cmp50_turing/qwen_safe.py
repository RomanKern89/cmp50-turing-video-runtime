# -*- coding: utf-8 -*-
"""Cmp50QwenSafe v1 — Qwen-Image (20B, 2512 / Edit-2511) with FP16 tensor-core GEMMs on Turing (CMP 50HX).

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
  * GELU — fp32 кусками по токенам;
  * страж: для каждого слоя запоминается максимум модуля входа и выхода, раз на под-блок делается одно чтение с карты.
    Слой, у которого вход конечен, а fp16-выход нет, получает e += 4, под-блок пересчитывается. При e = 16 слой
    навсегда считается в fp32 (fp32_layers). Если поднимать нечего, а результат не конечен — весь под-блок считается
    штатным fp32-кодом (fp32_fallbacks);
  * показатели хранятся в user/cmp50_qwen_scales.json: второй прогон сразу идёт с верным масштабом. Они только растут,
    поэтому и разовый сбой карты навсегда оставит слой в fp32 (в журнале будет WARNING). Сброс: задать узлу новый
    table_tag, либо остановить ComfyUI, удалить файл (или строки слоя) и запустить снова.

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
VERSION = 1
TABLE_VERSION = 2        # смысл показателя в таблице: 1 — абсолютный пол масштаба, 2 — запас сверх динамической части
LAYERS_PER_BLOCK = 12    # внимание: 3 + 3 проекции и 2 выходные; MLP: 2 x 2
E_STEP = 4
E_FP32 = 16              # показатель, при котором слой уходит в fp32
IN_LIMIT = 32768.0       # вход fp16-умножения держим не выше 2^15 (запас 2x до 65504)
GELU_CHUNK = 4096        # токенов за раз
_POW2_N = 64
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


class _State:
    def __init__(self, prefix, guard=True, persist=True):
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
        self.dirty = False
        self.new_fp32 = []        # слои, ушедшие в fp32 после последней записи таблицы

    def e(self, key):
        return self.exp.get(key, 0)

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


def _gemm16(x16, w16):
    """Единственное место, где считается fp16-умножение (тензорные ядра, накопление FP32 внутри cuBLAS)."""
    return F.linear(x16, w16)


def _plain(t):
    return t.as_subclass(torch.Tensor) if type(t) is not torch.Tensor else t


@contextlib.contextmanager
def _weight_bias(mod, device):
    """Вес слоя в fp16 и смещение в fp32 — тем же путём (распаковка GGUF, LoRA, подкачка), что у штатного слоя."""
    import comfy.ops
    if hasattr(mod, "is_ggml_quantized") and mod.is_ggml_quantized():
        # cast_bias_weight() из ComfyUI-GGUF сначала округляет смещение до типа веса, поэтому берём раздельно
        w = mod.get_weight(mod.weight.to(device), torch.float16).to(device=device, dtype=torch.float16)
        b = None
        if mod.bias is not None:
            b = mod.get_weight(mod.bias.to(device), torch.float32).to(device=device, dtype=torch.float32)
        yield _plain(w), (None if b is None else _plain(b))
        return
    with comfy.ops.CastBiasWeightContext(mod, None, dtype=torch.float16, device=device, bias_dtype=torch.float32,
                                         offloadable=True) as (w, b):
        w = w.to(dtype=torch.float16)
        if isinstance(w, comfy.ops.QuantizedTensor):
            w = w.dequantize().to(torch.float16)
        # клон: при подкачке смещение лежит в общем буфере, который после выхода из контекста переиспользуется
        yield _plain(w), (None if b is None else _plain(b).to(torch.float32, copy=True))


def _is_native_int8(mod):
    """int8-веса (W8A8 и т. п.) уже считаются на тензорных ядрах штатным кодом с fp32-входом."""
    return getattr(mod, "layout_type", None) is not None and "int8" in str(getattr(mod, "quant_format", "")).lower()


class _Src:
    """fp32-вход нескольких слоёв: максимум модуля и fp16-копии считаются один раз."""

    def __init__(self, x):
        self.x = x
        self.amax = _absmax(x)
        self.cache = {}

    def scaled(self, e):
        r = self.cache.get(e)
        if r is None:
            s = _scale_for(self.amax, e)
            r = self.cache[e] = ((self.x * (1.0 / s)).to(torch.float16), s)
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
        if native or e >= E_FP32:
            if native:
                st.native_calls += 1
            else:
                st.fp32_layer_calls += 1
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
        with _weight_bias(mod, x.device) as (w, b):
            y = _gemm16(x, w)
            st.fp16_calls += int(x.dtype == w.dtype == y.dtype == torch.float16)
        self._note(key, ain, _absmax(y), s)
        return y, s, b

    @staticmethod
    def true(y, s, b):
        if s is None:
            return y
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
    si, st_ = _Src(img), _Src(txt)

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

    q = qm.apply_rope1(q, rope).to(torch.float16)
    k = qm.apply_rope1(k, rope).to(torch.float16)
    sv = _scale_for(_absmax(v), 0)
    v = (v * (1.0 / sv)).to(torch.float16)
    if mask is not None:
        mask = mask.clamp(min=torch.finfo(torch.float16).min).to(torch.float16)
    box = qm.AttentionTensorContainer
    q, k, v = box(q), box(k), box(v)
    out = qm.optimized_attention_masked(q, k, v, heads, mask, transformer_options=transformer_options,
                                        skip_reshape=True, preferred_attention=attn.comfy_attention)
    del q, k, v
    out = out.to(torch.float16)
    o_txt, o_img = out[:, :n_txt, :], out[:, n_txt:, :]
    y_img = run.true(*run.lin(attn.to_out[0], name + ".to_out", x16=o_img, pre=sv, ain=_absmax(o_img)))
    y_img = attn.to_out[1](y_img)
    y_txt = run.true(*run.lin(attn.to_add_out, name + ".to_add_out", x16=o_txt, pre=sv, ain=_absmax(o_txt)))
    return y_img, y_txt


def _mlp_fp16(run, name, ff, x):
    """FeedForward: fc1 (fp16) -> GELU на истинных значениях (fp32, кусками) -> fc2 (fp16)."""
    act, fc2 = ff.net[0], ff.net[2]
    y, s, b = run.lin(act.proj, name + ".fc1", src=_Src(x))
    k2 = name + ".fc2"
    n = y.shape[1]

    def gelu(i):
        t = y[:, i:i + GELU_CHUNK]
        t = t if s is None else run.true(t, s, b)
        return F.gelu(t, approximate=act.approximate)

    # gelu(t) <= max(t, 0), |gelu| < 0.2 при t < 0: по максимуму t масштаб второго слоя известен до счёта GELU
    hi = _minmax(y)[1]
    if s is not None:
        hi = hi * s
        hi = hi if b is None else hi + b.max()
    top = hi.clamp(min=0.2)
    if run.st.e(k2) >= E_FP32 or _is_native_int8(fc2):
        a = torch.cat([gelu(i) for i in range(0, n, GELU_CHUNK)], dim=1)
        one = torch.ones((), device=a.device)
        y2, s2, b2 = run.lin(fc2, k2, x16=a, pre=one, ain=top)
    else:
        pre = _scale_for(top, 0)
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
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "cmp50/turing"
    DESCRIPTION = ("Qwen-Image on Turing: FP32 residual stream, norms, modulation and biases; FP16 tensor-core GEMMs "
                   "and attention with exact power-of-two scaling and an overflow guard. Learned exponents only grow; to "
                   "reset them use a new table_tag, or stop ComfyUI and delete user/cmp50_qwen_scales.json.")

    def patch(self, model, mode, check_finite=True, table_tag="default"):
        if mode == "off":
            return (model,)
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
        dtype = m.model.get_dtype_inference() if hasattr(m.model, "get_dtype_inference") else torch.float32
        forced = m.object_patches.get("manual_cast_dtype", dtype)
        if (forced or dtype) != torch.float32:
            LOG.warning("Cmp50QwenSafe: compute dtype was %s, switching the residual stream to FP32", forced or dtype)
            m.set_model_compute_dtype(torch.float32)
        noscale = mode == "fp16-noscale-test"
        st = _State("v%d/%s/%d/%s/" % (TABLE_VERSION, name, len(dm.transformer_blocks), table_tag), guard=check_finite and not noscale,
                    persist=not noscale)
        if noscale:
            LOG.warning("Cmp50QwenSafe: NEGATIVE CONTROL mode, plain FP16 sub-blocks (results are expected to break)")
        n = 0
        for path, fn in iter_patches(dm, st, noscale):
            m.add_object_patch("diffusion_model." + path, fn)
            n += 1
        prev_wrapper = m.model_options.get("model_function_wrapper")

        def step_wrapper(apply_model, args):
            r0, f0, t0 = st.recomputes, st.fallbacks, time.time()
            if prev_wrapper is not None:
                out = prev_wrapper(apply_model, args)
            else:
                out = apply_model(args["input"], args["timestep"], **args["c"])
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            st.flush()
            LOG.info("Cmp50QwenSafe step: %.2fs %s (this step: +%d recomputes, +%d fp32 fallbacks)",
                     time.time() - t0, st.report(), st.recomputes - r0, st.fallbacks - f0)
            return out

        m.set_model_unet_function_wrapper(step_wrapper)
        m.set_attachments("cmp50_qwen_state", st)
        LOG.info("Cmp50QwenSafe v%d: patched %d sub-blocks of %s; %d layers start scaled, %d in FP32 (table %s)",
                 VERSION, n, name, st.counters()["scaled_layers"], st.counters()["fp32_layers"], _scale_file())
        return (m,)


def register(class_mappings, display_mappings):
    class_mappings["Cmp50QwenSafe"] = Cmp50QwenSafe
    display_mappings["Cmp50QwenSafe"] = "CMP50 Qwen FP16-safe (Turing)"
