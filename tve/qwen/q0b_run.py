# -*- coding: utf-8 -*-
"""Q1b: откуда берётся ошибка узла Cmp50QwenSafe относительно fp32. Одна карта CMP 50HX, отдельный процесс, до 10 минут.

Все сравнения «ведомые»: на вход каждого шага подаётся латент эталонной fp32-траектории, поэтому ошибка шага не
смешивается с накопленным расхождением. Считаются шаги 1 и 2 (из 8), затем, если остаётся время, шаги 4 и 8.

  эталон  fp32, штатный код
  узел    как есть
  V7      счёт fp32, но веса, входы всех линейных слоёв и остаточный поток округлены до 8 значащих битов — мерка
          «обычного шума половинной точности» (bf16 без типа bf16)
  V1      узел: внимание в fp32, слои fp16
  V2      узел: слои в fp32, внимание fp16
  V3      узел: в fp32 только слои текстового потока
  страж   подложенный inf со стражем и без него
  V4-V6   счёт fp32, до fp16 округлено одно: веса / входы / выходы 12 слоёв каждого блока
  шаги 4 и 8: эталон, узел, V7; затем картинки x0

Ворота: ошибка узла на каждом шаге <= ошибки V7; страж сравнивается с ошибкой самого узла; у каждого варианта доказано
счётчиками, что он считал именно так, как заявлено. Прежние пороги (1 %, 35 дБ) только печатаются.
bf16 и FP8 в умножениях и внимании запрещены: вызов с таким типом останавливается ДО счёта.

Ошибка — относительная L2 выхода модели v = (x - x0) / sigma. Итог: таблица TABLE, строки GATE/INFO/SKIP, result.json и
последняя строка Q0B_VERDICT PASS|FAIL (код возврата 0|1).
"""
import argparse
import gc
import hashlib
import importlib.util
import inspect
import json
import logging
import math
import os
import signal
import sys
import time
import traceback
import types

T0 = time.time()
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
LOG = logging.getLogger("q0b")
GIB = 1024.0 ** 3
PROMPT = ("Cinematic photo of a woman in a cream knitted sweater holding a glowing paper lantern on a snowy old town square "
          "at night, warm window lights, falling snow, a wooden sign with the words \"HAPPY NEW YEAR\", 85mm lens, natural "
          "skin texture, fine detail.")
FORBIDDEN = ("bfloat16", "float8")
BLOCK_MD5 = "f487f66e8d48367fe17ad5ac0163b1ed"     # QwenImageTransformerBlock.forward, с которого снята копия для V7
NODE_LAYERS = {            # слой внутри блока -> ключ узла
    "attn.to_q": "attn.to_q", "attn.to_k": "attn.to_k", "attn.to_v": "attn.to_v",
    "attn.add_q_proj": "attn.add_q", "attn.add_k_proj": "attn.add_k", "attn.add_v_proj": "attn.add_v",
    "attn.to_out.0": "attn.to_out", "attn.to_add_out": "attn.to_add_out",
    "img_mlp.net.0.proj": "img_mlp.fc1", "img_mlp.net.2": "img_mlp.fc2",
    "txt_mlp.net.0.proj": "txt_mlp.fc1", "txt_mlp.net.2": "txt_mlp.fc2"}
TITLES = {"node": "узел как есть", "V7": "fp32, 8 битов (мерка bf16)", "V1": "узел, внимание fp32", "V2": "узел, слои fp32",
          "V3": "узел, текст fp32", "V4": "fp32, веса -> fp16", "V5": "fp32, входы -> fp16", "V6": "fp32, выходы -> fp16"}


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", required=True, help="дерево ComfyUI")
    ap.add_argument("--gguf-node", default="", help="каталог ComfyUI-GGUF (по умолчанию <comfy>/custom_nodes/ComfyUI-GGUF)")
    ap.add_argument("--node", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen_safe.py"))
    ap.add_argument("--dit", required=True, help="qwen-image-2512-Q5_K_M.gguf")
    ap.add_argument("--te", default="", help="qwen_2.5_vl_7b_fp8_scaled.safetensors (не нужен, если есть --embeds)")
    ap.add_argument("--vae", required=True, help="qwen_image_vae.safetensors")
    ap.add_argument("--lora", default="", help="Lightning 8 шагов для 2512; пусто — короткая сетка без LoRA")
    ap.add_argument("--embeds", default="", help="файл эмбеддингов: читается, если есть, иначе создаётся")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=0, help="0: 8 с LoRA, 4 без неё")
    ap.add_argument("--w", type=int, default=1664)
    ap.add_argument("--h", type=int, default=928)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--shift", type=float, default=3.1)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--budget", type=float, default=540, help="секунд на всё; этап, который не влезает, пропускается")
    ap.add_argument("--rel-max", type=float, default=1.0, help="ворота: ошибка узла <= rel-max x ошибка V7")
    ap.add_argument("--guard-rel", type=float, default=1.10, help="ворота: ошибка со стражем <= guard-rel x ошибка узла")
    return ap.parse_args(argv)


# ---------------------------------------------------------------- настоящие модели

class RealBackend:
    """Загрузка весов и VAE. В CPU-самопроверке (test_q0b_run_cpu.py) подменяется маленькой случайной моделью."""

    def __init__(self, a):
        self.a = a
        sys.path.insert(0, a.comfy)
        import comfy.options
        comfy.options.enable_args_parsing(False)

    def _gguf(self):
        d = self.a.gguf_node or os.path.join(self.a.comfy, "custom_nodes", "ComfyUI-GGUF")
        spec = importlib.util.spec_from_file_location("q0_gguf", os.path.join(d, "__init__.py"),
                                                      submodule_search_locations=[d])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["q0_gguf"] = mod
        spec.loader.exec_module(mod)
        return sys.modules["q0_gguf.nodes"]

    def cond(self):
        import torch
        import comfy.model_management as mm
        import comfy.sd
        a = self.a
        if a.embeds and os.path.exists(a.embeds):
            d = torch.load(a.embeds, map_location="cpu", weights_only=True)
            if d["prompt"] == a.prompt:
                self.info("текстовый_энкодер", "не запускался: эмбеддинги из файла %s" % a.embeds)
                return [[d["cond"], d["extra"]]]
            LOG.warning("файл эмбеддингов от другого промпта — считаю заново")
        if not a.te:
            raise SystemExit("нужен --te или готовый --embeds")
        clip = comfy.sd.load_clip([a.te], clip_type=comfy.sd.CLIPType.QWEN_IMAGE)
        forced = clip.patcher.object_patches.get("manual_cast_dtype")
        self.info("текстовый_энкодер", {"device": str(clip.patcher.load_device), "compute_dtype": str(forced),
                                       "weight_dtypes": sorted(map(str, clip.cond_stage_model.dtypes))})
        if forced == torch.bfloat16:
            raise RuntimeError("энкодер собирается считать в bf16 — запрещено на CMP")
        real, used = torch.nn.functional.linear, set()

        def linear(x, *r, **k):
            used.add("%s/%s" % (x.device.type, x.dtype))
            return real(x, *r, **k)
        torch.nn.functional.linear = linear
        try:
            c = clip.encode_from_tokens_scheduled(clip.tokenize(a.prompt))
        finally:
            torch.nn.functional.linear = real
        bad = [t for t in used if any(f in t for f in FORBIDDEN)]
        self.gate("запрет.энкодер", bool(used) and not bad, "умножения шли в: %s" % sorted(used))
        if bad:
            raise RuntimeError("энкодер считал в запрещённом на CMP типе: %s" % sorted(bad))
        cond = c[0][0].detach().float().cpu()
        extra = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in c[0][1].items()
                 if torch.is_tensor(v) or isinstance(v, (int, float, str))}
        if a.embeds:
            torch.save({"prompt": a.prompt, "cond": cond, "extra": extra}, a.embeds + ".tmp")
            os.replace(a.embeds + ".tmp", a.embeds)
        del clip
        mm.unload_all_models()
        mm.soft_empty_cache()
        return [[cond, extra]]

    def model(self):
        import comfy.sd
        import comfy.utils
        import folder_paths
        from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow
        a = self.a
        folder_paths.add_model_folder_path("diffusion_models", os.path.dirname(os.path.abspath(a.dit)))
        if a.dit.endswith(".gguf"):
            gn = self._gguf()
            m = gn.UnetLoaderGGUF().load_unet(os.path.basename(a.dit))[0]
        else:
            m = comfy.sd.load_diffusion_model(a.dit)
        if a.lora:
            m = comfy.sd.load_lora_for_models(m, None, comfy.utils.load_torch_file(a.lora, safe_load=True), 1.0, 0)[0]
            if not m.patches:
                raise RuntimeError("LoRA не легла ни на один слой")
            LOG.info("LoRA: слоёв с заплатой %d", len(m.patches))
        return ModelSamplingAuraFlow().patch_aura(m, a.shift)[0]

    def latent(self):
        import torch
        return torch.zeros([1, 4, self.a.h // 8, self.a.w // 8])

    def decode(self, latent):
        import torch
        import comfy.model_management as mm
        import comfy.sd
        import comfy.utils
        if not hasattr(self, "_vae"):
            mm.unload_all_models()
            mm.soft_empty_cache()
            self._vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(self.a.vae))
            self.info("VAE", {"device": str(self._vae.device), "dtype": str(self._vae.vae_dtype)})
            if self._vae.vae_dtype == torch.bfloat16:
                raise RuntimeError("VAE собирается считать в bf16 — запрещено на CMP")
        img = self._vae.decode(latent)
        return img.reshape(-1, *img.shape[-3:])[0].float().cpu().clamp(0, 1)


# ---------------------------------------------------------------- округления

def round8(x):
    """fp32 -> 8 значащих битов мантиссы, к ближайшему чётному: ровно то же, что x.to(bfloat16).float(), но целочисленно и
    без типа bf16. NaN сохраняется (у карты NVIDIA его двоичный вид 0x7FFFFFFF, прибавка увела бы его в ноль)."""
    import torch
    if x.dtype != torch.float32:
        raise TypeError("round8 ждёт fp32, получено %s" % x.dtype)
    i = x.view(torch.int32)
    r = (i >> 16).bitwise_and_(1).add_(0x7FFF).add_(i).bitwise_and_(-0x10000).view(torch.float32)
    return torch.where(x == x, r, x)


class Rounder:
    """Округление с доказательством: сколько раз вызвано, какая доля значений изменилась, все ли результаты лежат на сетке.
    Доли считаются по первым 65536 значениям каждого вызова; чтение с карты — один раз, в конце этапа."""
    SAMPLE = 65536

    def __init__(self):
        self.n, self.acc, self.w = {}, {}, []

    def _note(self, kind, before, after, on_grid):
        import torch
        b, a = before.reshape(-1)[:self.SAMPLE], after.reshape(-1)[:self.SAMPLE]
        self.n[kind] = self.n.get(kind, 0) + 1
        self.acc.setdefault(kind, []).append(torch.stack(
            [(a != b).sum(), (~on_grid(a)).sum(), torch.full((), a.numel(), device=a.device, dtype=torch.int64)]))

    def bits8(self, kind, x):
        import torch
        y = round8(x)
        self._note(kind, x, y, lambda a: (a.view(torch.int32) & 0xFFFF) == 0)
        return y

    def half(self, kind, x, s):
        """Округление до fp16 после деления на степень двойки s (0-мерный тензор), возврат к истинным значениям в fp32."""
        import torch
        y = (x * (1.0 / s)).to(torch.float16).to(torch.float32).mul_(s)
        self._note(kind, x, y, lambda a: (a * (1.0 / s)).to(torch.float16).to(torch.float32) == a * (1.0 / s))
        return y

    def weight(self, kind, w32, w16):
        """Вес, каким его получает узел (распаковка и LoRA в fp16), против точного; рядом — чистое округление точного."""
        import torch
        y = w16.to(torch.float32)
        self._note(kind, w32, y, lambda a: a.to(torch.float16).to(torch.float32) == a)
        nrm = w32.norm()
        self.w.append(torch.stack([(y - w32).norm() / nrm, (w32.to(torch.float16).to(torch.float32) - w32).norm() / nrm]))
        return y

    def report(self):
        import torch
        out = {}
        for kind, v in self.acc.items():
            ch, off, n = (int(t) for t in torch.stack(v).sum(0).tolist())
            out[kind] = {"calls": self.n[kind], "changed": round(ch / max(n, 1), 4), "off_grid": off}
        if self.w:
            t = torch.stack(self.w)
            out["вес: узел против fp32"] = {"медиана": float(t[:, 0].median()), "макс": float(t[:, 0].max()),
                                            "чистое округление, медиана": float(t[:, 1].median()),
                                            "чистое округление, макс": float(t[:, 1].max())}
        return out


def rounded_linear(qs, rnd, kind, mod, e):
    """forward линейного слоя в fp32 с одним округлением. e — показатель узла для этого слоя (запас масштаба)."""
    import torch
    import torch.nn.functional as F

    def scale(x, y=None):
        s = qs._scale_for(qs._absmax(x), e)
        if y is not None:        # выход обязан поместиться в fp16: узел для этого пересчитывает слой, здесь сразу max
            s = torch.maximum(s, qs._scale_for(qs._absmax(y), 0))
        return s

    def forward(self, x, *args, **kwargs):
        if x.dtype != torch.float32:
            raise TypeError("вход слоя %s вместо fp32" % x.dtype)
        with qs._weight_bias(mod, x.device, torch.float32) as (w, b):
            if kind == "V7":
                return F.linear(rnd.bits8("вход", x), rnd.bits8("вес", w), None if b is None else rnd.bits8("смещение", b))
            if kind == "V4":
                with qs._weight_bias(mod, x.device) as (w16, _):
                    return F.linear(x, rnd.weight("вес", w, w16), b)
            if kind == "V5":
                return F.linear(rnd.half("вход", x, scale(x)), w, b)
            if kind == "V6":
                y = F.linear(x, w)
                y = rnd.half("выход", y, scale(x, y))
                return y if b is None else y.add_(b)
            raise ValueError(kind)
    return types.MethodType(forward, mod)


def rounded_block(rnd, block, first):
    """Копия QwenImageTransformerBlock.forward: те же шаги, после каждого сложения остаточный поток округляется."""
    import torch

    def forward(self, hidden_states, encoder_hidden_states, encoder_hidden_states_mask, temb, image_rotary_emb=None,
                timestep_zero_index=None, transformer_options={}):
        if first:
            hidden_states, encoder_hidden_states = rnd("поток", hidden_states), rnd("поток", encoder_hidden_states)
        img_mod_params = self.img_mod(temb)
        if timestep_zero_index is not None:
            temb = temb.chunk(2, dim=0)[0]
        txt_mod_params = self.txt_mod(temb)
        img_mod1, img_mod2 = img_mod_params.chunk(2, dim=-1)
        txt_mod1, txt_mod2 = txt_mod_params.chunk(2, dim=-1)
        img_modulated, img_gate1 = self._modulate(self.img_norm1(hidden_states), img_mod1, timestep_zero_index)
        txt_modulated, txt_gate1 = self._modulate(self.txt_norm1(encoder_hidden_states), txt_mod1)
        img_attn_output, txt_attn_output = self.attn(
            hidden_states=img_modulated, encoder_hidden_states=txt_modulated,
            encoder_hidden_states_mask=encoder_hidden_states_mask, image_rotary_emb=image_rotary_emb,
            transformer_options=transformer_options)
        del img_modulated, txt_modulated
        hidden_states = rnd("поток", self._apply_gate(img_attn_output, hidden_states, img_gate1, timestep_zero_index))
        encoder_hidden_states = rnd("поток", encoder_hidden_states + txt_gate1 * txt_attn_output)
        del img_attn_output, txt_attn_output
        img_modulated2, img_gate2 = self._modulate(self.img_norm2(hidden_states), img_mod2, timestep_zero_index)
        hidden_states = rnd("поток", self._apply_gate(self.img_mlp(img_modulated2), hidden_states, img_gate2,
                                                      timestep_zero_index))
        txt_modulated2, txt_gate2 = self._modulate(self.txt_norm2(encoder_hidden_states), txt_mod2)
        encoder_hidden_states = rnd("поток", torch.addcmul(encoder_hidden_states, txt_gate2, self.txt_mlp(txt_modulated2)))
        return encoder_hidden_states, hidden_states
    return types.MethodType(forward, block)


def block_source_md5(qm):
    return hashlib.md5((inspect.getsource(qm.QwenImageTransformerBlock.forward).rstrip() + "\n").encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- измерители

def sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Types:
    """Какими типами шли умножения и внимание. Запрещённый на CMP тип останавливает вызов ДО счёта."""

    def __init__(self):
        self.n = {"linear": {}, "attention": {}}

    def _see(self, what, *dts):
        names = sorted({str(d).replace("torch.", "") for d in dts})
        if any(f in d for d in names for f in FORBIDDEN):
            raise RuntimeError("запрещённый на CMP тип в счёте (%s): %s — вызов остановлен" % (what, names))
        k = "+".join(names)
        self.n[what][k] = self.n[what].get(k, 0) + 1

    def __enter__(self):
        import torch
        import comfy.ldm.qwen_image.model as qm
        self.f, self.qm = torch.nn.functional, qm
        self.lin, self.att = self.f.linear, qm.optimized_attention_masked

        def linear(x, w, *r, **k):
            self._see("linear", x.dtype, w.dtype)
            return self.lin(x, w, *r, **k)

        def attention(q, k, v, *r, **kw):
            self._see("attention", *[(t.peek() if hasattr(t, "peek") else t).dtype for t in (q, k, v)])
            return self.att(q, k, v, *r, **kw)
        self.f.linear, qm.optimized_attention_masked = linear, attention
        return self

    def __exit__(self, *exc):
        self.f.linear, self.qm.optimized_attention_masked = self.lin, self.att

    def get(self, what, dt):
        return self.n[what].get(dt, 0)


class Probe:
    """Обёртка вокруг одного вызова модели. С ref — «ведомый» режим: модель получает ровно вход эталона, ошибка считается к
    эталонному ответу, сэмплеру отдаётся тоже эталонный ответ."""

    def __init__(self, k0=0, ref=None):
        self.k0, self.ref = k0, ref
        self.dt, self.finite, self.err, self.cos, self.calls = [], [], [], [], []

    def attach(self, model):
        import torch
        m = model.clone()
        prev = m.model_options.get("model_function_wrapper")

        def wrapper(apply_model, args):
            x, t = args["input"], args["timestep"]
            if self.ref is not None:
                rx, rt, ro = self.ref[self.k0 + len(self.dt)]
                # старт с середины сетки восстанавливает латент делением на sigma — расхождение в последнем знаке
                if rx.shape != x.shape or not torch.allclose(rx, x.detach().cpu(), rtol=1e-5, atol=1e-5) \
                        or not torch.equal(rt, t.detach().cpu()):
                    raise RuntimeError("ведомый режим: вход шага %d не равен входу эталона" % (self.k0 + len(self.dt) + 1))
                x = rx.to(x.device)
                args = {**args, "input": x}
            sync()
            t0 = time.time()
            out = prev(apply_model, args) if prev else apply_model(x, t, **args["c"])
            sync()
            self.dt.append(time.time() - t0)
            fin = bool(torch.isfinite(out).all())
            self.finite.append(fin)
            self.calls.append((x.detach().cpu(), t.detach().cpu(), out.detach().cpu()))
            if self.ref is None:
                return out
            ro = ro.to(out.device)
            if fin:
                va, vb = (x - out).double().flatten(), (x - ro).double().flatten()      # v * sigma; sigma сокращается
                self.err.append(float((va - vb).norm() / vb.norm()))
                self.cos.append(float(torch.dot(va, vb) / (va.norm() * vb.norm())))
            else:
                self.err.append(float("inf"))
                self.cos.append(float("nan"))
            return ro
        m.set_model_unet_function_wrapper(wrapper)
        return m


def psnr(a, b):
    mse = float(((a - b).double() ** 2).mean())
    return float("inf") if mse == 0 else -10 * math.log10(mse)


# ---------------------------------------------------------------- сценарий

class Q0b:
    def __init__(self, a, backend):
        self.a, self.b = a, backend
        self.res = {"args": dict(vars(a)), "stages": {}, "info": {}, "variants": {}}
        self.gates = {}
        self.partial = False      # часть весов осталась в ОЗУ: время прохода включает пересылку
        self.cur = "start"
        self.skipped = []
        self.ref = []             # (вход, timestep, ответ) эталона по шагам
        self.x0 = {}              # (вариант, шаг с 1) -> x0 на хосте
        backend.info, backend.gate = self.info, self.gate

    def say(self, *m):
        print("[%6.1fs]" % (time.time() - T0), *m, flush=True)

    def gate(self, name, ok, info=""):
        """ok: True / False / None (не измерено = не пройдено)."""
        self.gates[name] = {"ok": ok, "info": str(info)}
        self.say("GATE %s %s %s" % ({True: "PASS", False: "FAIL", None: "SKIP"}[ok], name, info))

    def info(self, name, val):
        self.res["info"][name] = val
        self.say("INFO %s: %s" % (name, val))

    def skip(self, name, why):
        self.res["stages"][name] = "SKIP (%s)" % why
        self.skipped.append("%s — %s" % (name, why))
        self.say("SKIP %s: %s" % (name, why))

    def fits(self, name, est, reserve=20):
        """reserve — секунды, которые надо оставить на VAE и картинки."""
        left = self.a.budget - (time.time() - T0) - reserve
        if est > left:
            self.skip(name, "бюджет времени: нужно ~%.0f с, осталось %.0f с" % (est, left))
            return False
        return True

    def attempt(self, name, est, fn, reserve=20):
        """Этап, сбой которого не обрывает прогон: не влез или упал -> строка SKIP с причиной и None."""
        if not self.fits(name, est, reserve):
            return None
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 — причина уходит в журнал и result.json
            traceback.print_exc()
            if "запрещённый на CMP тип" in str(e):
                raise
            why = "%s: %s" % (type(e).__name__, str(e)[:200])
        self.skip(name, "сбой на этапе %s: %s" % (self.cur, why))
        import comfy.model_management as mm
        gc.collect()
        mm.soft_empty_cache()
        return None

    def forbidden(self):
        """Запреты для CMP проверяются до первого счёта."""
        import torch
        import comfy.cli_args
        import comfy.memory_management
        import comfy.model_management as mm
        dev = mm.get_torch_device()
        acc = getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
        fast = sorted(str(v) for v in (comfy.cli_args.args.fast or ()))
        fp8 = mm.supports_fp8_compute(dev)
        self.gate("запрет.fp16_accumulation_выключен", acc is False, acc)
        self.gate("запрет.args.fast_пусто", not fast, fast)
        self.gate("запрет.счёт_в_FP8_выключен", fp8 is False, fp8)
        self.info("среда", {"device": str(dev), "dynamic_vram": bool(comfy.memory_management.aimdo_enabled),
                            "примечание": "отдельный процесс без main.py: память и подкачка не такие, как у работника ComfyUI"})
        return all(g["ok"] for g in self.gates.values())

    def save(self):
        self.res["gates"] = self.gates
        self.res["skipped"] = self.skipped
        p = os.path.join(self.a.out, "result.json")
        with open(p + ".tmp", "w", encoding="utf-8") as f:
            json.dump(self.res, f, ensure_ascii=False, indent=1, default=str)
        os.replace(p + ".tmp", p)

    # ---- чистый старт

    def clean(self):
        """Снять заплатки прошлого варианта с общей модели и убедиться, что она штатная: методы свои, счёт fp32."""
        import torch
        self.base.unpatch_model(unpatch_weights=False)
        live = self.base.model
        dirty = [n for n, mod in live.diffusion_model.named_modules()
                 if "forward" in vars(mod) and getattr(vars(mod)["forward"], "__func__", None) is not type(mod).forward]
        dt = live.get_dtype_inference()
        if dirty or dt != torch.float32:
            raise RuntimeError("перед этапом модель не чистая: счёт %s, чужие методы у %s" % (dt, dirty[:5]))

    # ---- один этап

    def start(self, k0):
        """Шум, с которого сэмплер начинает шаг k0 (с нуля): sigma * noise = латент эталона перед этим шагом."""
        if k0 == 0:
            return self.noise
        if k0 < len(self.ref):
            x = self.ref[k0][0]
        else:                      # следующий шаг ещё не считался: тот же шаг Эйлера, что делает сэмплер
            px, _, po = self.ref[k0 - 1]
            x = px + (px - po) / self.sigmas[k0 - 1] * (self.sigmas[k0] - self.sigmas[k0 - 1])
        return x / self.sigmas[k0]

    def stage(self, name, model, k0, k1, ref=True):
        """Шаги k0..k1-1 (счёт с нуля)."""
        import torch
        import comfy.sample
        self.cur = name
        self.clean()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        p = Probe(k0, self.ref if ref else None)
        t = time.time()
        uuid0 = self.base.model.current_weight_patches_uuid if hasattr(self.base.model, "current_weight_patches_uuid") else None
        with Types() as ty:
            m = p.attach(model)
            comfy.sample.sample_custom(m, self.start(k0), 1.0, self.sampler, self.sigmas[k0:k1 + 1], self.cond, self.cond,
                                       self.lat0, disable_pbar=True, seed=self.a.seed)
        if len(p.dt) != k1 - k0:
            raise RuntimeError("этап %s: проходов %d вместо %d" % (name, len(p.dt), k1 - k0))
        r = {"steps": list(range(k0 + 1, k1 + 1)), "calls_s": [round(v, 3) for v in p.dt], "finite": all(p.finite)}
        if p.err:
            r.update(err=p.err, cos=p.cos)
        r.update(wall_s=round(time.time() - t, 1), types=ty.n)
        r["weights_reloaded"] = uuid0 is not None and uuid0 != self.base.model.current_weight_patches_uuid
        if torch.cuda.is_available():
            r["vram_peak_gib"] = round(torch.cuda.max_memory_allocated() / GIB, 2)
            r["vram_reserved_gib"] = round(torch.cuda.max_memory_reserved() / GIB, 2)
            r["weights_on_card_gib"] = "%.2f/%.2f" % (m.loaded_size() / GIB, m.model_size() / GIB)
            self.partial |= m.loaded_size() < 0.99 * m.model_size()
        self.res["stages"][name] = r
        self.say("STAGE %s %s" % (name, json.dumps(r, ensure_ascii=False)))
        self.save()
        return p, ty

    # ---- варианты

    def node_model(self, tag, guard=True, **on):
        """Узел с чистой таблицей (свой tag) и явно заданными переключателями; окружение после подключения чистое."""
        env = self.qs.DIAG_ENV
        for k, var in env.items():
            os.environ[var] = "1" if on.get(k) else "0"
        try:
            m = self.qs.Cmp50QwenSafe().patch(self.base, "fp16-safe", guard, "q0b_" + tag)[0]
        finally:
            for var in env.values():
                os.environ.pop(var, None)
        st = m.get_attachment("cmp50_qwen_state")
        if st is None:
            raise RuntimeError("узел не подключился к модели")
        if st.exp:
            raise RuntimeError("таблица варианта %s не пуста: %d записей" % (tag, len(st.exp)))
        if m.patches_uuid != self.base.patches_uuid:
            raise RuntimeError("узел сменил patches_uuid: будет лишняя перезагрузка весов")
        return m, st

    def rounded_model(self, kind, rnd):
        import torch
        import comfy.ldm.qwen_image.model as qm
        m = self.base.clone()
        dm = m.model.diffusion_model
        pre = "diffusion_model."
        if kind == "V7":
            got = block_source_md5(qm)
            if got != BLOCK_MD5:
                raise RuntimeError("QwenImageTransformerBlock.forward другой версии (%s): копия для V7 недействительна" % got)
            for i, blk in enumerate(dm.transformer_blocks):
                m.add_object_patch("%stransformer_blocks.%d.forward" % (pre, i), rounded_block(rnd.bits8, blk, i == 0))
            todo = [(n, mod, "") for n, mod in dm.named_modules() if isinstance(mod, torch.nn.Linear)]
        else:
            todo = [("transformer_blocks.%d.%s" % (i, p), blk.get_submodule(p), "b%d.%s" % (i, key))
                    for i, blk in enumerate(dm.transformer_blocks) for p, key in NODE_LAYERS.items()]
        for n, mod, key in todo:
            m.add_object_patch(pre + n + ".forward", rounded_linear(self.qs, rnd, kind, mod, self.exp.get(key, 0)))
        return m

    def keep(self, v, p):
        """Запомнить x0 и ошибки варианта по шагам."""
        row = self.res["variants"].setdefault(v, {"err": {}, "cos": {}, "pass_s": {}, "psnr": {}})
        for i in range(len(p.dt)):
            k = p.k0 + i + 1
            self.x0[(v, k)] = p.calls[i][2]
            row["err"][k], row["cos"][k], row["pass_s"][k] = p.err[i], p.cos[i], round(p.dt[i], 3)

    def counts_ok(self, ty, n, lin16, lin32, att16, att32):
        """Сверка счётчиков: (наименьшее, точно ли) для каждого вида. Пересчёты стража добавляют вызовы fp16."""
        g = ty.get
        got = {"linear16": g("linear", "float16"), "linear32": g("linear", "float32"),
               "attn16": g("attention", "float16"), "attn32": g("attention", "float32")}
        other = {w: {k: v for k, v in d.items() if k not in ("float16", "float32")} for w, d in ty.n.items()}
        want = {"linear16": lin16 * n, "linear32": lin32 * n, "attn16": att16 * n, "attn32": att32 * n}
        ok = not any(other.values())
        for k, w in want.items():
            ok = ok and (got[k] >= w if w else got[k] == 0)
        return ok, "получено %s, ждали не меньше %s (ноль — ровно ноль)" % (got, want)

    def run_node(self, v, k0=0, k1=2, name=None, **on):
        m, st = self.node_model(name or v, **on)
        p, ty = self.stage("%s_steps%d-%d" % (v, k0 + 1, k1), m, k0, k1)
        L, T, n = self.blocks, self.linears, k1 - k0
        slow = 12 * L if on.get("lin32") else 6 * L if on.get("txt32") else 0
        ok, why = self.counts_ok(ty, n, 12 * L - slow, T - 12 * L + slow, 0 if on.get("attn32") else L,
                                 L if on.get("attn32") else 0)
        # счётчики «не меньше» из-за пересчётов стража могут скрыть один слой — сверяем ещё и сам список слоёв в fp32
        want = {"b%d.%s" % (i, key) for i in range(L) for p_, key in NODE_LAYERS.items()
                if on.get("lin32") or (on.get("txt32") and (p_.startswith(("attn.add_", "txt_mlp.")) or p_ == "attn.to_add_out"))}
        diff = sorted(want ^ st.fp32_keys)
        ok = ok and st.fallbacks == 0 and not diff
        self.gate("%s.считал_как_заявлено_шаги_%d-%d" % (v, k0 + 1, k1), ok, "слоёв в fp32 %d, лишние или пропавшие: %s; %s; %s" % (
            len(st.fp32_keys), diff[:6] or "нет", why, st.report()))
        self.keep(v, p)
        return p, st

    def run_rounded(self, v, k0=0, k1=2):
        rnd = Rounder()
        p, ty = self.stage("%s_steps%d-%d" % (v, k0 + 1, k1), self.rounded_model(v, rnd), k0, k1)
        L, T, n = self.blocks, self.linears, k1 - k0
        want = {"V7": {"вход": T * n, "вес": T * n, "смещение": T * n, "поток": (4 * L + 2) * n}, "V4": {"вес": 12 * L * n},
                "V5": {"вход": 12 * L * n}, "V6": {"выход": 12 * L * n}}[v]
        rep = rnd.report()
        ok, why = self.counts_ok(ty, n, 0, T, 0, L)
        # Доля изменённых не проверяется там, где менять может быть нечего: смещения исходно хранятся в bf16, а GGUF
        # распаковывает веса в fp16 и для эталона, поэтому без LoRA веса уже лежат на сетке fp16.
        free = {("V7", "смещение")} | (set() if self.a.lora else {("V4", "вес")})
        ok = ok and rnd.n == want and all(rep[k]["off_grid"] == 0 and (rep[k]["changed"] > 0.5 or (v, k) in free) for k in want)
        self.res["stages"]["%s_steps%d-%d" % (v, k0 + 1, k1)]["rounding"] = rep
        self.info("%s округления, шаги %d-%d" % (v, k0 + 1, k1), rep)
        self.gate("%s.округление_применялось_шаги_%d-%d" % (v, k0 + 1, k1), ok, "ждали вызовов %s; %s" % (want, why))
        self.keep(v, p)
        return p

    def run(self):
        import torch
        import comfy.sample
        import comfy.samplers
        a = self.a
        if not self.forbidden():
            self.say("запрещённый режим включён — счёт не начинаю")
            return
        spec = importlib.util.spec_from_file_location("qwen_safe", a.node)
        self.qs = qs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(qs)
        for var in qs.DIAG_ENV.values():
            os.environ.pop(var, None)
        table = os.environ["CMP50_QWEN_SCALES"] = os.path.join(a.out, "cmp50_qwen_scales.json")
        if os.path.exists(table):
            raise RuntimeError("в каталоге результата уже есть таблица показателей: %s" % table)
        self.cond = self.b.cond()
        if not bool(torch.isfinite(self.cond[0][0]).all()):
            raise RuntimeError("эмбеддинги промпта не конечны: сбой энкодера, замер модели не имеет смысла")
        self.say("эмбеддинги готовы:", tuple(self.cond[0][0].shape))
        self.base = base = self.b.model()
        dm = base.model.diffusion_model
        self.blocks = len(dm.transformer_blocks)
        self.linears = sum(isinstance(m, torch.nn.Linear) for m in dm.modules())
        steps = a.steps or (8 if a.lora else 4)
        self.info("model", {"class": type(dm).__name__, "steps": steps, "blocks": self.blocks, "linear_layers": self.linears,
                            "compute_dtype": str(base.model.get_dtype_inference()), "weight_dtype": str(base.model.get_dtype()),
                            "attention": comfy.ldm.modules.attention.optimized_attention.__name__,
                            "torch": torch.__version__, "gib": round(base.model_size() / GIB, 2)})
        self.sampler = comfy.samplers.sampler_object("euler")
        self.sigmas = comfy.samplers.calculate_sigmas(base.get_model_object("model_sampling"), "simple", steps)
        self.lat0 = comfy.sample.fix_empty_latent_channels(base, self.b.latent())
        self.noise = comfy.sample.prepare_noise(self.lat0, a.seed)
        self.info("sigmas", [round(float(s), 4) for s in self.sigmas])
        is32 = base.model.get_dtype_inference() == torch.float32
        self.gate("эталон.тип_счёта_fp32", is32, base.model.get_dtype_inference())
        if not is32:
            return

        # --- эталон, шаги 1 и 2
        def reference(k0, k1):
            p, ty = self.stage("ref_steps%d-%d" % (k0 + 1, k1), base, k0, k1, ref=False)
            ok, why = self.counts_ok(ty, k1 - k0, 0, self.linears, 0, self.blocks)
            self.gate("эталон.конечен_и_fp32_шаги_%d-%d" % (k0 + 1, k1), ok and all(p.finite), why)
            if not (ok and all(p.finite)):
                raise RuntimeError("эталон негоден, сравнивать не с чем")
            self.ref += p.calls
            for i, c in enumerate(p.calls):
                self.x0[("ref", k0 + i + 1)] = c[2]
            self.res["ref_pass_s"] = [*self.res.get("ref_pass_s", []), *[round(v, 3) for v in p.dt]]
            return p
        t32 = max(reference(0, 2).dt)

        # --- узел как есть: его таблица показателей нужна и вариантам V5, V6 (тот же запас масштаба)
        pn, sn = self.run_node("node")
        self.exp = dict(sn.exp)
        self.gate("узел.конечен", all(pn.finite), sn.report())
        if not all(pn.finite):
            return
        tn = max(pn.dt)
        self.info("ускорение_к_fp32", "x%.2f (%.2f с -> %.2f с, шаг 2)" % (self.res["ref_pass_s"][1] / pn.dt[1],
                                                                          self.res["ref_pass_s"][1], pn.dt[1]))
        # --- V7: мерка
        p7 = self.attempt("V7", 2 * 1.3 * t32, lambda: self.run_rounded("V7"))
        self.against_v7(pn, p7)

        # --- V1-V3
        for v, est, on in (("V1", 1.8 * tn, {"attn32": True}), ("V2", 0.95 * t32, {"lin32": True}), ("V3", 1.15 * tn, {"txt32": True})):
            self.attempt(v, 2 * est, lambda v=v, on=on: self.run_node(v, **on))

        # --- страж: подложенное переполнение, шаг 1
        self.guard(pn.err[0], tn)

        # --- V4-V6
        for v, k in (("V4", 1.35), ("V5", 1.1), ("V6", 1.1)):
            self.attempt(v, 2 * k * t32, lambda v=v: self.run_rounded(v))

        # --- шаги 4 и 8 (последний): эталон, узел, V7
        for last in sorted({min(4, steps), steps}):
            k0 = len(self.ref)
            if last <= k0:
                continue
            if self.attempt("эталон до шага %d" % last, (last - k0) * 1.03 * t32, lambda: reference(k0, last)) is None:
                break
            got = self.attempt("node, шаг %d" % last, 1.2 * tn,
                               lambda: self.run_node("node", last - 1, last, "node_s%d" % last))
            p7 = self.attempt("V7, шаг %d" % last, 1.3 * t32, lambda: self.run_rounded("V7", last - 1, last))
            if got and p7 and p7.err[0] > 0:
                self.info("шаг_%d: узел против V7" % last, "%.3e против %.3e, отношение %.2f" % (
                    got[0].err[0], p7.err[0], got[0].err[0] / p7.err[0]))

        self.attempt("картинки", 8, self.pictures, reserve=0)

    def against_v7(self, pn, p7):
        name = "узел.ошибка<=%g_x_V7" % self.a.rel_max
        if p7 is None or not all(p7.finite) or not min(p7.err) > 0:
            self.gate(name, None, "V7 не измерен" if p7 is None else "мерка негодна: %s" % p7.err)
            return
        self.gate(name, all(e <= self.a.rel_max * r for e, r in zip(pn.err, p7.err)), "; ".join(
            "шаг %d: узел %.3e, V7 %.3e, отношение %.2f" % (i + 1, e, r, e / r) for i, (e, r) in enumerate(zip(pn.err, p7.err))))
        self.info("СТАРЫЙ_ПОРОГ ошибка<=0.01 (справочно)", "%s: макс %.3e" % ("да" if max(pn.err) <= 0.01 else "нет", max(pn.err)))

    def guard(self, base_err, tn):
        qs, state = self.qs, {"n": 0}
        real = qs._gemm16

        def poisoned(x, w):
            y = real(x, w)
            state["n"] += 1
            return y.fill_(float("inf")) if state["n"] == 5 else y      # одно подложенное переполнение за прогон

        def both():
            rows = {}
            for on in (True, False):
                m, st = self.node_model("guard_on" if on else "guard_off", guard=on)
                if not on:                 # без стража таблица не учится: даём выученную, чтобы виноват был только подлог
                    st.exp.update(self.exp)
                st.persist, state["n"] = False, 0
                qs._gemm16 = poisoned
                try:
                    p, _ = self.stage("guard_%s" % ("on" if on else "off"), m, 0, 1)
                finally:
                    qs._gemm16 = real
                rows[on] = (p, st)
            return rows
        rows = self.attempt("страж", 2.4 * tn, both)
        n1, n2 = "страж.подложенный_inf_исправлен", "страж.КОНТРОЛЬ_без_стража_NaN"
        if rows is None:
            self.gate(n1, None)
            self.gate(n2, None)
            return
        p, st = rows[True]
        lim = self.a.guard_rel * base_err
        self.gate(n1, all(p.finite) and st.recomputes >= 1 and p.err[0] <= lim, "пересчётов %d, ошибка %.3e, у узла %.3e, предел %.3e"
                  % (st.recomputes, p.err[0], base_err, lim))
        self.gate(n2, not all(rows[False][0].finite))

    def pictures(self):
        import torch
        from PIL import Image
        self.cur = "vae"
        self.clean()
        out_fn = self.base.model.process_latent_out

        def png(name, im):
            Image.fromarray((im * 255).round().byte().numpy()).save(os.path.join(self.a.out, name))
        for k in sorted(s for v, s in self.x0 if v == "ref"):
            mates = [v for v in ("node", "V7", "V1", "V2", "V3", "V4", "V5", "V6") if (v, k) in self.x0]
            if k == 2 or not mates:
                continue
            ref = self.b.decode(out_fn(self.x0[("ref", k)].float()))
            png("x0_step%d_ref.png" % k, ref)
            for v in mates:
                if v not in ("node", "V7") and self.a.budget - (time.time() - T0) < 5:
                    self.skip("картинка %s, шаг %d" % (v, k), "бюджет времени")
                    continue
                im = self.b.decode(out_fn(self.x0[(v, k)].float()))
                db = self.res["variants"][v]["psnr"][k] = round(psnr(ref, im), 2)
                if v in ("node", "V7"):
                    png("x0_step%d_%s.png" % (k, v), im)
                if v == "node":
                    png("pair_step%d_ref_node.png" % k, torch.cat((ref, im), dim=1))
                    self.info("PSNR x0 узел, шаг %d" % k, "%.2f дБ (сдвиг эталона на 8 пикселей: %.2f дБ; СТАРЫЙ_ПОРОГ 35 дБ: %s)" % (
                        db, psnr(ref, torch.roll(ref, 8, dims=1)), "да" if db >= 35 else "нет"))
            self.save()
        return True

    # ---- итог

    def table(self):
        rows = self.res["variants"]
        ks = sorted({k for r in rows.values() for k in r["err"]})
        if not ks:
            return
        f = lambda v, p, w: ("-" if v is None else p % v).rjust(w)  # noqa: E731
        print("TABLE ошибка L2 на шаг (ведомый режим); «к узлу» — отношение к ошибке узла на шаге 1 и 2; с — время прохода на шаге 2")
        print("TABLE %-5s %-28s %s %9s %8s %7s %7s %9s" % ("код", "вариант", " ".join(("шаг %d" % k).rjust(9) for k in ks), "cos(1)",
                                                           "к узлу 1", "2", "с", "PSNR(1)"))
        nd = rows.get("node", {"err": {}})["err"]
        for v in TITLES:
            r = rows.get(v)
            if r is None:
                print("TABLE %-5s %-28s SKIP" % (v, TITLES[v]))
                continue
            e = r["err"]
            ratio = [e[k] / nd[k] if k in e and nd.get(k) else None for k in (1, 2)]
            print("TABLE %-5s %-28s %s %s %s %s %s %s" % (
                v, TITLES[v], " ".join(f(e.get(k), "%.3e", 9) for k in ks), f(r["cos"].get(1), "%.6f", 9), f(ratio[0], "%.2f", 8),
                f(ratio[1], "%.2f", 7), f(r["pass_s"].get(2), "%.2f", 7), f(r["psnr"].get(1), "%.2f", 9)))
        sys.stdout.flush()

    def verdict(self):
        bad = [k for k, g in self.gates.items() if g["ok"] is not True]
        need = ["узел.конечен", "узел.ошибка<=%g_x_V7" % self.a.rel_max, "страж.подложенный_inf_исправлен",
                "страж.КОНТРОЛЬ_без_стража_NaN", "node.считал_как_заявлено_шаги_1-2", "V7.округление_применялось_шаги_1-2"]
        bad += [k + " (не дошли)" for k in need if k not in self.gates]
        self.res["seconds"] = round(time.time() - T0, 1)
        self.res["verdict"] = "PASS" if not bad else "FAIL"
        self.res["not_passed"], self.res["partial_load"] = bad, self.partial
        self.save()
        self.say("ВСЕГО %.0f с; ворот %d, не пройдено: %s" % (self.res["seconds"], len(self.gates), bad or "нет"))
        if self.partial:
            print("ВНИМАНИЕ: веса не целиком на карте, времена включают пересылку")
        self.table()
        print("Q0B_SKIPPED %s" % ("; ".join(self.skipped) or "нет"), flush=True)
        print("Q0B_VERDICT", self.res["verdict"], flush=True)
        return 0 if not bad else 1


def main(argv=None, backend=None):
    a = parse(argv)
    os.makedirs(a.out, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", stream=sys.stdout)
    b = backend(a) if backend else RealBackend(a)
    import torch
    q = Q0b(a, b)

    def on_term(*_):               # timeout шлёт TERM: успеть напечатать таблицу по уже посчитанному
        raise SystemExit("остановлен по времени (SIGTERM)")
    signal.signal(signal.SIGTERM, on_term)
    try:
        with torch.inference_mode():
            q.run()
    except BaseException as e:  # noqa: BLE001 — журнал и вердикт нужны при любом сбое, включая нехватку памяти
        traceback.print_exc()
        q.gate("без_исключений", False, "%s: %s: %s" % (q.cur, type(e).__name__, str(e)[:300]))
    return q.verdict()


if __name__ == "__main__":
    sys.exit(main())
