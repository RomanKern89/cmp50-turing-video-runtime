# -*- coding: utf-8 -*-
"""Q1c: внимание в fp32 на первых шагах (порог по сигме) и поиск причины потери точности внимания в fp16.
Одна карта CMP 50HX, отдельный процесс, до 10 минут. Основа — q0b_run.py (Q1b) без изменений: «ведомые» сравнения, счётчики
типов, запреты, округления V7.

  эталон  fp32, штатный код, шаги 1-8. На шаге 1 у блоков 0, 30, 59 снимаются истинные q/k/v (fp32, после RoPE) и ответ того
          же ядра на них в fp32 и в fp16 -> dump_bNN_step1.pt, разбор на ПК: analyze_dump.py. Там же имя ядра SDPA и маска
  node    узел с порогом (0.95), шаги 1-4 и 8, одна таблица показателей на все шаги — как при обычной работе
  V7      fp32 с округлением до 8 битов (мерка bf16), те же шаги
  off     КОНТРОЛЬ: порог выключен, шаг 1 — обязан повторить Q1b (0.109)
  V8      узел, но внимание двумя вызовами ядра: ключи картинки (fp16) и ключи текста (fp32) отдельно; ответы складываются в
          fp32 с точными весами групп exp(L_g) / sum exp(L), L — logsumexp, который возвращает само ядро
  V8x     КОНТРОЛЬ: веса групп переставлены — ошибка обязана вырасти
  V9      (сверх задания, последним, если есть время) узел, внимание целиком в fp16, но из ключей до округления вычтено их
          среднее: softmax от этого не меняется, а округление k становится мельче

Ворота узла: ошибка <= V7 на каждом из шагов 1, 2, 3, 4, 8. Ворота V8 отдельные и на вердикт узла не влияют.
Последние строки: Q1C_V8 PASS|FAIL|SKIP, Q1C_VERDICT PASS|FAIL (код возврата 0|1 — по вердикту узла).
"""
import argparse
import gc
import importlib.util
import logging
import os
import shutil
import signal
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q0b_run as qb  # noqa: E402

GIB = qb.GIB
TITLES = {"node": "узел с порогом сигмы", "V7": "fp32, 8 битов (мерка bf16)", "off": "КОНТРОЛЬ порог выключен",
          "V8": "внимание двумя группами", "V8x": "КОНТРОЛЬ V8, веса неверны", "V9": "внимание fp16, k без среднего"}


def parse(argv=None):
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--sigma", type=float, default=0.95, help="порог сигмы узла")
    ap.add_argument("--expect-off", type=float, default=0.0, help="ошибка шага 1 без порога в Q1b (0 — не сверять)")
    ap.add_argument("--expect-tol", type=float, default=0.03)
    ap.add_argument("--dump-blocks", default="", help="через запятую; пусто — первый, средний, последний")
    ap.add_argument("--dump-max-gib", type=float, default=2.0)
    ap.add_argument("--no-v8", action="store_true")
    ap.add_argument("--no-v9", action="store_true")
    ap.add_argument("--wrong-min", type=float, default=3.0, help="контроль весов: ошибка V8x >= wrong-min x ошибка V8")
    own, rest = ap.parse_known_args(argv)
    a = qb.parse(rest)
    for k, v in vars(own).items():
        setattr(a, k, v)
    return a


# ---------------------------------------------------------------- внимание

def peek(t):
    return t.peek() if hasattr(t, "peek") else t


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


def kernel_names(fn):
    """(ответ fn, имена операций внимания). Профилировщик только процессорный: на карте ничего не меняет."""
    from torch.profiler import ProfilerActivity, profile
    try:
        p = profile(activities=[ProfilerActivity.CPU])
        p.start()
    except Exception as e:  # noqa: BLE001 — имя ядра справочное, счёт важнее
        return fn(), ["не записано: %s" % e]
    try:
        out = fn()
    finally:
        p.stop()
    names = sorted({e.name for e in p.events() if "dot_product" in e.name and e.name != "aten::scaled_dot_product_attention"})
    return out, names or ["SDPA не вызывался"]


class Swap:
    """Подменить qm.optimized_attention_masked на fn(real, q, k, v, heads, mask, **kw) на время этапа. Ставится ДО этапа, поэтому
    счётчики типов q0b_run.Types видят то, что подаёт модель, а fn отвечает за свои типы сама."""

    def __init__(self, fn):
        self.fn = fn

    def __enter__(self):
        import comfy.ldm.qwen_image.model as qm
        self.qm, self.real = qm, qm.optimized_attention_masked
        real, fn = self.real, self.fn

        def attention(q, k, v, heads, mask=None, **kw):
            return fn(real, q, k, v, heads, mask, **kw)
        qm.optimized_attention_masked = attention
        return self.fn

    def __exit__(self, *exc):
        self.qm.optimized_attention_masked = self.real


class Watch:
    """Имя ядра у первого вызова и число вызовов с маской; счёт не меняет."""

    def __init__(self):
        self.n, self.masked, self.kernel, self.shape = 0, 0, None, None

    def __call__(self, real, q, k, v, heads, mask, **kw):
        self.n += 1
        self.masked += mask is not None
        if self.kernel is None:
            self.shape = "%s %s" % (tuple(peek(q).shape), str(peek(q).dtype).replace("torch.", ""))
            out, self.kernel = kernel_names(lambda: real(q, k, v, heads, mask, **kw))
            return out
        return real(q, k, v, heads, mask, **kw)

    def report(self):
        return {"ядро": self.kernel, "q": self.shape, "вызовов": self.n, "с_маской": self.masked}


class Dump(Watch):
    """Эталонный проход: q/k/v в fp32 и ответы ядра. Эталону отдаётся его собственный ответ, он не меняется."""

    def __init__(self, qs, blocks, n_txt, out, cap, say):
        super().__init__()
        self.qs, self.blocks, self.n_txt, self.out, self.cap, self.say = qs, blocks, n_txt, out, cap, say
        self.kernel16, self.files, self.bytes, self.err16 = None, [], 0, {}

    def __call__(self, real, q, k, v, heads, mask, **kw):
        import torch
        i = self.n                                   # одно внимание на блок, шаг 1 — первые вызовы
        if i not in self.blocks or mask is not None:
            return super().__call__(real, q, k, v, heads, mask, **kw)
        q3, k3, v3 = peek(q), peek(k), peek(v)
        if not q3.dtype == k3.dtype == v3.dtype == torch.float32:
            raise TypeError("эталон подал во внимание не fp32")
        out32 = super().__call__(real, q, k, v, heads, mask, **kw)
        sv = self.qs._scale_for(self.qs._absmax(v3), 0)          # ровно то, что делает узел
        half = torch.float16
        out16, names = kernel_names(lambda: real(q3.to(half), k3.to(half), (v3 * (1.0 / sv)).to(half), heads, None, **kw))
        self.kernel16 = self.kernel16 or names
        self.err16[i] = rel(out16.float() * sv, out32)
        size = 4 * (q3.numel() + k3.numel() + v3.numel() + out32.numel()) + 2 * out16.numel()
        free = shutil.disk_usage(self.out).free
        if self.bytes + size > self.cap or free < size + GIB:
            self.say("SKIP выгрузка блока %d: нужно %.2f ГиБ, уже %.2f из %.2f, на диске свободно %.1f" % (
                i, size / GIB, self.bytes / GIB, self.cap / GIB, free / GIB))
            return out32
        name = os.path.join(self.out, "dump_b%02d_step1.pt" % i)
        torch.save({"block": i, "step": 1, "n_txt": self.n_txt, "heads": heads, "sv": float(sv), "torch": str(torch.__version__),
                    "kernel16": names, **{n: t.detach().cpu().clone() for n, t in (
                        ("q", q3), ("k", k3), ("v", v3), ("out32", out32), ("out16", out16))}}, name)
        self.bytes += size
        self.files.append(os.path.basename(name))
        return out32


def efficient_lse(q, k, v):
    """Ядро внимания torch с logsumexp строк. Длина logsumexp бывает добита до кратной 16 (torch 2.5.1: 1500 -> 1504)."""
    import torch
    out, lse = torch._scaled_dot_product_efficient_attention(q, k, v, None, True)[:2]
    n = q.shape[2]
    if out.shape != (*q.shape[:3], v.shape[3]) or lse.dtype != torch.float32 or lse.shape[:2] != q.shape[:2] \
            or lse.shape[2] not in (n, (n + 15) // 16 * 16):
        raise RuntimeError("неожиданный ответ ядра: out %s, logsumexp %s %s" % (tuple(out.shape), tuple(lse.shape), lse.dtype))
    return out, lse[:, :, :n]


class Split:
    """V8. Узел подаёт сюда q/k/v в fp32 (его переключатель attn32) и получает ответ в fp32; округление до fp16 — здесь.

    softmax по двум группам ключей: out = sum_g exp(L_g) A_g / sum_g exp(L_g), L_g = logsumexp строки по группе g.
    Доля группы текста = sigmoid(L_txt - L_img) — без exp больших чисел."""

    def __init__(self, qs, n_txt, n_img, wrong=False, probe=()):
        self.qs, self.n_txt, self.n_img, self.wrong, self.probe = qs, n_txt, n_img, wrong, probe
        self.n, self.calls, self.finite, self.rows = 0, {"img_fp16": 0, "txt_fp32": 0}, [], {}

    def groups(self, q, k, v, sv, img_dtype):
        import torch
        n = self.n_txt
        qi, ki, vi = q.to(img_dtype), k[:, :, n:].to(img_dtype), (v[:, :, n:] * (1.0 / sv)).to(img_dtype)
        oi, li = efficient_lse(qi, ki, vi)
        del qi, ki, vi
        ot, lt = efficient_lse(q, k[:, :, :n], v[:, :, :n])
        self.finite.append(torch.isfinite(li).all() & torch.isfinite(lt).all())
        d = (lt - li)[..., None]
        wt, wi = torch.sigmoid(d), torch.sigmoid(-d)
        if self.wrong:
            wt, wi = wi, wt
        out = oi.float().mul_(sv * wi).add_(ot * wt)
        return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1), wt

    def __call__(self, real, q, k, v, heads, mask, **kw):
        import torch
        if mask is not None:
            raise NotImplementedError("V8 не умеет маску внимания")
        q, k, v = (t.take() if hasattr(t, "take") and hasattr(t, "peek") else t for t in (q, k, v))
        if not q.dtype == k.dtype == v.dtype == torch.float32 or q.shape[2] != self.n_txt + self.n_img:
            raise RuntimeError("V8: вход %s %s, ждали fp32 и %d+%d токенов" % (q.dtype, tuple(q.shape), self.n_txt, self.n_img))
        i, self.n = self.n, self.n + 1
        sv = self.qs._scale_for(self.qs._absmax(v), 0)
        out, wt = self.groups(q, k, v, sv, torch.float16)
        self.calls["img_fp16"] += 1
        self.calls["txt_fp32"] += 1
        if i in self.probe:
            joint = real(q, k, v, heads, None, **kw)
            h = torch.float16
            self.rows[i] = {"обе_группы_fp32": rel(self.groups(q, k, v, sv, torch.float32)[0], joint), "V8": rel(out, joint),
                            "ядро_целиком_fp16": rel(real(q.to(h), k.to(h), (v * (1.0 / sv)).to(h), heads, None, **kw).float() * sv,
                                                     joint),
                            "доля_текста_средняя": float(wt.mean())}
        return out


class Centered:
    """V9. То же ядро целиком в fp16, но из k вычтено среднее по ключам: q(k - c) отличается от qk на число, общее для строки."""

    def __init__(self, qs):
        self.qs, self.n = qs, 0

    def __call__(self, real, q, k, v, heads, mask, **kw):
        import torch
        if mask is not None:
            raise NotImplementedError("V9 не проверялся с маской")
        q, k, v = peek(q), peek(k), peek(v)
        self.n += 1
        h, sv = torch.float16, self.qs._scale_for(self.qs._absmax(v), 0)
        return real(q.to(h), (k - k.mean(dim=2, keepdim=True)).to(h), (v * (1.0 / sv)).to(h), heads, None, **kw).float().mul_(sv)


# ---------------------------------------------------------------- сценарий

class Q1c(qb.Q0b):
    def node(self, tag, sigma, attn32=False, warm=False):
        """Узел со своей таблицей: пустой либо (warm) выученной основным узлом. attn32 — внимание всегда отдаётся в fp32."""
        var = self.qs.DIAG_ENV["attn32"]
        if attn32:
            os.environ[var] = "1"
        try:
            m = self.qs.Cmp50QwenSafe().patch(self.base, "fp16-safe", True, "q1c_" + tag, sigma)[0]
        finally:
            os.environ.pop(var, None)
        st = m.get_attachment("cmp50_qwen_state")
        if st is None:
            raise RuntimeError("узел не подключился к модели")
        if st.exp:
            raise RuntimeError("таблица варианта %s не пуста: %d записей" % (tag, len(st.exp)))
        if m.patches_uuid != self.base.patches_uuid:
            raise RuntimeError("узел сменил patches_uuid: будет лишняя перезагрузка весов")
        if warm:
            st.exp.update(self.exp)
        return m, st

    def measure(self, v, m, st, k0, k1, all32=False, hook=None):
        """Этап узла с доказательством: сколько вниманий пошло в fp32 и fp16, решает сигма каждого шага."""
        c0 = dict(st.attn_calls)
        name = "%s_steps%d-%d" % (v, k0 + 1, k1)
        with Swap(hook or (lambda real, *a, **k: real(*a, **k))):
            p, ty = self.stage(name, m, k0, k1)
        L, T, n = self.blocks, self.linears, k1 - k0
        hi = n if all32 else sum(float(s) >= st.attn_sigma > 0 for s in self.sigmas[k0:k1])
        ok, why = self.counts_ok(ty, 1, 12 * L * n, (T - 12 * L) * n, L * (n - hi), L * hi)
        got = {k: st.attn_calls[k] - c0[k] for k in c0}
        seen = {"fp32": ty.get("attention", "float32"), "fp16": ty.get("attention", "float16")}
        ok = ok and got == seen and st.fallbacks == 0 and not st.fp32_keys
        self.gate("%s%s.считал_как_заявлено_шаги_%d-%d" % ("V8." if v == "V8x" else "", v, k0 + 1, k1), ok,
                  "шагов с вниманием в fp32: %d из %d; узел насчитал %s; %s; %s" % (hi, n, got, why, st.report()))
        self.keep(v, p)
        return p

    def versus(self, steps):
        """Ворота узла по каждому шагу."""
        rows = self.res["variants"]
        for k in steps:
            e, r = (rows.get(v, {"err": {}})["err"].get(k) for v in ("node", "V7"))
            name = "узел<=V7_шаг_%d" % k
            if e is None or r is None or not 0 < r < float("inf"):
                self.gate(name, None, "не измерено: узел %s, V7 %s" % (e, r))
            else:
                self.gate(name, e <= self.a.rel_max * r, "узел %.3e, V7 %.3e, отношение %.2f" % (e, r, e / r))

    def reference(self, k0, k1, hook=None):
        with Swap(hook or (lambda real, *a, **k: real(*a, **k))):
            p, ty = self.stage("ref_steps%d-%d" % (k0 + 1, k1), self.base, k0, k1, ref=False)
        ok, why = self.counts_ok(ty, k1 - k0, 0, self.linears, 0, self.blocks)
        self.gate("эталон.конечен_и_fp32_шаги_%d-%d" % (k0 + 1, k1), ok and all(p.finite), why)
        if not (ok and all(p.finite)):
            raise RuntimeError("эталон негоден, сравнивать не с чем")
        self.ref += p.calls
        for i, c in enumerate(p.calls):
            self.x0[("ref", k0 + i + 1)] = c[2]
        self.res["ref_pass_s"] = [*self.res.get("ref_pass_s", []), *[round(v, 3) for v in p.dt]]
        return p

    def prepare(self):
        """Узел, эмбеддинги, модель, сетка сигм — как в q0b_run.Q0b.run."""
        import torch
        import comfy.sample
        import comfy.samplers
        a = self.a
        spec = importlib.util.spec_from_file_location("qwen_safe", a.node)
        self.qs = qs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(qs)
        for var in (*qs.DIAG_ENV.values(), qs.SIGMA_ENV):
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
        self.steps = a.steps or (8 if a.lora else 4)
        self.info("model", {"class": type(dm).__name__, "steps": self.steps, "blocks": self.blocks, "linear_layers": self.linears,
                            "compute_dtype": str(base.model.get_dtype_inference()), "weight_dtype": str(base.model.get_dtype()),
                            "attention": comfy.ldm.modules.attention.optimized_attention.__name__,
                            "torch": torch.__version__, "gib": round(base.model_size() / GIB, 2)})
        self.sampler = comfy.samplers.sampler_object("euler")
        self.sigmas = comfy.samplers.calculate_sigmas(base.get_model_object("model_sampling"), "simple", self.steps)
        self.lat0 = comfy.sample.fix_empty_latent_channels(base, self.b.latent())
        self.noise = comfy.sample.prepare_noise(self.lat0, a.seed)
        self.info("sigmas", [round(float(s), 4) for s in self.sigmas])
        self.n_txt = self.cond[0][0].shape[1]
        self.n_img = (self.lat0.shape[-2] // 2) * (self.lat0.shape[-1] // 2)

    def run(self):
        import torch
        a = self.a
        if not self.forbidden():
            self.say("запрещённый режим включён — счёт не начинаю")
            return
        self.prepare()
        is32 = self.base.model.get_dtype_inference() == torch.float32
        self.gate("эталон.тип_счёта_fp32", is32, self.base.model.get_dtype_inference())
        if not is32:
            return
        L = self.blocks
        blocks = sorted({int(x) for x in a.dump_blocks.split(",")} if a.dump_blocks else {0, L // 2, L - 1})

        # --- эталон 1-2; на шаге 1 выгрузка (его время поэтому больше обычного)
        dump = Dump(self.qs, blocks, self.n_txt, a.out, a.dump_max_gib * GIB, self.say)
        t32 = self.reference(0, 2, dump).dt[1]
        self.info("внимание эталона (fp32)", dump.report())
        self.info("то же внимание в fp16: ядро", dump.kernel16)
        self.info("ошибка внимания fp16 на истинных q/k/v, по блокам", {k: float("%.3e" % v) for k, v in dump.err16.items()})
        self.info("выгрузка", "%s, всего %.2f ГиБ" % (dump.files, dump.bytes / GIB))
        self.gate("выгрузка.все_блоки", len(dump.files) == len(blocks), "ждали блоки %s" % blocks)

        # --- узел с порогом, одна таблица на все шаги
        mn, sn = self.node("node", a.sigma)
        pn = self.measure("node", mn, sn, 0, 2)
        self.exp = dict(sn.exp)
        self.gate("узел.конечен", all(pn.finite), sn.report())
        if not all(pn.finite):
            return
        tn = pn.dt[1]
        self.attempt("V7", 2 * 1.3 * t32, lambda: self.run_rounded("V7"))
        self.versus((1, 2))

        # --- контроль: порог выключен
        watch = Watch()

        def off():
            m, st = self.node("off", 0.0)
            return self.measure("off", m, st, 0, 1, hook=watch)
        p = self.attempt("off", 0.6 * t32, off)
        name = "КОНТРОЛЬ.порог_выключен_как_в_Q1b"
        if p is None:
            self.gate(name, None)
        else:
            self.info("внимание узла без порога (fp16)", watch.report())
            near = not a.expect_off or abs(p.err[0] / a.expect_off - 1) <= a.expect_tol
            self.gate(name, near and p.err[0] > pn.err[0], "ошибка %.4e, ждали %s и больше, чем с порогом (%.3e)" % (
                p.err[0], "%.4g +-%g%%" % (a.expect_off, 100 * a.expect_tol) if a.expect_off else "любую", pn.err[0]))

        # --- V8 и его контроль
        if not a.no_v8:
            self.v8(blocks, tn)

        # --- шаги 3, 4 и последний
        late = [k for k in (4, self.steps) if k > 2]
        for last in sorted(set(late)):
            k0 = len(self.ref)
            if last <= k0:
                continue
            if self.attempt("эталон до шага %d" % last, (last - k0) * 1.03 * t32, lambda: self.reference(k0, last)) is None:
                break
            first = k0 if last == 4 else last - 1                    # шаги 3 и 4 — одним этапом
            self.attempt("node, до шага %d" % last, 1.2 * tn * (last - first), lambda: self.measure("node", mn, sn, first, last))
            self.attempt("V7, до шага %d" % last, 1.3 * t32 * (last - first), lambda: self.run_rounded("V7", first, last))
            if "V8" in self.res["variants"]:
                self.attempt("V8, шаг %d" % last, 1.2 * tn, lambda: self.split("V8", last - 1, last)[0])
        self.versus([k for k in (3, 4, self.steps) if 2 < k <= self.steps])
        ps = self.res["variants"]["node"]["pass_s"]
        if 4 in ps:
            self.info("время узла на %d шагов, оценка" % self.steps, "%.1f с (шаги 1-2 измерены, остальные по шагу 4: %.2f с); эталон %.1f с" % (
                ps[1] + ps[2] + (self.steps - 2) * ps[4], ps[4], self.steps * t32))

        if not a.no_v9:
            def v9():
                m, st = self.node("V9", a.sigma, attn32=True, warm=True)
                return self.measure("V9", m, st, 0, 2, all32=True, hook=Centered(self.qs))
            self.attempt("V9", 2 * 1.2 * tn, v9)
        self.attempt("картинки", 8, self.pictures, reserve=0)

    def split(self, v, k0, k1, wrong=False, probe=()):
        m, st = self.node("%s_%d" % (v, k0), self.a.sigma, attn32=True, warm=True)
        hook = Split(self.qs, self.n_txt, self.n_img, wrong, probe)
        p = self.measure(v, m, st, k0, k1, all32=True, hook=hook)
        fin = bool(torch_stack_all(hook.finite))
        self.gate("V8.%s_обе_группы_и_logsumexp_шаги_%d-%d" % (v, k0 + 1, k1), fin and hook.calls["img_fp16"] == hook.calls["txt_fp32"]
                  == st.attn_calls["fp32"], "%s, logsumexp конечен: %s" % (hook.calls, fin))
        return p, hook

    def v8(self, blocks, tn):
        got = self.attempt("V8", 2 * 1.2 * tn, lambda: self.split("V8", 0, 2, probe=blocks))
        if got is None:
            return
        p, hook = got
        self.info("V8 внимание по блокам против fp32 целиком", {i: {k: float("%.3e" % x) for k, x in r.items()} for i, r in hook.rows.items()})
        self.gate("V8.формула_весов_точна", len(hook.rows) == len(blocks) and all(r["обе_группы_fp32"] <= 1e-4 for r in hook.rows.values()),
                  "две группы в fp32 против одного вызова в fp32: %s (предел 1e-4)" % ["%.1e" % r["обе_группы_fp32"] for r in hook.rows.values()])
        bad = self.attempt("V8x", 1.2 * tn, lambda: self.split("V8x", 0, 1, wrong=True)[0])
        name = "V8.КОНТРОЛЬ_неверные_веса_портят"
        if bad is None:
            self.gate(name, None)
        else:
            self.gate(name, bad.err[0] >= self.a.wrong_min * p.err[0], "неверные %.3e, верные %.3e" % (bad.err[0], p.err[0]))

    def pictures(self):
        import torch
        import time
        from PIL import Image
        self.cur = "vae"
        self.clean()
        out_fn = self.base.model.process_latent_out

        def png(name, im):
            Image.fromarray((im * 255).round().byte().numpy()).save(os.path.join(self.a.out, name))
        for k in sorted({1, 4, self.steps}):
            mates = [v for v in TITLES if (v, k) in self.x0 and v != "V8x"]
            if ("ref", k) not in self.x0 or not mates:
                continue
            ref = self.b.decode(out_fn(self.x0[("ref", k)].float()))
            for v in mates:
                if v != "node" and self.a.budget - (time.time() - qb.T0) < 5:
                    self.skip("картинка %s, шаг %d" % (v, k), "бюджет времени")
                    continue
                im = self.b.decode(out_fn(self.x0[(v, k)].float()))
                self.res["variants"][v]["psnr"][k] = round(qb.psnr(ref, im), 2)
                if v == "node":
                    png("pair_step%d_ref_node.png" % k, torch.cat((ref, im), dim=1))
            self.info("PSNR x0 к эталону, шаг %d" % k, {v: self.res["variants"][v]["psnr"].get(k) for v in mates})
            self.save()
        return True

    def verdict(self):
        need = ["узел.конечен", "выгрузка.все_блоки", "КОНТРОЛЬ.порог_выключен_как_в_Q1b",
                *["узел<=V7_шаг_%d" % k for k in (1, 2, 3, 4, 8) if k <= getattr(self, "steps", 8)]]
        v8 = {k: g["ok"] for k, g in self.gates.items() if k.startswith("V8.")}
        bad = [k for k, g in self.gates.items() if g["ok"] is not True and k not in v8 and not k.startswith(("V8.", "V9."))]
        bad += [k + " (не дошли)" for k in need if k not in self.gates]
        bad8 = [k for k, ok in v8.items() if ok is not True]
        done = {"V8.формула_весов_точна", "V8.КОНТРОЛЬ_неверные_веса_портят"} <= set(v8)
        self.res["seconds"] = round(qb.time.time() - qb.T0, 1)
        self.res["verdict"], self.res["v8"] = "PASS" if not bad else "FAIL", "FAIL" if bad8 else "PASS" if done else "SKIP"
        self.res["not_passed"], self.res["v8_not_passed"], self.res["partial_load"] = bad, bad8, self.partial
        self.save()
        self.say("ВСЕГО %.0f с; ворот %d, не пройдено: %s; у V8: %s" % (self.res["seconds"], len(self.gates), bad or "нет", bad8 or "нет"))
        if self.partial:
            print("ВНИМАНИЕ: веса не целиком на карте, времена включают пересылку")
        self.table()
        print("Q1C_SKIPPED %s" % ("; ".join(self.skipped) or "нет"))
        print("Q1C_V8", self.res["v8"])
        print("Q1C_VERDICT", self.res["verdict"], flush=True)
        return 0 if not bad else 1


def torch_stack_all(flags):
    import torch
    return torch.stack(flags).all() if flags else False


def main(argv=None, backend=None):
    a = parse(argv)
    os.makedirs(a.out, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", stream=sys.stdout)
    qb.TITLES = TITLES
    b = backend(a) if backend else qb.RealBackend(a)
    import torch
    q = Q1c(a, b)

    def on_term(*_):               # timeout шлёт TERM: успеть напечатать таблицу по уже посчитанному
        raise SystemExit("остановлен по времени (SIGTERM)")
    signal.signal(signal.SIGTERM, on_term)
    try:
        with torch.inference_mode():
            q.run()
    except BaseException as e:  # noqa: BLE001 — журнал и вердикт нужны при любом сбое, включая нехватку памяти
        traceback.print_exc()
        q.gate("без_исключений", False, "%s: %s: %s" % (q.cur, type(e).__name__, str(e)[:300]))
    gc.collect()
    return q.verdict()


if __name__ == "__main__":
    sys.exit(main())
