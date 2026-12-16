# -*- coding: utf-8 -*-
"""Q1f: слитные поэлементные ядра узла Cmp50QwenSafe (CMP50_QWEN_FUSED=1) против узла v4. Одна карта CMP 50HX, до 5 минут.
Основа — q0b_run.py, q1c_run.py, q1d_run.py, q1e_run.py без изменений; узел v4 — его исходный файл qwen_safe_v4.py (копия из Q1e).

  эталон  fp32, штатный код, шаги 1-8, и запись в ref_calls.pt (--ref). Если файл есть и совпали md5 весов, LoRA, эмбеддингов и кода,
          сид, размер, сетка и версия torch — считается только шаг 1, сверяется с файлом бит в бит, остальное берётся из файла
  слои    ядро распаковки и ветка LoRA на настоящих входах 36 слоёв — ворота A из Q1e
  v4      узел v4, ведомо, шаги 1-4 и 8
  node    узел Q1f, те же шаги; на шаге 1 в блоках 0, 30, 59 каждый запуск ядра сверяется с прежней цепочкой torch на тех же тензорах
  off     КОНТРОЛЬ: узел Q1f с CMP50_QWEN_FUSED=0, шаг 1 — ответ v4 бит в бит
  drop    КОНТРОЛЬ: проход без LoRA, шаг 1
  страж   КОНТРОЛЬ: подложенный inf, шаг 1, со стражем и без
  free    узел Q1f сам по себе, 8 шагов от того же шума
  части   куда уходит проход: метки времени на самой карте (CUDA events), без остановок очереди; в вердикт не входит

Запусков ядер на проход без пересчётов (L блоков; e — число разных показателей входа у трёх проекций потока):
  absmax 7L, maxes 2L, out_true 10L, gelu_scale 2L, center_cast L, scale_cast 4L + сумма e по 2L тройкам проекций.
Последние строки: Q1F_SPEED (цель 3,4 с, в вердикт не входит), Q1F_VERDICT PASS|FAIL (код 0|1).
"""
import argparse
import contextlib
import gc
import hashlib
import importlib.util
import logging
import os
import signal
import statistics
import sys
import threading
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q0b_run as qb  # noqa: E402
import q1d_run as qd  # noqa: E402
import q1e_run as qe  # noqa: E402

FUSED = "CMP50_QWEN_FUSED"
CHECKED = (1, 2, 3, 4, 8)
METHODS = ("absmax", "cast", "qk", "maxes", "out", "gelu")
TITLES = {"node": "Q1f: слитные ядра", "v4": "v4 (Q1e)", "off": "КОНТРОЛЬ: Q1f, FUSED=0", "drop": "КОНТРОЛЬ: Q1f без LoRA",
          "V7": "fp32, 8 битов (мерка bf16), из Q1d"}
# прогоны Q1d и Q1e на CMP 50HX: та же модель, LoRA, эмбеддинги, сид и сетка
Q1D_V7 = {1: 0.06744811164964196, 2: 0.06717301121844245, 3: 0.05577309385190118, 4: 0.05310473841933998, 8: 0.016142311293939247}
Q1D_V3 = {3: 0.04874780426789972, 4: 0.019570089683788403}
Q1E_V4 = 0.013099590738133238
GAIN, TARGET, PEAK = 0.5, 3.4, 16.54         # с на проход; с на проход; ГиБ
PARTS_TOL = 1.05


def parse(argv=None):
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)      # иначе --node примется за сокращение --node-v4
    ap.add_argument("--node-v4", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen_safe_v4.py"))
    ap.add_argument("--ref", default="", help="файл эталона ref_calls.pt: читается, если годен, иначе создаётся; пусто — не хранить")
    ap.add_argument("--expect-v4", type=float, default=Q1E_V4, help="ошибка v4 на шаге 1 в прогоне Q1e; 0 — не сверять (и мерки V7 нет)")
    own, rest = ap.parse_known_args(argv)
    a = qe.parse(rest)
    for k, v in vars(own).items():
        setattr(a, k, v)
    return a


class Sums(threading.Thread):
    """md5 больших файлов рядом со счётом: один поток процессора, карта не ждёт."""

    def __init__(self, files):
        super().__init__(daemon=True)
        self.files, self.got = files, {}
        self.start()

    def run(self):
        for k, p in self.files.items():
            try:
                h = hashlib.md5()
                with open(p, "rb") as f:
                    while b := f.read(1 << 24):
                        h.update(b)
                self.got[k] = h.hexdigest()
            except OSError as e:
                self.got[k] = "нет: %s" % type(e).__name__


class Spy:
    """Каждый запуск ядра в заданных блоках — ещё и прежней цепочкой torch на тех же тензорах. Ответ узла не меняет."""

    def __init__(self, elem, fused, dm, blocks):
        self.f, self.rows, self.on, self.h = fused, {}, False, []
        old = elem.Fused()
        old.fit = lambda *a, **k: None                       # прежние цепочки qwen_elem, они же ответ при отказе ядра
        for b in blocks:
            self.h += [dm.transformer_blocks[b].register_forward_pre_hook(lambda *a: self.turn(True)),
                       dm.transformer_blocks[b].register_forward_hook(lambda *a: self.turn(False))]
        for name in METHODS:
            setattr(fused, name, self.wrap(name, getattr(fused, name), getattr(old, name)))

    def turn(self, on):
        self.on = on

    def wrap(self, name, new, old):
        import torch

        def call(*a):
            if not self.on:
                return new(*a)
            want = old(*a)                                   # раньше ядра: GELU пишет на место входа
            got = new(*a)
            r = self.rows.setdefault(name, {"n": 0, "values": 0, "differ": 0, "steps": 0, "bad": 0})
            r["n"] += 1
            for x, y in zip(got if isinstance(got, tuple) else (got,), want if isinstance(want, tuple) else (want,)):
                if x.dtype != y.dtype or x.shape != y.shape:
                    r["bad"] += 1
                elif x.ndim:
                    it = torch.int16 if x.dtype == torch.float16 else torch.int32
                    x, y = x.view(it), y.contiguous().view(it)
                    r["values"] += x.numel()
                    if not torch.equal(x, y):
                        d = (x.long() - y.long()).abs_()
                        r["differ"] += int((d > 0).sum())
                        r["steps"] = max(r["steps"], int(d.max()))
                elif not bool((x == y) | (torch.isnan(x) & torch.isnan(y))):
                    r["bad"] += 1                            # другой максимум для стража
            return got
        return call

    def close(self):
        for h in self.h:
            h.remove()
        for name in METHODS:
            delattr(self.f, name)


class Parts:
    """Время частей прохода по меткам на самой карте: очередь не останавливается. Вложенный кусок вычитается из внешнего."""

    def __init__(self, q, st):
        import torch
        import comfy.ldm.qwen_image.model as qm
        self.torch, self.on, self.ev, self.stack, self.undo = torch, False, [], [], []
        g, f = q.gguf, st.fused
        self.put(g, "dequantize_tensor", "веса")
        self.put(g["GGMLLayer"], "get_weight", "веса")
        self.put(torch.nn.functional, "linear", "умножения")
        self.put(f, "pending", "ветка LoRA", leaf=True)
        self.put(qm, "optimized_attention_masked", "внимание")
        self.put(qm, "apply_rope1", "RoPE")
        for name in METHODS:
            self.put(f, name, "поэлементное")

    def mark(self):
        e = self.torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def put(self, holder, key, name, leaf=False):
        table = isinstance(holder, dict)
        had = key in (holder if table else vars(holder))
        old = holder[key] if table else getattr(holder, key)

        def call(*a, **k):
            if not self.on or (self.stack and self.stack[-1][1]):
                return old(*a, **k)
            row = [name, self.stack[-1][0] if self.stack else None, self.mark(), None]
            self.stack.append((name, leaf))
            try:
                return old(*a, **k)
            finally:
                self.stack.pop()
                row[3] = self.mark()
                self.ev.append(row)
        if table:
            holder[key] = call
            self.undo.append(lambda: holder.__setitem__(key, old))
        else:
            setattr(holder, key, call)
            self.undo.append(lambda: setattr(holder, key, old) if had else delattr(holder, key))

    def close(self):
        for f in reversed(self.undo):
            f()

    def report(self, seconds):
        self.torch.cuda.synchronize()
        t, n = {}, {}
        for name, outer, a, b in self.ev:
            dt = a.elapsed_time(b) / 1e3
            t[name], n[name] = t.get(name, 0.0) + dt, n.get(name, 0) + 1
            if outer:
                t[outer] = t.get(outer, 0.0) - dt
        t["прочее"] = seconds - sum(t.values())
        return {"проход_с": round(seconds, 3), "с": {k: round(v, 3) for k, v in t.items()}, "вызовов": n}


class Q1f(qe.Q1e):
    v7, v3 = Q1D_V7, Q1D_V3

    def node(self, tag, mode, warm=False, fused=True, old=False, **k):
        keep, fused = self.qs, fused and not old
        if fused:
            os.environ[FUSED] = "1"
        if old:
            self.qs = self.qs4
        try:
            m, st = super().node(tag, mode, warm, **k)
        finally:
            self.qs = keep
            os.environ.pop(FUSED, None)
        if (getattr(st, "fused", None) is not None) is not fused:
            raise RuntimeError("узел %s: слитные ядра %s, а просили %s" % (tag, getattr(st, "fused", None), fused))
        if fused:
            self.watch(st)
        return m, st

    # ---- счётчики ядер

    def formula(self, st):
        n = self.blocks
        e = lambda b, *ks: len({st.e("b%d.attn.%s" % (b, k)) for k in ks})  # noqa: E731
        casts = sum(e(b, "to_q", "to_k", "to_v") + e(b, "add_q", "add_k", "add_v") for b in range(n))
        return {"absmax": 7 * n, "scale_cast": 4 * n + casts, "center_cast": n, "maxes": 2 * n, "out_true": 10 * n, "gelu_scale": 2 * n}

    def watch(self, st):
        """Узел зовёт fused.report() один раз после каждого прохода: снимаем счётчики именно за этот проход."""
        f, real = st.fused, st.fused.report
        seen = {"n": dict(f.n), "r": st.recomputes}
        f.passes, f.after = [], None

        def report():
            d = {k: v - seen["n"][k] for k, v in f.n.items()}
            f.passes.append((d, self.formula(st), st.recomputes - seen["r"]))
            seen.update(n=dict(f.n), r=st.recomputes)
            if f.after:
                f.after()
            return real()
        f.report = report

    def kernels_gate(self, v, st, n, exact=False):
        """Проход без пересчётов — ровно по формуле; с пересчётами стража — не меньше; отказов ноль. exact — нужен хоть один точный."""
        f = st.fused
        clean = [p for p in f.passes if p[2] == 0]
        ok = len(f.passes) == n and f.fallbacks == 0 and all(got == want for got, want, _ in clean) \
            and all(got[k] >= want[k] for got, want, _ in f.passes for k in want) and (bool(clean) or not exact)
        self.gate("%s.ядра_по_формуле_без_отказов" % v, ok, "проходов %d, из них без пересчётов %d; на последнем %s, формула %s, пересчётов %d; %s" % (
            len(f.passes), len(clean), *f.passes[-1], type(f).report(f)) if f.passes else "проходов нет")

    # ---- эталон

    def ref_key(self):
        import torch
        import comfy.ldm.qwen_image.model as qm
        a = self.a
        return {"format": 1, "torch": str(torch.__version__), "device": torch.cuda.get_device_name(), "steps": self.steps,
                **{k: getattr(a, k) for k in ("seed", "shift", "w", "h", "prompt")},
                **{k: qd.md5(p) for k, p in (("model.py", qm.__file__), ("q0b_run.py", qb.__file__))}}

    def saved(self, key):
        """(содержимое ref_calls.pt, "") либо (None, почему не годится)."""
        import torch
        path = self.a.ref
        if not path or not os.path.exists(path):
            return None, "файла нет" if path else "хранить не просили"
        try:
            d = torch.load(path, map_location="cpu", weights_only=True)
            diff = [k for k in key if d["key"].get(k) != key[k]]
            if diff or len(d["calls"]) != self.steps:
                return None, "другое: %s" % (diff or "число шагов")
            self.sums.join()
            diff = [k for k, v in self.sums.got.items() if d["md5"].get(k) != v]
            return (None, "другие md5: %s" % diff) if diff else (d, "")
        except Exception as e:  # noqa: BLE001 — негодный файл: считаем заново
            return None, "%s: %s" % (type(e).__name__, str(e)[:200])

    def all_reference(self):
        """Эталон целиком -> время его прохода. Из файла — только если совпало всё, от чего он зависит."""
        import torch
        path, key = self.a.ref, self.ref_key()
        self.inputs = qe.Inputs(self.base.model.diffusion_model, self.layer_blocks)
        try:
            t32 = self.reference(0, 1).dt[0]
        finally:
            self.inputs.close()
        d, why = self.saved(key)
        if d is not None:
            same = all(torch.equal(x, y) for x, y in zip(d["calls"][0], self.ref[0]))
            self.gate("эталон.из_файла_шаг_1_бит_в_бит", same, "%s, посчитан %s, md5 %s" % (path, d["when"], self.sums.got))
            if same:
                self.ref += [tuple(c) for c in d["calls"][1:]]
                for i, c in enumerate(self.ref):
                    self.x0[("ref", i + 1)] = c[2]
                self.res["ref_pass_s"] += d["pass_s"][1:]
                return t32
            why = "шаг 1 не совпал"
        self.info("эталон считается целиком", why)
        self.reference(1, self.steps)
        if path:
            self.sums.join()
            if any(len(v) != 32 for v in self.sums.got.values()):
                self.info("эталон НЕ записан", self.sums.got)
            else:
                torch.save({"key": key, "md5": self.sums.got, "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "pass_s": self.res["ref_pass_s"], "calls": [tuple(t.contiguous().clone() for t in c) for c in self.ref]}, path + ".tmp")
                os.replace(path + ".tmp", path)
                self.info("эталон записан", "%s, %.1f МиБ, md5 %s" % (path, os.path.getsize(path) / 2 ** 20, self.sums.got))
        return t32

    # ---- сценарий

    def load(self):
        """Оба узла, модули ядер, счётчик весов -> можно ли считать."""
        import torch
        a = self.a
        spec = importlib.util.spec_from_file_location("qwen_safe_v4", a.node_v4)
        self.qs4 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.qs4)
        if not hasattr(self.qs, "_fused") or hasattr(self.qs4, "_fused") or not self.qs.VERSION == self.qs4.VERSION == 4:
            raise RuntimeError("нужны узел Q1f и исходный узел v4: %s, %s" % (a.node, a.node_v4))
        os.environ[qe.ENV["kernel"]] = os.environ[FUSED] = "1"         # узел загрузит модули сам — берём те же экземпляры
        self.qw = sys.modules[type(self.qs._weight_ext()).__module__]
        self.elem = sys.modules[type(self.qs._fused()).__module__]
        os.environ.pop(qe.ENV["kernel"])
        os.environ.pop(FUSED)
        dm = self.base.model.diffusion_model
        self.gguf = self.qw._gguf_globals(dm.transformer_blocks[0].attn.to_q)
        if self.gguf is None:
            raise RuntimeError("слои не из ComfyUI-GGUF: проверять нечего")
        self.n_quant = sum(getattr(getattr(p, "tensor_type", None), "name", "") in self.qw.KERNELS for p in dm.parameters())
        dev = self.b.device()
        path, el = self.qw.kernel_ready(dev), self.elem.ready(dev)
        self.gate("ядро.загрузилось", path is not None and self.n_quant > 0, "%s на %s; весов Q5_K/Q6_K/Q8_0: %d" % (path, dev, self.n_quant))
        self.gate("поэлементные_ядра.загрузились", el is not None, "%s; addcmul этого torch: %s" % (el[0], "слитная" if el[1] else "два округления") if el
                  else "причина выше в журнале")
        is32 = self.base.model.get_dtype_inference() == torch.float32
        self.gate("эталон.тип_счёта_fp32", is32, self.base.model.get_dtype_inference())
        return path is not None and el is not None and is32

    def run(self):
        a = self.a
        if not self.forbidden():
            self.say("запрещённый режим включён — счёт не начинаю")
            return
        for var in ("CMP50_QWEN_ATTN_MODE", "CMP50_QWEN_LORA_CACHE_MB", FUSED, *qe.ENV.values()):
            os.environ.pop(var, None)
        self.sums = Sums({k: getattr(a, k) for k in ("dit", "lora", "embeds")}) if a.ref else None
        self.prepare()
        if not self.load():
            return
        self.layer_blocks = sorted({0, self.blocks // 2, self.blocks - 1})
        t32 = self.all_reference()

        def layers():
            with qb.Types():                               # запрещённый тип останавливает умножение и здесь
                return self.layer_gate()
        self.attempt("слои", 6, layers, reserve=0)
        self.inputs.x.clear()

        # --- v4, затем узел Q1f: те же шаги в том же порядке, у каждого своя таблица
        n, mid = self.steps, min(4, self.steps)
        m4, s4 = self.node("v4", "center", old=True)
        p4 = self.run_mode("v4", m4, s4, 0, mid)
        if n > mid:
            self.run_mode("v4", m4, s4, n - 1, n)
        near = abs(p4.err[0] / a.expect_v4 - 1) <= 0.01 if a.expect_v4 else None
        self.gate("входы_и_эталон_те_же_что_в_Q1e", near, "ошибка v4 на шаге 1 %.17g, в Q1e %.17g, допуск 1 %%" % (p4.err[0], a.expect_v4)
                  if a.expect_v4 else "сверка отключена (--expect-v4 0)")
        if near:
            self.res["variants"]["V7"] = {"err": {k: e for k, e in self.v7.items() if k <= n}, "cos": {}, "pass_s": {}, "psnr": {}}

        mn, sn = self.node("node", "center")
        spy = Spy(self.elem, sn.fused, self.base.model.diffusion_model, self.layer_blocks)

        def first_pass_done():
            sn.fused.after = None
            spy.close()
        sn.fused.after = first_pass_done
        pn = self.run_mode("node", mn, sn, 0, mid)
        self.spy_gate(spy.rows)
        self.gate("узел.конечен", all(pn.finite), sn.report())
        if not all(pn.finite):
            return
        if n > mid:
            self.run_mode("node", mn, sn, n - 1, n)
        self.exp = dict(sn.exp)
        count = mid + (n > mid)
        self.weights_gate("node", sn, count)
        self.kernels_gate("node", sn, count)
        self.better()
        self.gate("таблица_показателей_как_у_v4", sn.exp == s4.exp and sn.recomputes == s4.recomputes, "слоёв %d и %d, пересчётов %d и %d" % (
            len(sn.exp), len(s4.exp), sn.recomputes, s4.recomputes))
        t4, tn = p4.dt[1], pn.dt[1]
        self.gate("время.шаг_2_быстрее_v4_на_0.5_с", t4 - tn >= GAIN, "v4 %.3f с, узел %.3f с, выигрыш %.3f с (x%.2f); эталон %.1f с" % (
            t4, tn, t4 - tn, t4 / tn, t32))
        self.controls(p4.err[0], pn.err[0], t4, tn)
        self.free(tn)
        self.attempt("картинки", 8, self.pictures, reserve=0)

    def controls(self, e4, en, t4, tn):
        import torch

        def off():
            m, st = self.node("off", "center", fused=False)
            p = self.run_mode("off", m, st, 0, 1)
            return torch.equal(p.calls[0][2], self.x0[("v4", 1)]), p.err[0]
        got = self.attempt("off", 1.6 * t4, off)
        self.gate("КОНТРОЛЬ.FUSED=0_ответ_v4", None if got is None else got[0],
                  "" if got is None else "ошибка %.17g, у v4 %.17g, бит в бит: %s" % (got[1], e4, got[0]))

        def drop():
            m, st = self.node("drop", "center", warm=True, drop=True)
            return self.run_mode("drop", m, st, 0, 1).err[0]
        e = self.attempt("drop", 1.6 * tn, drop)
        self.gate("КОНТРОЛЬ.проход_без_LoRA_портит", None if e is None else e > qe.CONTROL * en, "" if e is None else "ошибка %.3e, у узла %.3e" % (e, en))
        self.guard(en, tn)

    def spy_gate(self, rows):
        n = len(self.layer_blocks)
        for k, least in {"absmax": 7 * n, "cast": 4 * n, "qk": n, "maxes": 2 * n, "out": 10 * n, "gelu": 2 * n}.items():
            r = rows.get(k, {"n": 0, "values": 0, "differ": 0, "steps": 0, "bad": 0})
            same = r["differ"] == 0 or (k == "gelu" and r["differ"] <= 1e-3 * r["values"] and r["steps"] <= 1)
            self.gate("ядро_на_настоящих_тензорах.%s" % k, same and r["bad"] == 0 and r["n"] >= least,
                      "запусков %d (не меньше %d), значений %.3e, отличий %d%s, других максимумов %d" % (
                          r["n"], least, r["values"], r["differ"], ", наибольшее %d ступеней fp16" % r["steps"] if k == "gelu" else "", r["bad"]))

    def better(self):
        """Ответ узла обязан быть ответом v4 (бит в бит либо ошибка не больше чем в 1,02 раза), оба — не хуже мерки V7."""
        import torch
        row = self.res["variants"]
        for k in (k for k in CHECKED if k <= self.steps):
            e, o, r = (row.get(v, {"err": {}})["err"].get(k) for v in ("node", "v4", "V7"))
            same = ("node", k) in self.x0 and ("v4", k) in self.x0 and torch.equal(self.x0[("node", k)], self.x0[("v4", k)])
            self.gate("узел_как_v4_шаг_%d" % k, None if e is None or o is None else same or e <= 1.02 * o,
                      "не измерено" if e is None or o is None else "%s; узел %.6e, v4 %.6e" % (
                          "БИТ В БИТ" if same else "НЕ бит в бит, отношение %.4f" % (e / o), e, o))
            self.gate("v4_и_узел<=V7_шаг_%d" % k, None if None in (e, o, r) else max(e, o) <= r,
                      "нет мерки или замера" if None in (e, o, r) else "узел %.3e, v4 %.3e, V7 %.3e" % (e, o, r))
        if self.steps >= 4:
            self.info("v4 НА ШАГАХ 3 И 4 (раньше не измерялось)", "; ".join("шаг %d: v4 %.5e, v3 %.5e, V7 %.5e" % (
                k, row["v4"]["err"][k], self.v3[k], self.v7[k]) for k in (3, 4)))

    def guard(self, base_err, tn):
        real, state = self.qs._gemm16, {"n": 0}

        def poisoned(x, w):
            y = real(x, w)
            state["n"] += 1
            return y.fill_(float("inf")) if state["n"] == 5 else y      # пятое умножение — ветка LoRA второго слоя; один раз за прогон

        def one(on):
            m, st = self.node("guard_%d" % on, "center", warm=True)
            st.guard, st.persist, state["n"] = on, False, 0
            self.qs._gemm16 = poisoned
            try:
                return self.stage("guard_%s" % ("on" if on else "off"), m, 0, 1)[0], st
            finally:
                self.qs._gemm16 = real
        for name, on in (("КОНТРОЛЬ.подложенный_inf_исправлен_стражем", True), ("КОНТРОЛЬ.подложенный_inf_без_стража_портит", False)):
            got = self.attempt(name, 1.6 * tn, lambda on=on: one(on))
            if got is None:
                self.gate(name, None)
                continue
            p, st = got
            if on:
                self.gate(name, all(p.finite) and st.recomputes >= 1 and p.err[0] <= self.a.guard_rel * base_err and st.fused.fallbacks == 0,
                          "пересчётов %d, ошибка %.3e, у узла %.3e" % (st.recomputes, p.err[0], base_err))
            else:
                self.gate(name, not all(p.finite), "ответ конечен: %s, пересчётов %d" % (all(p.finite), st.recomputes))

    def free(self, tn):
        box, keep = [], self.node

        def node(*a, **k):
            box.append(keep(*a, **k))
            return box[-1]
        self.node = node
        try:
            super().free(tn)                              # Q1e: ворота Q1d и счётчики весов
        finally:
            self.__dict__.pop("node", None)
        f = self.res.get("free")
        if not box or not f:
            for k in ("free.ядра_по_формуле_без_отказов", "память.пик_не_выше_v4"):
                self.gate(k, None)
            return
        m, st = box[-1]
        self.kernels_gate("free", st, self.steps, exact=True)
        peak = lambda v: max(s["vram_peak_gib"] for k, s in self.res["stages"].items() if k.startswith(v + "_steps") and isinstance(s, dict))  # noqa: E731
        self.gate("память.пик_не_выше_v4", peak("free") <= PEAK, "свободный прогон %.2f ГиБ, предел %.2f; v4 здесь %.2f; ведомый со сверкой ядер %.2f" % (
            peak("free"), PEAK, peak("v4"), peak("node")))
        f["mean_s"], f["median_s"] = round(f["sum_s"] / self.steps, 3), round(statistics.median(f["pass_s"]), 3)
        self.attempt("части", 3 * tn, lambda: self.parts(m, st, f["median_s"]), reserve=14)

    def parts(self, m, st, plain):
        """Второй из двух ведомых проходов: первый после смены этапа заново готовит матрицы LoRA."""
        pt = Parts(self, st)
        st.fused.after = lambda: setattr(pt, "on", not pt.on)
        try:
            p, _ = self.stage("части", m, 1, 3)
        finally:
            st.fused.after = None
            pt.close()
        r = pt.report(p.dt[1])
        ok = p.dt[1] <= PARTS_TOL * plain
        self.res["parts"] = {**r, "годится": ok, "без_замера_с": plain}
        self.info("ЧАСТИ ПРОХОДА" if ok else "ЧАСТИ ПРОХОДА НЕ СЧИТАЮТСЯ (замер удлинил проход больше чем на 5 %)",
                  "%s; проход без замера (медиана) %.3f с" % (r, plain))
        return True

    # ---- итог

    def table(self):
        rows = self.res["variants"]
        print("TABLE %-5s %-38s %s %9s" % ("код", "вариант", " ".join("%10s" % ("шаг %d" % k) for k in CHECKED), "с, шаг 2"))
        f = lambda d, k, p: (p % d[k]) if k in d else "-"  # noqa: E731
        for v, title in TITLES.items():
            r = rows.get(v)
            print("TABLE %-5s %-38s %s" % (v, title, "SKIP" if r is None else "%s %9s" % (
                " ".join("%10s" % f(r["err"], k, "%.3e") for k in CHECKED), f(r["pass_s"], 2, "%.2f"))))
        f = self.res.get("free", {})
        if f:
            print("TABLE свободный прогон: %s с, эталон %s с (x%.2f), PSNR %s" % (f["sum_s"], f["ref_sum_s"], f["ref_sum_s"] / f["sum_s"], f.get("psnr", "-")))
        if "median_s" in f:
            print("Q1F_SPEED проход: медиана %.3f с, среднее %.3f с; цель %.1f с %s" % (
                f["median_s"], f["mean_s"], TARGET, "ДОСТИГНУТА" if f["median_s"] <= TARGET else "не достигнута"))
        else:
            print("Q1F_SPEED не измерена")
        sys.stdout.flush()

    def need(self):
        ks = [k for k in CHECKED if k <= getattr(self, "steps", 8)]
        return ["ядро.загрузилось", "поэлементные_ядра.загрузились", "A.базовый_вес_без_LoRA_бит_в_бит", "A.ветка_равна_LoRA",
                "A.КОНТРОЛЬ_без_ветки_ошибка_большая", "A.выход_слоя_не_хуже_v3", "входы_и_эталон_те_же_что_в_Q1e", "узел.конечен",
                "node.веса_новым_путём", "node.ядра_по_формуле_без_отказов", *["ядро_на_настоящих_тензорах.%s" % k for k in METHODS],
                *["узел_как_v4_шаг_%d" % k for k in ks], *["v4_и_узел<=V7_шаг_%d" % k for k in ks], "таблица_показателей_как_у_v4",
                "время.шаг_2_быстрее_v4_на_0.5_с", "КОНТРОЛЬ.FUSED=0_ответ_v4", "КОНТРОЛЬ.проход_без_LoRA_портит",
                "КОНТРОЛЬ.подложенный_inf_исправлен_стражем", "КОНТРОЛЬ.подложенный_inf_без_стража_портит", "свободный_прогон.конечен_без_fp32",
                "free.веса_новым_путём", "free.ядра_по_формуле_без_отказов", "память.пик_не_выше_v4", "картинки.сохранены"]

    def verdict(self):
        with contextlib.redirect_stdout(Rename(sys.stdout)):
            return super().verdict()


class Rename:
    """Итог печатает Q1e; строки итога называются по этому пакету."""

    def __init__(self, out):
        self.out = out

    def write(self, s):
        return self.out.write(s.replace("Q1E_", "Q1F_"))

    def flush(self):
        self.out.flush()


def main(argv=None, backend=qe.Backend):
    a = parse(argv)
    os.makedirs(a.out, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", stream=sys.stdout)
    qd.TITLES = {**TITLES, "V7": "мерка bf16"}             # pictures() Q1d смотрит, не взята ли V7 из каталога Q1c: нет
    b = backend(a)
    import torch
    q = Q1f(a, b)

    def on_term(*_):
        raise SystemExit("остановлен по времени (SIGTERM)")
    signal.signal(signal.SIGTERM, on_term)
    try:
        with torch.inference_mode():
            q.run()
    except BaseException as e:  # noqa: BLE001 — журнал и вердикт нужны при любом сбое
        traceback.print_exc()
        q.gate("без_исключений", False, "%s: %s: %s" % (q.cur, type(e).__name__, str(e)[:300]))
    gc.collect()
    return q.verdict()


if __name__ == "__main__":
    sys.exit(main())
