# -*- coding: utf-8 -*-
"""Q1d: узел Cmp50QwenSafe v3, внимание в fp16 с вычтенным средним ключей (режим center) как основной. Одна карта CMP 50HX,
отдельный процесс, до 10 минут. Основа — q0b_run.py и q1c_run.py без изменений.

  эталон  fp32, штатный код, шаги 1-8 подряд: он же — эталон свободного прогона (сэмплер получает только его ответы)
  node    узел center, ведомо, шаги 1-4 и 8, одна таблица показателей
  off     КОНТРОЛЬ: режим off, шаг 1 — обязан повторить Q1b/Q1c (0.1094)
  bad     КОНТРОЛЬ: сдвиг у чётных и нечётных ключей разный, шаг 1 — обязан испортить ответ
  V7      мерка bf16, те же шаги. Не пересчитывается, если доказано, что входы те же, что в Q1c (--q1c): см. same_as_q1c
  free    узел center сам по себе, 8 шагов от того же шума; картинки рядом с эталоном, PSNR — сведения

Ворота: ошибка узла <= V7 на шагах 1, 2, 3, 4, 8; оба контроля; счётчики типов; свободный прогон конечен и без fp32-блоков.
Последняя строка Q1D_VERDICT PASS|FAIL (код 0|1).
"""
import argparse
import gc
import hashlib
import json
import logging
import os
import signal
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q0b_run as qb  # noqa: E402
import q1c_run as qc  # noqa: E402

TITLES = {"node": "узел, k без среднего", "V7": "fp32, 8 битов (мерка bf16)", "off": "КОНТРОЛЬ режим off",
          "bad": "КОНТРОЛЬ сдвиг ключей разный"}
CHECKED = (1, 2, 3, 4, 8)


def parse(argv=None):
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--q1c", default="", help="каталог прогона Q1c (result.json, env.txt, dump_b*_step1.pt) или пусто")
    ap.add_argument("--bad-min", type=float, default=3.0, help="контроль: ошибка с разным сдвигом >= bad-min x ошибка узла")
    ap.add_argument("--no-free", action="store_true")
    own, rest = ap.parse_known_args(argv)
    a = qc.parse(rest)
    for k, v in vars(own).items():
        setattr(a, k, v)
    return a


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


class Compare(qc.Watch):
    """Эталон шага 1: q/k/v блоков, выгруженных в Q1c, обязаны совпасть с нынешними бит в бит. Счёт не меняет."""

    def __init__(self, files):
        super().__init__()
        self.files, self.same = files, {}

    def __call__(self, real, q, k, v, heads, mask, **kw):
        import torch
        i = self.n
        if i in self.files:
            d = torch.load(self.files[i], map_location="cpu", weights_only=True, mmap=True)
            self.same[i] = d["step"] == 1 and all(
                d[n].shape == t.shape and torch.equal(d[n], t.cpu()) for n, t in (("q", qc.peek(q)), ("k", qc.peek(k)), ("v", qc.peek(v))))
            del d
        return super().__call__(real, q, k, v, heads, mask, **kw)


class Q1d(qc.Q1c):
    def node(self, tag, mode, warm=False):
        m = self.qs.Cmp50QwenSafe().patch(self.base, "fp16-safe", True, "q1d_" + tag, attention_mode=mode)[0]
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

    def run_mode(self, v, m, st, k0, k1, hook=None):
        """Ведомые шаги узла + доказательство, что среднее вычиталось ровно во всех (center) или ни в одном (off) внимании."""
        c0, n0 = st.centered, st.attn_calls["fp16"]
        p = self.measure(v, m, st, k0, k1, hook=hook)
        got, n = st.centered - c0, st.attn_calls["fp16"] - n0
        self.gate("%s.среднее_вычиталось_шаги_%d-%d" % (v, k0 + 1, k1), got == (n if st.center else 0), "%d из %d вниманий" % (got, n))
        return p

    def old_run(self):
        """Что из Q1c можно взять: (строка V7, ошибка off) и файлы выгрузки — либо причина отказа."""
        a = self.a
        if not a.q1c:
            return None, {}, "каталог Q1c не задан"
        try:
            with open(os.path.join(a.q1c, "result.json"), encoding="utf-8") as f:
                old = json.load(f)
            with open(os.path.join(a.q1c, "env.txt"), encoding="utf-8") as f:
                sums = {os.path.basename(w[1].lstrip("*")): w[0] for w in (s.split() for s in f) if len(w) == 2 and len(w[0]) == 32}
            import comfy.ldm.qwen_image.model as qm
            here = {"q0b_run.py": qb.__file__, "model.py": qm.__file__}
            for k, path in here.items():
                if sums.get(k) != md5(path):
                    return None, {}, "код %s другой: %s против %s" % (k, sums.get(k), md5(path))
            for k in ("dit", "lora", "embeds", "prompt", "seed", "shift", "steps", "w", "h"):
                if old["args"][k] != getattr(a, k):
                    return None, {}, "параметр %s: в Q1c %r, сейчас %r" % (k, old["args"][k], getattr(a, k))
            v7 = old["variants"]["V7"]
            row = {w: {int(k): x for k, x in v7[w].items()} for w in ("err", "cos", "pass_s", "psnr")}
            if not set(k for k in CHECKED if k <= self.steps) <= set(row["err"]) or not all(0 < e < 1 for e in row["err"].values()):
                return None, {}, "в Q1c нет годной V7: %s" % row["err"]
            if not all(g["ok"] for n, g in old["gates"].items() if n.startswith(("V7.", "эталон."))):
                return None, {}, "в Q1c не пройдены ворота V7 или эталона"
            files = {int(f[6:8]): os.path.join(a.q1c, f) for f in os.listdir(a.q1c) if f.startswith("dump_b") and f.endswith("_step1.pt")}
            if self.blocks - 1 not in files:
                return None, {}, "нет выгрузки последнего блока — совпадение входов не доказать"
            return (row, old["variants"]["off"]["err"]["1"]), files, ""
        except Exception as e:  # noqa: BLE001 — не вышло сверить: просто считаем V7 заново
            return None, {}, "%s: %s" % (type(e).__name__, e)

    def same_as_q1c(self, old, why, cmp, off):
        """V7 берётся из Q1c, только если сошлось всё: параметры и md5 кода; q/k/v выгруженных блоков бит в бит (последний блок
        зависит от всех предыдущих, LoRA, шума и эмбеддингов); ошибка узла без центрирования — число в число (ответ эталона)."""
        ok = old is not None and bool(cmp.same) and all(cmp.same.values()) and set(cmp.same) == set(cmp.files) and off == old[1]
        self.info("входы те же, что в Q1c", "%s; q/k/v блоков: %s; ошибка off %r против %r%s" % (
            "ДА, V7 берётся оттуда" if ok else "НЕТ, V7 считается заново", cmp.same, off, old and old[1], "; " + why if why else ""))
        return ok

    def run(self):
        import torch
        a = self.a
        if not self.forbidden():
            self.say("запрещённый режим включён — счёт не начинаю")
            return
        for var in ("CMP50_QWEN_ATTN_MODE", "CMP50_QWEN_LORA_BRANCH", "CMP50_QWEN_GGUF_KERNEL"):
            os.environ.pop(var, None)
        self.prepare()
        is32 = self.base.model.get_dtype_inference() == torch.float32
        self.gate("эталон.тип_счёта_fp32", is32, self.base.model.get_dtype_inference())
        if not is32:
            return
        old, files, why = self.old_run()
        cmp = Compare(files)
        t32 = self.reference(0, 2, cmp).dt[1]
        self.info("внимание эталона (fp32)", cmp.report())

        # --- узел и контроли
        mn, sn = self.node("node", "center")
        pn = self.run_mode("node", mn, sn, 0, 2)
        self.exp = dict(sn.exp)
        self.gate("узел.конечен", all(pn.finite), sn.report())
        if not all(pn.finite):
            return
        tn = pn.dt[1]
        watch = qc.Watch()

        def off():
            m, st = self.node("off", "off")
            return self.run_mode("off", m, st, 0, 1, hook=watch)
        p = self.attempt("off", 1.4 * tn, off)
        name = "КОНТРОЛЬ.режим_off_как_в_Q1b"
        if p is None:
            self.gate(name, None)
        else:
            self.info("внимание узла (fp16)", watch.report())
            near = not a.expect_off or abs(p.err[0] / a.expect_off - 1) <= a.expect_tol
            self.gate(name, near and p.err[0] > pn.err[0], "ошибка %.4e, ждали %s и больше, чем с центрированием (%.3e)" % (
                p.err[0], "%.4g +-%g%%" % (a.expect_off, 100 * a.expect_tol) if a.expect_off else "любую", pn.err[0]))

        def bad():
            real = self.qs._center_keys

            def uneven(k):                      # у нечётных ключей сдвиг вдвое меньше: softmax обязан измениться
                c = k.mean(dim=2, keepdim=True)
                w = 1.0 - 0.5 * (torch.arange(k.shape[2], device=k.device) % 2).to(k.dtype)
                return k - c * w[:, None]
            self.qs._center_keys = uneven
            try:
                m, st = self.node("bad", "center", warm=True)
                return self.run_mode("bad", m, st, 0, 1)
            finally:
                self.qs._center_keys = real
        b = self.attempt("bad", 1.2 * tn, bad)
        name = "КОНТРОЛЬ.разный_сдвиг_портит"
        self.gate(name, None if b is None else b.err[0] >= a.bad_min * pn.err[0],
                  "" if b is None else "ошибка %.3e, у узла %.3e" % (b.err[0], pn.err[0]))

        # --- мерка V7
        reuse = self.same_as_q1c(old, why, cmp, p.err[0] if p else None)
        if reuse:
            self.res["variants"]["V7"] = old[0]
            TITLES["V7"] += ", из Q1c"
        else:
            self.attempt("V7", 2 * 1.3 * t32, lambda: self.run_rounded("V7"))
        self.versus((1, 2))

        # --- шаги 3, 4 и последний
        for last in sorted(k for k in {min(4, self.steps), self.steps} if k > 2):
            k0 = len(self.ref)
            if last <= k0:
                continue
            if self.attempt("эталон до шага %d" % last, (last - k0) * 1.03 * t32, lambda: self.reference(k0, last)) is None:
                break
            first = k0 if last == 4 else last - 1
            self.attempt("node, до шага %d" % last, 1.2 * tn * (last - first), lambda: self.run_mode("node", mn, sn, first, last))
            if not reuse:
                self.attempt("V7, до шага %d" % last, 1.3 * t32 * (last - first), lambda: self.run_rounded("V7", first, last))
        self.exp = dict(sn.exp)
        self.versus([k for k in CHECKED if 2 < k <= self.steps])
        if not a.no_free:
            self.free(tn)
        self.attempt("картинки", 8, self.pictures, reserve=0)

    def free(self, tn):
        """Свободный прогон с выученной таблицей — как второй и следующие кадры в работе."""
        n = self.steps

        def go():
            if len(self.ref) < n:
                raise RuntimeError("эталон не досчитан до шага %d" % n)
            m, st = self.node("free", "center", warm=True)
            p, ty = self.stage("free_steps1-%d" % n, m, 0, n, ref=False)
            return p, ty, st
        got = self.attempt("free", 1.1 * n * tn, go)
        name = "свободный_прогон.конечен_без_fp32"
        if got is None:
            self.gate(name, None)
            return
        p, ty, st = got
        att = ty.n["attention"]
        self.gate(name, all(p.finite) and st.fallbacks == 0 and not st.fp32_keys and set(att) == {"float16"} and st.centered == att["float16"],
                  "%s; внимание %s, со средним %d" % (st.report(), att, st.centered))
        self.x0[("free", n)] = p.calls[-1][2]
        ref = self.res["ref_pass_s"]
        r = self.res["free"] = {"pass_s": [round(t, 3) for t in p.dt], "sum_s": round(sum(p.dt), 1), "ref_sum_s": round(sum(ref), 1),
                                "x0_rel": [float("%.4e" % qc.rel(p.calls[i][2], self.ref[i][2])) for i in range(n)]}
        self.info("время прохода узла, с", "%s; всего %.1f против %.1f у эталона (x%.2f)" % (
            r["pass_s"], r["sum_s"], r["ref_sum_s"], r["ref_sum_s"] / r["sum_s"]))
        self.info("свободный прогон: расхождение x0 по шагам", r["x0_rel"])

    def pictures(self):
        import torch
        from PIL import Image
        self.cur = "vae"
        self.clean()
        n = self.steps
        if ("ref", n) not in self.x0:
            raise RuntimeError("нет последнего шага эталона")

        def image(v):
            return self.b.decode(self.base.model.process_latent_out(self.x0[(v, n)].float()))

        def png(name, im):
            Image.fromarray((im * 255).round().byte().numpy()).save(os.path.join(self.a.out, name))
        ref = image("ref")
        png("final_ref.png", ref)
        if "из Q1c" in TITLES["V7"]:             # V7 взята из Q1c: конец траектории эталона обязан быть тем же
            import numpy as np
            p = os.path.join(self.a.q1c, "pair_step%d_ref_node.png" % n)
            ok = None
            if os.path.exists(p):
                old = np.asarray(Image.open(p).convert("RGB"))[:, :ref.shape[1]]
                ok = bool(np.array_equal(old, (ref * 255).round().byte().numpy()))
            self.gate("V7_из_Q1c.эталон_последнего_шага_тот_же", ok, "картинка эталона из Q1c пиксель в пиксель" if ok else "сверить не с чем" if ok is None else "картинки разные")
        for v in ("free", "node"):
            if (v, n) in self.x0:
                im = image(v)
                db = qb.psnr(ref, im)
                if v == "free":
                    png("final_node.png", im)
                    png("pair_final_ref_node.png", torch.cat((ref, im), dim=1))
                    self.res["free"]["psnr"] = round(db, 2)
                    self.info("PSNR свободного прогона (справочно)", "%.2f дБ; эталон со сдвигом на 8 пикселей %.2f дБ" % (
                        db, qb.psnr(ref, torch.roll(ref, 8, dims=1))))
                else:
                    self.res["variants"]["node"]["psnr"][n] = round(db, 2)
                    self.info("PSNR ведомого шага %d (справочно)" % n, "%.2f дБ" % db)
        self.save()
        return True

    def verdict(self):
        steps = getattr(self, "steps", 8)
        need = ["узел.конечен", "КОНТРОЛЬ.режим_off_как_в_Q1b", "КОНТРОЛЬ.разный_сдвиг_портит",
                *["узел<=V7_шаг_%d" % k for k in CHECKED if k <= steps]]
        need += [] if self.a.no_free else ["свободный_прогон.конечен_без_fp32"]
        bad = [k for k, g in self.gates.items() if g["ok"] is not True] + [k + " (не дошли)" for k in need if k not in self.gates]
        self.res["seconds"] = round(time.time() - qb.T0, 1)
        self.res["verdict"], self.res["not_passed"], self.res["partial_load"] = "PASS" if not bad else "FAIL", bad, self.partial
        self.save()
        self.say("ВСЕГО %.0f с; ворот %d, не пройдено: %s" % (self.res["seconds"], len(self.gates), bad or "нет"))
        if self.partial:
            print("ВНИМАНИЕ: веса не целиком на карте, времена включают пересылку")
        self.table()
        print("Q1D_SKIPPED %s" % ("; ".join(self.skipped) or "нет"))
        print("Q1D_VERDICT", self.res["verdict"], flush=True)
        return 0 if not bad else 1


def main(argv=None, backend=None):
    a = parse(argv)
    os.makedirs(a.out, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", stream=sys.stdout)
    TITLES["V7"] = "fp32, 8 битов (мерка bf16)"
    qb.TITLES = TITLES
    b = backend(a) if backend else qb.RealBackend(a)
    import torch
    q = Q1d(a, b)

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
