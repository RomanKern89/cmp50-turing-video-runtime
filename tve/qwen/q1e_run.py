# -*- coding: utf-8 -*-
"""Q1e: узел Cmp50QwenSafe v4 целиком — внимание center + ядро распаковки GGUF + ветка LoRA. Одна карта CMP 50HX, до 5 минут.
Основа — q0b_run.py, q1c_run.py, q1d_run.py без изменений.

  эталон  fp32, штатный код, шаги 1-8; на шаге 1 попутно запоминаются настоящие входы 36 слоёв (блоки 0, 30, 59)
  слои    ветка LoRA отдельно от базового веса против B(Ax) в fp64; КОНТРОЛЬ: ветка отключена -> ошибка ровно 1 по построению
  node    узел v4, ведомо, шаги 1, 2 и 8
  v3      тот же узел без новых частей: шаг 1 обязан повторить число прогона Q1d (значит, модель, входы и эталон те же, и мерка
          V7 из Q1d годится), шаг 2 — время и ошибка рядом
  drop    КОНТРОЛЬ: проход без LoRA, шаг 1
  free    узел v4 сам по себе, 8 шагов от того же шума; final_ref.png, final_node.png

Почему контроль слоёв другой, чем в Q1w. Там вход был случайный с одним каналом в 10 000 раз больше остальных, и 99,997 % выхода
давал один столбец веса. LoRA меняет этот столбец на 1e-4..6e-4, а округление fp16 даёт 3e-4 и с веткой, и без неё: мерка «ошибка
всего выхода» отключённую ветку почти не видела. Здесь умножение на базовый вес обнулено и сравнивается только вклад LoRA.
Последняя строка Q1E_VERDICT PASS|FAIL (код 0|1).
"""
import argparse
import contextlib
import gc
import logging
import os
import signal
import statistics
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q0b_run as qb  # noqa: E402
import q1c_run as qc  # noqa: E402
import q1d_run as qd  # noqa: E402

ENV = {"lora": "CMP50_QWEN_LORA_BRANCH", "kernel": "CMP50_QWEN_GGUF_KERNEL"}
CHECKED = (1, 2, 8)
TITLES = {"node": "v4: center + ядро + ветка", "v3": "v3: только center", "V7": "fp32, 8 битов (мерка bf16), из Q1d",
          "drop": "КОНТРОЛЬ: v4 без LoRA"}
# прогон Q1d на CMP 50HX, run_20261216T173647Z/result.json: та же модель, LoRA, эмбеддинги, сид и сетка
Q1D_V7 = {1: 0.06744811164964196, 2: 0.06717301121844245, 8: 0.016142311293939247}
Q1D_V3 = {1: 0.025750939697237508, 2: 0.022550492059979513, 8: 0.004838098851752824}
MAX_PART = 5e-3      # ошибка вклада LoRA, медиана по слоям
CONTROL = 5.0        # во сколько раз ошибка контроля обязана превышать ошибку ветки — порог Q1w, но теперь на КАЖДОМ слое


def parse(argv=None):
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--expect-v3", type=float, default=Q1D_V3[1], help="ошибка v3 на шаге 1 в прогоне Q1d; 0 — не сверять (и мерки V7 нет)")
    own, rest = ap.parse_known_args(argv)
    a = qd.parse(rest)
    a.expect_v3 = own.expect_v3
    return a


class Inputs:
    """Настоящие входы слоёв из эталонного прохода: до TOKENS токенов, равномерно. На счёт не влияет."""
    TOKENS = 512

    def __init__(self, dm, blocks):
        self.x, self.h = {}, []
        for i in blocks:
            for path, key in qb.NODE_LAYERS.items():
                mod = dm.transformer_blocks[i].get_submodule(path)
                self.h.append(mod.register_forward_pre_hook(lambda m, args, k=(i, path, key): self.see(k, args[0])))

    def see(self, k, x):
        import torch
        if k not in self.x:                       # первый вызов — шаг 1
            x = x[:1].reshape(1, -1, x.shape[-1])
            n = x.shape[1]
            self.x[k] = x[:, torch.linspace(0, n - 1, min(n, self.TOKENS), device=x.device).long()].float().cpu()

    def close(self):
        for h in self.h:
            h.remove()


class Q1e(qd.Q1d):
    def node(self, tag, mode, warm=False, lora=True, kernel=True, drop=False):
        for k, on in (("lora", lora), ("kernel", kernel)):
            os.environ[ENV[k]] = "1" if on else "0"
        try:
            m, st = super().node(tag, mode, warm)
        finally:
            for var in ENV.values():
                os.environ.pop(var, None)
        if st.center is not (mode == "center"):
            raise RuntimeError("узел %s: режим внимания %s, а центрирование ключей = %s" % (tag, mode, st.center))
        if (st.ext is not None) is not (lora or kernel):
            raise RuntimeError("узел %s: новые части %s, а просили lora=%s kernel=%s" % (tag, st.ext, lora, kernel))
        if drop:
            st.ext.drop_branch = True
        return m, st

    def weights_gate(self, v, st, n):
        """Доказательство по счётчикам: все слои блоков с LoRA — веткой, все Q5_K/Q6_K/Q8_0 — ядром; у v3 — ничего."""
        x = st.ext
        if x is None:
            return
        got = sum(x.n_kernel.values())
        ok = x.n_branch >= 12 * self.blocks * n and not x.why and x.in_ram == 0 and got >= self.n_quant * n \
            and not set(x.n_stock) & set(self.qw.KERNELS)
        self.gate("%s.веса_новым_путём" % v, ok, "проходов %d, квантованных весов %d; %s" % (n, self.n_quant, x.report()))

    # ---- слои

    def layer_gate(self):
        import torch
        self.cur = "слои"
        self.clean()
        qs, dm, F = self.qs, self.base.model.diffusion_model, torch.nn.functional
        plain = lambda t: t.as_subclass(torch.Tensor)  # noqa: E731
        stock = getattr(self.gguf["dequantize_tensor"], "cmp50_stock", self.gguf["dequantize_tensor"])
        _, s0 = self.node("layers_v3", "center", lora=False, kernel=False)
        _, s1 = self.node("layers_v4", "center")
        s0.persist = s1.persist = False
        real, rows = qs._gemm16, []
        g = torch.Generator().manual_seed(self.a.seed)

        def run(st, mod, x, zero=None, seen=None):
            """Выход слоя без смещения. zero — базовый вес: его умножение отдаёт ноль, остаётся только ветка."""
            def gemm(u, w):
                if zero is None or w.shape != zero.shape:
                    return real(u, w)
                seen.append(torch.equal(plain(w), zero))
                return real(u, w).zero_()

            def once(r):
                y, s, _ = r.lin(mod, "x", src=qs._Src(x))
                return r.true(y, s, None)
            st.exp.clear()                         # слои считаются поодиночке под одним именем
            qs._gemm16 = gemm
            try:
                with st.ext.scope() if st.ext else contextlib.nullcontext():
                    return qs._run_sub(st, "x", once, lambda: x.new_full((), float("nan")))
            finally:
                qs._gemm16 = real
        for (i, path, key), x in self.inputs.x.items():
            mod = dm.transformer_blocks[i].get_submodule(path)
            x = x.to(mod.weight.device)
            w0 = plain(stock(mod.weight, torch.float16))
            loras = [(v.weights, float(k)) for ps, _ in getattr(mod.weight, "patches", []) for k, v, *_ in ps]

            def part(z):                           # вклад LoRA прямо из файла LoRA, мимо кода узла
                out = 0.0
                for (up, down, alpha, *_), k in loras:
                    t = F.linear(F.linear(z.double(), down.to(z.device).double()), up.to(z.device).double())
                    out = out + t * (k * (float(alpha) / down.shape[0] if alpha is not None else 1.0))
                return out
            rel = lambda a, b: float((a.double() - b.double()).norm() / b.double().norm())  # noqa: E731
            full = F.linear(x, mod.get_weight(mod.weight, torch.float32).to(torch.float32))
            d = part(x)
            zero_lora = not torch.is_tensor(d) or float(d.norm()) == 0.0
            s1.ext.release()
            r = {"layer": "b%d.%s" % (i, key), "zero": zero_lora, "v3": rel(run(s0, mod, x), full), "v4": rel(run(s1, mod, x), full)}
            seen = []
            only = run(s1, mod, x, zero=w0, seen=seen)
            s1.ext.drop_branch = True
            none = run(s1, mod, x, zero=w0, seen=seen)
            r["v4_drop"] = rel(run(s1, mod, x), full)
            s1.ext.drop_branch = False
            r["base_ok"] = bool(seen) and all(seen)
            if zero_lora:
                r["zero_ok"] = float(only.abs().max()) == 0.0
            else:
                r["part"], r["part_drop"] = rel(only, d), rel(none, d)
                r["share"] = float(d.norm() / full.double().norm())
                z = torch.randn(1, 64, x.shape[-1], generator=g).mul_(30)   # вход контроля Q1w — чтобы видеть, почему он был слеп
                z[..., 7] *= 1e4
                z = z.to(x.device)
                r["share_q1w"] = float(part(z).norm() / F.linear(z, w0.float()).double().norm())
            rows.append(r)
        s1.ext.release()
        self.res["layers"] = rows
        live = [r for r in rows if not r["zero"]]
        med = lambda k, rs=live: statistics.median(r[k] for r in rs)  # noqa: E731
        want = 12 * len({r["layer"].split(".")[0] for r in rows})
        enough = len(rows) == want == 12 * len(self.layer_blocks) and len(live) >= len(rows) // 2
        idle = [r["layer"] for r in rows if r["zero"]]
        self.gate("A.базовый_вес_без_LoRA_бит_в_бит", enough and all(r["base_ok"] for r in rows), "слоёв %d, с ненулевой LoRA %d" % (len(rows), len(live)))
        if not live:
            return True
        worst = max(live, key=lambda r: r["part"])
        self.gate("A.ветка_равна_LoRA", med("part") <= MAX_PART and all(r["zero_ok"] for r in rows if r["zero"]) and not s1.ext.why,
                  "ошибка вклада: медиана %.2e, худший слой %s %.2e; LoRA нулевая у %s" % (med("part"), worst["layer"], worst["part"], idle or "никого"))
        low = min(live, key=lambda r: r["part_drop"] / r["part"])
        self.gate("A.КОНТРОЛЬ_без_ветки_ошибка_большая", all(r["part_drop"] > CONTROL * r["part"] for r in live),
                  "без ветки %.6f..%.6f; наименьшее отношение %.1f у %s, порог %g на каждом слое" % (
                      min(r["part_drop"] for r in live), max(r["part_drop"] for r in live), low["part_drop"] / low["part"], low["layer"], CONTROL))
        self.gate("A.выход_слоя_не_хуже_v3", med("v4", rows) <= 1.05 * med("v3", rows) and all(r["v4"] <= 1.3 * r["v3"] for r in rows),
                  "медиана: v4 %.2e, v3 %.2e, v4 без ветки %.2e; наибольшее v4/v3 %.2f" % (
                      med("v4", rows), med("v3", rows), med("v4_drop", rows), max(r["v4"] / r["v3"] for r in rows)))
        self.info("доля LoRA в выходе слоя", "на настоящих входах: медиана %.2e (%.2e..%.2e); на входе прежнего контроля Q1w: %.2e (%.2e..%.2e)" % (
            med("share"), min(r["share"] for r in live), max(r["share"] for r in live), med("share_q1w"),
            min(r["share_q1w"] for r in live), max(r["share_q1w"] for r in live)))
        return True

    # ---- сценарий

    def run(self):
        import torch
        a = self.a
        if not self.forbidden():
            self.say("запрещённый режим включён — счёт не начинаю")
            return
        for var in ("CMP50_QWEN_ATTN_MODE", "CMP50_QWEN_LORA_CACHE_MB", *ENV.values()):
            os.environ.pop(var, None)
        self.prepare()
        if self.qs.VERSION != 4 or not hasattr(self.qs, "_weight_ext"):
            raise RuntimeError("это не узел v4: версия %s" % self.qs.VERSION)
        os.environ[ENV["kernel"]] = "1"                    # узел загрузит модуль сам — берём тот же экземпляр
        self.qw = sys.modules[type(self.qs._weight_ext()).__module__]
        os.environ.pop(ENV["kernel"])
        dm = self.base.model.diffusion_model
        self.gguf = self.qw._gguf_globals(dm.transformer_blocks[0].attn.to_q)
        if self.gguf is None:
            raise RuntimeError("слои не из ComfyUI-GGUF: проверять нечего")
        self.n_quant = sum(getattr(getattr(p, "tensor_type", None), "name", "") in self.qw.KERNELS for p in dm.parameters())
        dev = self.b.device()
        path = self.qw.kernel_ready(dev)
        self.gate("ядро.загрузилось", path is not None and self.n_quant > 0, "%s на %s; весов Q5_K/Q6_K/Q8_0: %d" % (path, dev, self.n_quant))
        is32 = self.base.model.get_dtype_inference() == torch.float32
        self.gate("эталон.тип_счёта_fp32", is32, self.base.model.get_dtype_inference())
        if path is None or not is32:
            return

        self.layer_blocks = sorted({0, self.blocks // 2, self.blocks - 1})
        self.inputs = Inputs(dm, self.layer_blocks)
        try:
            t32 = self.reference(0, 2).dt[1]
        finally:
            self.inputs.close()

        def layers():
            with qb.Types():                               # запрещённый тип останавливает умножение и здесь
                return self.layer_gate()
        self.attempt("слои", 6, layers, reserve=0)
        self.inputs.x.clear()

        # --- v4, ведомые шаги 1 и 2
        mn, sn = self.node("node", "center")
        pn = self.run_mode("node", mn, sn, 0, 2)
        self.exp = dict(sn.exp)
        self.gate("узел.конечен", all(pn.finite), sn.report())
        if not all(pn.finite):
            return
        tn = pn.dt[1]

        # --- v3: шаг 1 с пустой таблицей, как в Q1d; шаг 2 с выученной — время без пересчётов
        def v3():
            m, st = self.node("v3", "center", lora=False, kernel=False)
            p1 = self.run_mode("v3", m, st, 0, 1)
            st.exp.update({k: max(v, st.exp.get(k, 0)) for k, v in self.exp.items()})
            return p1.err[0], self.run_mode("v3", m, st, 1, 2)
        got = self.attempt("v3", 3.2 * tn, v3)
        name = "входы_и_эталон_те_же_что_в_Q1d"
        if got is None or not a.expect_v3:
            self.gate(name, None, "v3 не измерена" if a.expect_v3 else "сверка отключена (--expect-v3 0)")
        else:
            same = abs(got[0] / a.expect_v3 - 1) <= 0.01
            self.gate(name, same, "ошибка v3 на шаге 1 %.5e, в Q1d %.5e, допуск 1 %%" % (got[0], a.expect_v3))
            if same:
                self.res["variants"]["V7"] = {"err": {k: e for k, e in self.v7.items() if k <= self.steps}, "cos": {}, "pass_s": {}, "psnr": {}}

        def drop():
            m, st = self.node("drop", "center", warm=True, drop=True)
            return self.run_mode("drop", m, st, 0, 1).err[0]
        e = self.attempt("drop", 1.3 * tn, drop)
        self.gate("КОНТРОЛЬ.проход_без_LoRA_портит", None if e is None else e > CONTROL * pn.err[0],
                  "" if e is None else "ошибка %.3e, у узла %.3e" % (e, pn.err[0]))

        # --- остаток эталона, v4 на последнем шаге, свободный прогон
        n = self.steps
        if self.attempt("эталон до шага %d" % n, (n - 2) * 1.03 * t32, lambda: self.reference(2, n)) is not None:
            self.attempt("node, шаг %d" % n, 1.6 * tn, lambda: self.run_mode("node", mn, sn, n - 1, n))
            self.exp = dict(sn.exp)
        self.weights_gate("node", sn, sum(len(self.res["stages"][s]["steps"]) for s in self.res["stages"] if s.startswith("node_steps")
                                          and isinstance(self.res["stages"][s], dict)))
        self.versus([k for k in CHECKED if k <= n])
        self.better()
        self.free(tn)
        f = self.res.get("free")
        old = self.res["variants"].get("v3", {}).get("pass_s", {}).get(2)
        if f and old:
            f["v3_pass_s"] = old
            mean = f["sum_s"] / n
            self.gate("время.v4_быстрее_v3", mean < old, "проход v4 в свободном прогоне %.2f с (среднее из %d), v3 %.2f с, x%.2f" % (mean, n, old, old / mean))
        else:
            self.gate("время.v4_быстрее_v3", None, "не измерено")
        self.attempt("картинки", 8, self.pictures, reserve=0)

    v7, v3 = Q1D_V7, Q1D_V3

    def better(self):
        """Новые части не имеют права ухудшить ответ v3: шаги 1 и 2 — измеренные здесь, шаг 8 — число из Q1d."""
        row = self.res["variants"]
        old = {**({8: self.v3[8]} if "V7" in row else {}), **row.get("v3", {"err": {}})["err"]}
        for k in (k for k in CHECKED if k <= self.steps):
            e, o = row["node"]["err"].get(k), old.get(k)
            self.gate("v4_не_хуже_v3_шаг_%d" % k, None if e is None or o is None else e <= 1.05 * o,
                      "не измерено" if e is None or o is None else "v4 %.3e, v3 %.3e, отношение %.2f" % (e, o, e / o))

    def free(self, tn):
        keep, box = self.node, []

        def node(*a, **k):
            box.append(keep(*a, **k))
            return box[-1]
        self.node = node
        try:
            super().free(tn)
        finally:
            del self.node
        if box and "free" in self.res:
            self.weights_gate("free", box[-1][1], self.steps)

    def table(self):
        rows = self.res["variants"]
        print("TABLE %-6s %-40s %10s %10s %10s %9s" % ("код", "вариант", "шаг 1", "шаг 2", "шаг 8", "с, шаг 2"))
        for v, title in TITLES.items():
            r = rows.get(v)
            f = lambda d, k, p: (p % d[k]) if k in d else "-"  # noqa: E731
            print("TABLE %-6s %-40s %s" % (v, title, "SKIP" if r is None else "%10s %10s %10s %9s" % (
                *(f(r["err"], k, "%.3e") for k in CHECKED), f(r["pass_s"], 2, "%.2f"))))
        f = self.res.get("free")
        if f:
            print("TABLE свободный прогон: %s с, эталон %s с (x%.2f), PSNR %s" % (f["sum_s"], f["ref_sum_s"], f["ref_sum_s"] / f["sum_s"], f.get("psnr", "-")))
        sys.stdout.flush()

    def need(self):
        steps = getattr(self, "steps", 8)
        ks = [k for k in CHECKED if k <= steps]
        return ["ядро.загрузилось", "узел.конечен", "A.базовый_вес_без_LoRA_бит_в_бит", "A.ветка_равна_LoRA", "A.КОНТРОЛЬ_без_ветки_ошибка_большая",
                "A.выход_слоя_не_хуже_v3", "входы_и_эталон_те_же_что_в_Q1d", "КОНТРОЛЬ.проход_без_LoRA_портит", "node.веса_новым_путём",
                *["узел<=V7_шаг_%d" % k for k in ks], *["v4_не_хуже_v3_шаг_%d" % k for k in ks], "свободный_прогон.конечен_без_fp32",
                "free.веса_новым_путём", "время.v4_быстрее_v3", "картинки.сохранены"]

    def verdict(self):
        pics = [os.path.join(self.a.out, n) for n in ("final_ref.png", "final_node.png")]
        self.gate("картинки.сохранены", all(os.path.exists(p) and os.path.getsize(p) > 0 for p in pics) or None, "final_ref.png, final_node.png")
        bad = [k for k, g in self.gates.items() if g["ok"] is not True] + [k + " (не дошли)" for k in self.need() if k not in self.gates]
        self.res["seconds"] = round(time.time() - qb.T0, 1)
        self.res["verdict"], self.res["not_passed"], self.res["partial_load"] = "FAIL" if bad else "PASS", bad, self.partial
        self.save()
        self.say("ВСЕГО %.0f с; ворот %d, не пройдено: %s" % (self.res["seconds"], len(self.gates), bad or "нет"))
        if self.partial:
            print("ВНИМАНИЕ: веса не целиком на карте, времена включают пересылку")
        self.table()
        print("Q1E_SKIPPED %s" % ("; ".join(self.skipped) or "нет"))
        print("Q1E_VERDICT", self.res["verdict"], flush=True)
        return 1 if bad else 0


class Backend(qb.RealBackend):
    def device(self):
        import comfy.model_management as mm
        return mm.get_torch_device()


def main(argv=None, backend=Backend):
    a = parse(argv)
    os.makedirs(a.out, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", stream=sys.stdout)
    qd.TITLES = {**TITLES}                                 # pictures() Q1d смотрит, не взята ли V7 из каталога Q1c: нет
    qd.TITLES["V7"] = "мерка bf16"
    b = backend(a)
    import torch
    q = Q1e(a, b)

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
