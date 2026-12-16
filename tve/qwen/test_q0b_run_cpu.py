# -*- coding: utf-8 -*-
"""Самопроверка сценария q0b_run.py на CPU: настоящий сэмплер, BaseModel и ModelPatcher ComfyUI 0.43.0, маленькая
случайная модель вместо весов и интерполяция вместо VAE. Проверяет логику этапов, ворот и вердикта, не скорость.
Запуск: PYTHONUTF8=1 CUDA_VISIBLE_DEVICES= python test_q0b_run_cpu.py
"""
import contextlib
import io
import json
import os
import shutil
import signal
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_qwen_safe_cpu as tq  # noqa: E402  (заглушки, пути, настоящие классы)
import torch  # noqa: E402
import comfy.model_management as mm  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.supported_models  # noqa: E402
import comfy.model_sampling  # noqa: E402
import q0b_run  # noqa: E402

HOOK = {"decode": None}
COND_CALLS = []
KEEP = {}


class TinyBackend:
    def __init__(self, a):
        self.a = a

    def cond(self):
        COND_CALLS.append(1)
        g = torch.Generator().manual_seed(3)
        return [[torch.randn(1, 9, tq.JDIM, generator=g) * 3, {}]]

    def model(self):
        cfg = comfy.supported_models.QwenImage({
            "image_model": "qwen_image", "patch_size": 2, "in_channels": 64, "out_channels": 16, "num_layers": tq.LAYERS,
            "attention_head_dim": tq.DH, "num_attention_heads": tq.HEADS, "joint_attention_dim": tq.JDIM,
            "axes_dims_rope": (8, 12, 12), "dtype": torch.float16})
        cfg.manual_cast_dtype = torch.float32
        m = cfg.get_model({}, device=torch.device("cpu"))
        tq.fill(m.diffusion_model, True, bias_k=0.02)
        for p in m.diffusion_model.parameters():      # веса не на сетке fp16, как после распаковки GGUF и LoRA
            if p.ndim == 2:
                p.data = p.data.float() * (1 + 2 ** -13)
        p = comfy.model_patcher.ModelPatcher(m, torch.device("cpu"), torch.device("cpu"))
        ms = type("MS", (comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST), {})(cfg)
        ms.set_parameters(shift=3.1, multiplier=1.0)
        p.add_object_patch("model_sampling", ms)
        KEEP["base"] = p
        return p

    def latent(self):
        return torch.zeros([1, 4, 24, 32])

    def decode(self, latent):
        if HOOK["decode"]:
            HOOK["decode"]()
        x = torch.sigmoid(latent[0, :3, 0].float())[None]
        return torch.nn.functional.interpolate(x, scale_factor=8, mode="bilinear")[0].permute(1, 2, 0).cpu()


def run(node_src, *extra, files=None):
    d = tempfile.mkdtemp(prefix="q0brun_")
    node = os.path.join(d, "qwen_safe.py")
    with open(node, "w", encoding="utf-8", newline="\n") as f:
        f.write(node_src)
    q0b_run.T0 = time.time()
    buf = io.StringIO()
    old = signal.getsignal(signal.SIGTERM)
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            rc = q0b_run.main(["--comfy", ".", "--dit", "x", "--vae", "x", "--out", d, "--node", node, "--steps", "8", *extra],
                              TinyBackend)
        if files is not None:
            files += os.listdir(d)
        with open(os.path.join(d, "result.json"), encoding="utf-8") as f:
            return rc, json.load(f), buf.getvalue()
    finally:
        signal.signal(signal.SIGTERM, old)
        shutil.rmtree(d, ignore_errors=True)


def main():
    os.environ["CMP50_QWEN_ATTN_MODE"] = "off"            # сценарий Q1b не знает режимов внимания: меряет узел без них
    with open(tq.ARGS.node, encoding="utf-8") as f:
        src = f.read()

    def mut(a, b):
        assert src.count(a) == 1, (src.count(a), a)
        return src.replace(a, b)
    ok = []

    def check(name, cond, info=""):
        ok.append(bool(cond))
        print("%s  %s   %s" % ("PASS" if cond else "FAIL", name, str(info)[:600]), flush=True)

    files = []
    rc, r, log = run(src, files=files)
    if rc:
        print(log[-9000:])
    for k, g in r["gates"].items():
        print("      ", {True: "PASS", False: "FAIL", None: "SKIP"}[g["ok"]], k, g["info"][:260])
    print("\n".join("       " + s for s in log.splitlines() if s.startswith("TABLE") or "INFO V4" in s or "PSNR" in s))
    check("верный узел -> PASS, код 0", rc == 0 and r["verdict"] == "PASS" and log.rstrip().endswith("Q0B_VERDICT PASS"), r["not_passed"])
    want = ["ref_steps1-2", "node_steps1-2", "V7_steps1-2", "V1_steps1-2", "V2_steps1-2", "V3_steps1-2", "guard_on", "guard_off",
            "V4_steps1-2", "V5_steps1-2", "V6_steps1-2", "ref_steps3-4", "node_steps4-4", "V7_steps4-4", "ref_steps5-8",
            "node_steps8-8", "V7_steps8-8"]
    check("все 17 этапов в заданном порядке, пропусков нет", list(r["stages"]) == want and not r["skipped"], list(r["stages"]))
    v = r["variants"]
    check("у каждого варианта ошибка, косинус, время и PSNR", all(
        set(v[k]["err"]) >= {"1", "2"} and set(v[k]["cos"]) >= {"1", "2"} and set(v[k]["pass_s"]) >= {"1", "2"} and "1" in v[k]["psnr"]
        for k in q0b_run.TITLES) and set(v["node"]["psnr"]) == {"1", "4", "8"}, {k: v[k]["psnr"] for k in v})
    check("ошибки вариантов попарно различны (переключатели не слиплись)", len({v[k]["err"]["1"] for k in v}) == len(v) == 8)
    check("картинки сохранены", {"x0_step%d_%s.png" % (k, n) for k in (1, 4, 8) for n in ("ref", "node", "V7")}
          | {"pair_step%d_ref_node.png" % k for k in (1, 4, 8)} <= set(files), sorted(f for f in files if f.endswith("png")))
    check("веса ни разу не перезагружались", not any(s["weights_reloaded"] for s in r["stages"].values()))
    check("старые пороги напечатаны, но в ворота не входят", "СТАРЫЙ_ПОРОГ ошибка<=0.01" in log and "СТАРЫЙ_ПОРОГ 35 дБ" in log
          and not any("35" in k or "0.01" in k for k in r["gates"]))

    # эталон, досчитанный с середины сетки, против сплошного прогона тем же сэмплером
    d8 = {}
    q = q0b_run.Q0b

    class Cut(q):
        def run(self):
            super().run()
            d8["x0"] = {k: t for (n, k), t in self.x0.items() if n == "ref"}
            p, _ = self.stage("whole", self.base, 0, 8, ref=False)
            d8["whole"] = {i + 1: c[2] for i, c in enumerate(p.calls)}
    q0b_run.Q0b = Cut
    run(src)
    q0b_run.Q0b = q
    e = max(tq.rel(d8["x0"][k], d8["whole"][k]) for k in range(1, 9))
    check("эталон кусками = сплошной прогон", e < 1e-4, "макс. отн. расхождение %.1e" % e)
    check("после всех вариантов эталон шагов 1-2 повторяется бит-в-бит (модель чистая)", all(
        torch.equal(d8["x0"][k], d8["whole"][k]) for k in (1, 2)))

    print("\n-- отрицательные контроли")
    rc, r, log = run(mut("        return y if b is None else y.add_(b)\n", "        return y\n"))
    check("смещение потеряно -> FAIL по сравнению с V7", rc == 1 and "узел.ошибка<=1_x_V7" in r["not_passed"], r["gates"]["узел.ошибка<=1_x_V7"])
    rc, r, log = run(src, "--rel-max", "0.001")
    check("порог в 1000 раз жёстче -> FAIL ровно по нему", rc == 1 and r["not_passed"] == ["узел.ошибка<=0.001_x_V7"], r["not_passed"])
    rc, r, log = run(mut("guard=check_finite and not noscale", "guard=False"))
    check("страж отключён внутри узла -> FAIL, без ложного PASS", rc == 1 and "узел.конечен" in r["not_passed"], r["not_passed"])
    rc, r, log = run(mut("    attn32 = run.st.attn32(transformer_options)\n", "    attn32 = False\n"))
    check("переключатель внимания не действует -> FAIL ровно у V1", rc == 1 and r["not_passed"] == ["V1.считал_как_заявлено_шаги_1-2"], r["not_passed"])
    rc, r, log = run(mut('self.diag["lin32"] or ', ""))
    check("переключатель слоёв не действует -> FAIL ровно у V2", rc == 1 and r["not_passed"] == ["V2.считал_как_заявлено_шаги_1-2"], r["not_passed"])
    rc, r, log = run(mut('".attn.add_v", ".attn.to_add_out", ', '".attn.add_v", '))
    check("текстовый поток без одного слоя -> FAIL ровно у V3", rc == 1 and r["not_passed"] == ["V3.считал_как_заявлено_шаги_1-2"], r["not_passed"])
    real = q0b_run.round8
    q0b_run.round8 = lambda x: x.clone()
    rc, r, log = run(src)
    q0b_run.round8 = real
    check("округление V7 не делает ничего -> FAIL (мерка негодна)", rc == 1 and r["not_passed"] == [
        "V7.округление_применялось_шаги_1-2", "узел.ошибка<=1_x_V7", "V7.округление_применялось_шаги_4-4",
        "V7.округление_применялось_шаги_8-8"], r["not_passed"])
    real = q0b_run.BLOCK_MD5
    q0b_run.BLOCK_MD5 = "0"
    rc, r, log = run(src)
    q0b_run.BLOCK_MD5 = real
    check("другая версия кода блока -> V7 SKIP с причиной и FAIL", rc == 1 and "узел.ошибка<=1_x_V7" in r["not_passed"]
          and "другой версии" in str(r["stages"].get("V7")) and "V1" in r["variants"], r["stages"].get("V7"))
    rc, r, log = run(mut("    return F.linear(x16, w16)\n", "    return F.linear(x16.to(torch.bfloat16), w16.to(torch.bfloat16)).to(torch.float16)\n"))
    check("bf16 в умножении -> остановлен до счёта, FAIL", rc == 1 and "запрещённый на CMP тип" in r["gates"]["без_исключений"]["info"]
          and "node_steps1-2" not in r["stages"], r["gates"]["без_исключений"]["info"])
    rc, r, log = run(mut("        st = self.st\n        e = st.e(key)\n",
                         "        st = self.st\n        if st.diag['lin32']:\n            raise RuntimeError('подложенный сбой V2')\n        e = st.e(key)\n"))
    check("сбой одного варианта -> SKIP с причиной, остальное измерено, PASS", rc == 0 and "подложенный сбой V2" in r["stages"]["V2"]
          and "V6" in r["variants"] and "TABLE V2" in log and "Q0B_SKIPPED V2" in log, r["skipped"])
    check("после сбоя посреди варианта следующий стартовал с чистой модели", r["gates"]["V3.считал_как_заявлено_шаги_1-2"]["ok"] is True)

    print("\n-- бюджет и остановка")
    rc, r, log = run(src, "--budget", "0.1")
    check("бюджет исчерпан -> SKIP и FAIL, не ложный PASS", rc == 1 and len(r["skipped"]) >= 8 and "SKIP V7: бюджет времени" in log
          and "Q0B_VERDICT FAIL" in log, r["not_passed"])

    class Tight(q):
        def fits(self, name, est, reserve=20):
            if name[:2] in ("V5", "V6") or name.startswith("эталон до шага"):
                self.a.budget, keep = 0, self.a.budget
                try:
                    return super().fits(name, est, reserve)
                finally:
                    self.a.budget = keep
            return super().fits(name, est, reserve)
    q0b_run.Q0b = Tight
    rc, r, log = run(src)
    q0b_run.Q0b = q
    check("не хватило на V5, V6 и шаги 4/8 -> явные SKIP, вердикт по измеренному", rc == 0 and [s.split(" — ")[0] for s in r["skipped"]] == [
        "V5", "V6", "эталон до шага 4"] and "TABLE V5" in log and "1" in r["variants"]["node"]["psnr"], r["skipped"])
    HOOK["decode"] = lambda: signal.raise_signal(signal.SIGTERM)
    rc, r, log = run(src)
    HOOK["decode"] = None
    check("SIGTERM от timeout -> таблица и вердикт FAIL напечатаны", rc == 1 and "TABLE V6" in log and "Q0B_VERDICT FAIL" in log
          and "SIGTERM" in r["gates"]["без_исключений"]["info"], r["not_passed"])

    print("\n-- чистый старт и запреты")

    class Dirty(q):
        def stage(self, name, model, *a, **k):
            if name.startswith("V1"):              # как в Q0: соседняя ветка оставила на общей модели fp16 и свои методы
                o = self.base.clone()
                o.set_model_compute_dtype(torch.float16)
                o.add_object_patch("diffusion_model.transformer_blocks.0.img_mlp.forward", lambda *x, **y: 1 / 0)
                o.patch_model()
                seen.append(str(self.base.model.get_dtype_inference()))
            return super().stage(name, model, *a, **k)
    seen = []
    q0b_run.Q0b = Dirty
    rc, r, log = run(src)
    check("оставленный соседом fp16 снят перед этапом", rc == 0 and seen == ["torch.float16"], (seen, r["not_passed"]))

    class NoClean(Dirty):
        def clean(self):
            live = self.base.model
            if live.get_dtype_inference() != torch.float32:
                raise RuntimeError("грязная модель замечена")
    q0b_run.Q0b = NoClean
    rc, r, log = run(src)
    q0b_run.Q0b = q
    check("КОНТРОЛЬ: без снятия заплаток грязная модель видна", "грязная модель замечена" in str(r["stages"].get("V1")), r["stages"].get("V1"))
    os.environ["CMP50_QWEN_ATTN_FP32"] = "1"
    rc, r, log = run(src)
    check("переменная, оставшаяся в окружении, на «узел как есть» не влияет", rc == 0 and "CMP50_QWEN_ATTN_FP32" not in os.environ, r["not_passed"])
    for nm, obj, attr, val, gate in (
            ("fp16_accumulation", torch.backends.cuda.matmul, "allow_fp16_accumulation", True, "запрет.fp16_accumulation_выключен"),
            ("args.fast", tq.cargs, "fast", {"fp16_accumulation"}, "запрет.args.fast_пусто"),
            ("счёт в FP8", mm, "supports_fp8_compute", lambda *a, **k: True, "запрет.счёт_в_FP8_выключен")):
        old, n = getattr(obj, attr), len(COND_CALLS)
        setattr(obj, attr, val)
        try:
            assert getattr(obj, attr) == val, "подмена не подействовала"
            rc, r, log = run(src)
        finally:
            setattr(obj, attr, old)
        check("запрет «%s» включён -> FAIL без счёта" % nm, rc == 1 and gate in r["not_passed"] and not r["stages"]
              and len(COND_CALLS) == n, r["not_passed"][:1])
    rc, r, log = run("raise RuntimeError('сломанный узел')\n")
    check("узел не импортируется -> FAIL с причиной", rc == 1 and "без_исключений" in r["not_passed"], r["gates"]["без_исключений"]["info"])
    print("\nИТОГ: %d/%d" % (sum(ok), len(ok)), "PASS" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
