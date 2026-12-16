# -*- coding: utf-8 -*-
"""Короткая проверка на карте (ПК, RTX 3070, секунды, < 1.5 ГиБ): вычитание среднего ключей с настоящим ядром внимания torch в fp16,
размеры Qwen-Image, с маской, батчем 2 и разным сдвигом как контролем; цена вычитания. ComfyUI и модель не нужны.
Запуск: PYTHONUTF8=1 python test_center_cuda.py
"""
import importlib.util
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402
import q1c_run as rc1  # noqa: E402

spec = importlib.util.spec_from_file_location("qwen_safe", os.path.join(HERE, "qwen_safe.py"))
qs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qs)
OK = []
NT = 65


def check(name, cond, info=""):
    OK.append(bool(cond))
    print("%s  %s   %s" % ("PASS" if cond else "FAIL", name, str(info)[:400]), flush=True)


def att(q, k, v, mask):
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask).float()


def main():
    if not torch.cuda.is_available():
        print("карты нет")
        return 2
    print("torch", torch.__version__, torch.cuda.get_device_name(0))
    for b, h, n, masked in ((1, 24, 6097, False), (1, 24, 6097, True), (2, 12, 6097, True), (2, 8, 8192, False)):
        g = torch.Generator("cuda").manual_seed(5)
        R = lambda *s: torch.randn(*s, generator=g, device="cuda")  # noqa: E731
        q, v = R(b, h, n, 128) * 60, R(b, h, n, 128) * 3 + 5
        k = R(b, h, n, 128) * 0.02 + R(b, h, 1, 128) * 60            # общая часть своя у каждой головы и примера
        m = None
        if masked:                                                  # как в узле: добавка к логитам, скрытый хвост текста
            m = torch.zeros(b, 1, 1, n, device="cuda")
            m[:, :, :, 20:NT] = torch.finfo(torch.float16).min
            m[-1, :, :, 9:NT] = torch.finfo(torch.float16).min
        mh = None if m is None else m.half()
        ref = att(q, k, v, m)
        sv = qs._scale_for(qs._absmax(v), 0)
        qh, vh = q.half(), (v / sv).half()
        e0 = rc1.rel(att(qh, k.half(), vh, mh) * sv, ref)
        e1 = rc1.rel(att(qh, qs._center_keys(k).half(), vh, mh) * sv, ref)
        bad = k.clone()
        bad[:, :, :NT] -= k[:, :, :NT].mean(2, True)
        bad[:, :, NT:] -= k[:, :, NT:].mean(2, True) * 0.99
        ex = rc1.rel(att(qh, bad.half(), vh, mh) * sv, ref)
        check("батч %d, головы %d, ключей %d, маска %s: ошибка падает хотя бы вчетверо, разный сдвиг портит" % (b, h, n, masked),
              e1 < 0.25 * e0 and ex > 10 * e1, "без %.2e, со средним %.2e, разный сдвиг %.2e" % (e0, e1, ex))
        if masked:
            check("маска действует (без неё ответ другой)", rc1.rel(att(q, k, v, None), ref) > 1e-4, "%.1e" % rc1.rel(att(q, k, v, None), ref))
        if (b, h) == (1, 24) and not masked:
            def clock(fn):
                fn()
                torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(10):
                    fn()
                torch.cuda.synchronize()
                return (time.perf_counter() - t) * 100
            a, c, d = (clock(f) for f in (lambda: k.half(), lambda: qs._center_keys(k).half(), lambda: torch.stack([qs._absmax(t) for t in (qh, qh)]).max()))
            print("       на блок: округление %.2f мс, с вычитанием %.2f мс, проверка операндов %.2f мс -> на проход из 60 блоков +%.0f мс" % (a, c, d, 60 * (c - a + d)))
        del q, k, v, qh, vh, ref, bad, m, mh
    print("пик памяти %.2f ГиБ" % (torch.cuda.max_memory_allocated() / rc1.GIB))
    print("ИТОГ: %d/%d" % (sum(OK), len(OK)), "PASS" if all(OK) else "FAIL")
    return 0 if all(OK) else 1


if __name__ == "__main__":
    with torch.inference_mode():
        sys.exit(main())
