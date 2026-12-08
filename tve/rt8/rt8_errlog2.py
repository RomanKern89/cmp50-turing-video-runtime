# -*- coding: utf-8 -*-
"""RT8: append 3 ERROR_LOG entries (IDs = max+1 at write time) and their lessons to EXTENDED_MEMORY (binary, atomic)."""
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
EL = os.path.expanduser("~/.claude/ERROR_LOG.md")
EM = os.path.expanduser("~/.claude/EXTENDED_MEMORY.md")
DATE = "2026-12-08"

ENTRIES = [
    ("Бенч блока ComfyUI вне ModelPatcher: буфер RoPE остался на CPU — лишняя HtoD-копия в каждом проходе",
     "логика", "LOW",
     "cmp50-studio RT8, `rt8_bench.py` phase_block, GPU-окно 2026-12-08 19:09Z (g0).",
     "ворота LOAD_block0/1 FAIL (`attn.rope.rope.freqs` не на cuda) и NO_HTOD FAIL: `Memcpy HtoD (Pageable)` 6,2 мс на проход (2 % времени блока).",
     "`RotaryEmbedding` регистрирует буфер `freqs` без device (model.py 188), конструктор блока с device=cuda его не переносит; "
     "в проде буферы переносит ModelPatcher (`named_buffers -> buf.to(device_to)`), а кэш таблицы RoPE на CPU копируется `.to(q.device)` каждый проход.",
     "время блока скорректировано на −6,2 мс; в бенче после load_state_dict все буферы переносятся на GPU, как в ModelPatcher.",
     "модуль ComfyUI, собранный для замера вне ModelPatcher, после загрузки весов проверять на «всё на cuda» (параметры И буферы) и "
     "переносить буферы явно; в профиле держать ворота «HtoD < 1 %».",
     "ворота LOAD_block* и NO_HTOD_block* в `rt8_bench.py` (FAIL при буфере на CPU — так их и поймали 19:09Z).",
     "ERR-143831"),
    ("Ворота «путь int8» по доле времени fp16-GEMM дали ложный FAIL: поворот Адамара квантователя принят за fp16-линейный слой",
     "логика", "LOW",
     "cmp50-studio RT8, `rt8_bench.py` ворота PATH_int8_block*, окно 2026-12-08 19:09Z.",
     "PATH_int8_block0/1 FAIL «fp16 10,2 мс при int8 153 мс» (порог 5 %).",
     "для K=12288 (mlp proj_out) слитый convrot-квантователь не помещается в shared memory Turing, ck берёт запасной путь "
     "`quantize_and_rotate_rowwise`: поворот — обычный fp16-GEMM (`turing_fp16_s1688gemm_..._nn`). Критерий по времени и имени категории этого не различал.",
     "критерий заменён на число запусков: int8-GEMM >= числа вызовов линейных слоёв, fp16-GEMM == числу вызовов с K=12288; "
     "на данных окна: 28/28 и 12/12 -> PASS, отрицательный контроль (+28 fp16) -> FAIL.",
     "ворота «какой путь работает» строить по числу запусков ядер, сверенному с ожидаемым числом вызовов, а не по доле времени "
     "категории; каждую категорию классификатора сверять с кодом выбора пути (здесь `_fused_convrot_ok`).",
     "повтор критерия на `win1/rt8_prof_block0.txt`: PASS; подмена числа fp16-запусков -> FAIL.",
     "ERR-143832"),
]


def main():
    el = open(EL, "rb").read()
    em = open(EM, "rb").read()
    el_cr0, em_cr0 = el.count(b"\r"), em.count(b"\r")
    nxt = max(int(x) for x in re.findall(rb"^### ERR-(\d+)", el, re.M)) + 1
    blocks, lessons = [], []
    for i, (title, cat, sev, ctx, sym, cause, fix, lesson, check, rel) in enumerate(ENTRIES):
        eid = "ERR-%d" % (nxt + i)
        txt = "\n".join([
            "### " + eid + " · " + title + " · " + DATE,
            "- **Категория:** " + cat,
            "- **Серьёзность:** " + sev,
            "- **Контекст:** " + ctx,
            "- **Симптом:** " + sym,
            "- **Корневая причина:** " + cause,
            "- **Фикс:** " + fix,
            "- **Урок / правило на будущее:** " + lesson,
            "- **Как проверить, что не повторяется:** " + check,
            "- **Повторов:** 0",
            "- **Связи:** " + (("[[" + rel + "]]") if rel else "—"),
            "", ""])
        blocks.append(txt)
        lessons.append("- " + eid + ": " + lesson + "\n")
    # insert newest-first right before the current first entry; newest = highest id first
    anchor = re.search(rb"^### ERR-\d+", el, re.M).start()
    new_el = el[:anchor] + "".join(reversed(blocks)).encode("utf-8") + el[anchor:]
    head = "### \U0001F6AB Уроки из разобранных ошибок — НИКОГДА не повторять\n".encode("utf-8")
    assert em.count(head) == 1, "lessons heading not unique"
    pos = em.index(head) + len(head)
    new_em = em[:pos] + "".join(reversed(lessons)).encode("utf-8") + em[pos:]
    assert len(new_el) > len(el) and len(new_em) > len(em)
    for p, data in ((EL, new_el), (EM, new_em)):
        tmp = p + ".tmp_rt8"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, p)
    el2, em2 = open(EL, "rb").read(), open(EM, "rb").read()
    print("ids", nxt, "..", nxt + len(ENTRIES) - 1)
    print("ERROR_LOG size", len(el), "->", len(el2), "CR", el_cr0, "->", el2.count(b"\r"))
    print("EXTENDED_MEMORY size", len(em), "->", len(em2), "CR", em_cr0, "->", em2.count(b"\r"))
    ids = re.findall(rb"^### ERR-(\d+)", el2, re.M)
    print("dup ids", sorted({x for x in ids if ids.count(x) > 1}))


if __name__ == "__main__":
    main()
