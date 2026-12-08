# -*- coding: utf-8 -*-
"""Add one ERR entry to ~/.claude/ERROR_LOG.md and its lesson to EXTENDED_MEMORY.md (binary mode, atomic replace)."""
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
EL = "C:/Users/ONYX/.claude/ERROR_LOG.md"
EM = "C:/Users/ONYX/.claude/EXTENDED_MEMORY.md"

ENTRY = """### ERR-@@ID@@ · Проверка «загружен новый код» по свёрнутому кортежу констант: на Python 3.14 его нет — выкат S1.1 сам себя остановил · 2026-12-08
- **Категория:** инструменты
- **Серьёзность:** LOW
- **Контекст:** lmserver, пакет S1.1 программы PERF-PROGRAM-2026-12-08 (`cmp50_video.run_graph`, опрос 0,5 с), проверка `tve/wp/S1/check_cv_import.py` внутри `deploy_s11.sh`; ПК — Python 3.13.12, сервер — Python 3.14.4.
- **Симптом:** `IMPORT_CHECK_FAIL expected s11` на заведомо новом файле; выкат прерван `set -e` до замены (прод не тронут, md5 d68997e3 на месте), остался лишний каталог `/data/ep01/ops4k/rollback_20261208T174823Z` с копией старого файла.
- **Корневая причина:** проверка искала константу-кортеж `(0.5, 3.0, 6.0)` в `run_graph.__code__.co_consts`. CPython 3.13 сворачивает `a, b, c = 0.5, 3.0, 6.0` в один кортеж, 3.14 — нет (три отдельные константы). Локальная проба проверку прошла, потому что шла на другой версии интерпретатора.
- **Фикс:** признак нового кода — имена локальных переменных (`co_varnames`) плюс плоское множество float-констант (кортежи разворачиваются); прогнано на 3.13 и 3.14, отрицательный контроль (старый файл, проверяемый как новый) падает на обеих. Повторный выкат 17:49:05Z прошёл.
- **Урок / правило на будущее:** проверку «загружен именно новый код» строить на устойчивых признаках (имена переменных и функций, строковые маркеры), а не на форме байткода; проверочный скрипт прогонять той же версией интерпретатора, что на целевой машине, и печатать её версию в выводе проверки.
- **Как проверить, что не повторяется:** в выводе проверки есть версия python, совпадающая с серверной; `grep -n "co_consts" check_*.py` — нет сравнения с кортежем констант.
- **Повторов:** 0
- **Связи:** ERR-962 (своя проверка упала — сначала её предпосылка)

"""
LESSON = ("- Проверку «загружен именно новый код» строить на именах (`co_varnames`, маркеры в тексте), не на форме байткода "
          "(свёртка кортежа констант различается в Python 3.13 и 3.14); проверочный скрипт гонять той же версией python, "
          "что на целевой машине (ERR-@@ID@@).\n")

el = open(EL, "rb").read()
em = open(EM, "rb").read()
ids = [int(x) for x in re.findall(rb"^### ERR-(\d+)", el, flags=re.M)]
nid = str(max(ids) + 1)
entry = ENTRY.replace("@@ID@@", nid).encode("utf-8")
lesson = LESSON.replace("@@ID@@", nid).encode("utf-8")
pos = el.find(b"\n### ERR-")
if pos < 0:
    raise SystemExit("no ERR header found")
new_el = el[:pos + 1] + entry + el[pos + 1:]
hdr = "### 🚫 Уроки из разобранных ошибок — НИКОГДА не повторять\n".encode("utf-8")
hp = em.find(hdr)
if hp < 0 or em.count(hdr) != 1:
    raise SystemExit("lessons header not found exactly once")
new_em = em[:hp + len(hdr)] + lesson + em[hp + len(hdr):]
for p, data, old in ((EL, new_el, el), (EM, new_em, em)):
    if len(data) <= len(old):
        raise SystemExit("refuse: %s would not grow" % p)
for p, data in ((EL, new_el), (EM, new_em)):
    tmp = p + ".tmp_s1"
    open(tmp, "wb").write(data)
    os.replace(tmp, p)
el2 = open(EL, "rb").read()
dups = [k for k in set(re.findall(rb"^### ERR-(\d+)", el2, flags=re.M))
        if len(re.findall(rb"^### ERR-" + k + rb" ", el2, flags=re.M)) > 1]
print("ERR-%s written; ERROR_LOG %d -> %d bytes, CR %d -> %d; EXTENDED_MEMORY %d -> %d bytes; duplicate ids: %s" % (
    nid, len(el), len(el2), el.count(b"\r"), el2.count(b"\r"), len(em), len(open(EM, "rb").read()), dups))
