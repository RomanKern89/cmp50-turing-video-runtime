import os, re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
P = os.path.expanduser("~/.claude/ERROR_LOG.md")
X = os.path.expanduser("~/.claude/EXTENDED_MEMORY.md")
b = open(P, "rb").read()
cr0 = b.count(b"\r")
s = b.decode("utf-8")
nid = max(int(x) for x in re.findall(r"^### ERR-(\d+)", s, re.M)) + 1
e = """### ERR-@@A@@ · Скрипт ворот перезаписан на месте, пока bash его исполнял: «syntax error» в окне GPU · 2026-12-08
- **Категория:** инструменты
- **Серьёзность:** HIGH
- **Контекст:** G:/PearlCoin cmp50-studio, пакет S2, /data/ep01/ops4k/S2/s2_gate.sh на lmserver; окно gpuwin S2 g1 19:31:58Z.
- **Симптом:** окно упало через 15 с: `s2_gate.sh: line 208: syntax error near unexpected token ')'` — `o ComfyUI, no GPU)"'`.
  G_PRE/G_INSTALL PASS, dev поднялся, дальше обрыв; trap вернул дерево dev (G_RESTORE PASS). bash -n того же файла — OK.
- **Корневая причина:** bash читает скрипт по ходу исполнения, по смещению в файле. Окно стартовало в 19:34:24 со старой
  версией (meta.json без поля mode), а я в эти секунды залил новую версию через `lm.py put` (SFTP пишет В ТОТ ЖЕ inode,
  усечением). bash дочитал команды с прежнего смещения уже из нового файла — посреди строки 208 → синтаксическая ошибка.
  Мок-тесты и preflight bash-код ворот целиком не исполняли, а bash -n проверял уже новый, целый файл — дефект не ловился.
- **Фикс:** s2_gate.sh первым делом копирует себя в run/ и делает exec копии (S2_GATE_SNAP); заливка скриптов на сервер —
  только в X.new + `mv -f` (новый inode); режим S2_GATE_DRY=1 (фейковые devcomfy/sr4k, настоящий вердикт) прогоняет весь
  скрипт до последней строки без GPU; s2_dry_all.sh проверяет: bash -n + отриц. контроль, DRY short PASS, DRY full до
  последней строки, перезапись копии через 3 с после старта: со снимком доходит до конца, без снимка — syntax error.
- **Урок / правило на будущее:** (1) скрипт, который может исполняться (окно, юнит, cron, фон), НЕ перезаписывать на месте:
  заливка во временный файл + `mv -f`; (2) длинный bash-скрипт сам исполняется из своей копии (cp "$0" + exec) или целиком
  обёрнут в функцию main, вызываемую последней строкой; (3) перед отдачей команды окна — сухой прогон ВСЕГО скрипта до
  последней строки (фейки для GPU-частей), а не только bash -n и моки отдельных частей; (4) не менять файлы, пока
  руководитель может запустить окно по прежней команде, — сначала сказать «команда отозвана».
- **Как проверить, что не повторяется:** `grep -n 'S2_GATE_SNAP\\|exec env' s2_gate.sh` → есть; в командах заливки нет
  `put <скрипт> <тот же путь>` без `.new`; s2_dry_all.sh → `S2_DRY_ALL PASS` (включая SNAP_NEG).
- **Повторов:** 0
- **Связи:** ERR-316, ERR-962 (своя проверка не исполняла проверяемый код), ERR-143704

"""
e = e.replace("@@A@@", str(nid))
nl = "\r\n" if cr0 > s.count("\n") // 2 else "\n"
e = e.replace("\n", nl)
i = s.find("### ERR-")
if i < 0:
    sys.exit("no entries")
s2 = s[:i] + e + s[i:]
assert s2.count("### ERR-%d " % nid) == 1
nb = s2.encode("utf-8")
assert nb.count(b"\r") == cr0 + (e.count("\r") if nl == "\r\n" else 0)
xb = open(X, "rb").read()
xs = xb.decode("utf-8")
k = xs.find("- ERR-143835:")
assert k >= 0
ln = xs.find("\n", k) + 1
les = ("- ERR-%d: исполняемый скрипт (окно GPU, юнит, фон) не перезаписывать на месте — заливка в .new + mv -f; длинный bash "
       "сам исполняется из копии (cp \"$0\"; exec); перед командой окна — сухой прогон всего скрипта до последней строки.\n" % nid)
xs2 = xs[:ln] + les + xs[ln:]
xnb = xs2.encode("utf-8")
for path, data in ((P, nb), (X, xnb)):
    tmp = path + ".tmp"
    open(tmp, "wb").write(data)
    os.replace(tmp, path)
heads = re.findall(r"^### ERR-(\d+)", s2, re.M)
dups = sorted(set(x for x in heads if heads.count(x) > 1))
print("added ERR-%d; ERROR_LOG %d -> %d, CR %d -> %d; EXTENDED_MEMORY %d -> %d; dups %s" % (
    nid, len(b), len(nb), cr0, nb.count(b"\r"), len(xb), len(xnb), dups[:5]))
