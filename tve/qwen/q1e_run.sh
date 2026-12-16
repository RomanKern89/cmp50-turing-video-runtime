#!/bin/bash
# Q1e: узел Cmp50QwenSafe v4 целиком (центрирование ключей + ядро GGUF + ветка LoRA). ОДНА карта CMP 50HX, ~4 минуты, предел 290 с.
# Запускает ведущий после studio-cards take.
#   GPU=0 bash q1e_run.sh        — пути DIT, VAE, LORA, EMBEDS по умолчанию те же, что в прогоне Q1d (иначе мерка V7 не годится)
#   CHECK=1 bash q1e_run.sh  — только проверка файлов и карты, без счёта. Эмбеддинги — готовые, от прогона Q0; если их нет, нужен TE.
# Ничего не останавливает, не ставит и не меняет: служб, профиль частот и дерево ComfyUI не трогает, пишет только в OUT.
# timeout шлёт TERM, сценарий печатает таблицу по уже посчитанному; через 15 с зависший процесс добивается.
# Код: 0 = Q1E_VERDICT PASS, 1 = FAIL (в том числе новые Xid), 2 = не запускалось (предпосылки), 124/137 = убит по времени.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
GPU=${GPU:-0}
COMFY=${COMFY:-/opt/ai/ComfyUI}
GGUF_NODE=${GGUF_NODE:-$COMFY/custom_nodes/ComfyUI-GGUF}
PY=${PY:-/data/ai-venv-cu130/bin/python}
CULIB=${CULIB:-/data/ai-venv-cu130/lib/python3.12/site-packages/nvidia/cu13/lib}
NODE=${NODE:-$HERE/qwen_safe.py}
MODELS=${MODELS:-/opt/ai/models_qwen}
DIT=${DIT-$MODELS/qwen-image-2512-Q5_K_M.gguf}; VAE=${VAE-$MODELS/qwen_image_vae.safetensors}; TE=${TE:-}
LORA=${LORA-$MODELS/Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors}
OUT=${OUT:-$HERE/run_$(date -u +%Y%m%dT%H%M%SZ)}
EMBEDS=${EMBEDS:-/home/lmserver/ny/q0/q0_embeds.pt}
BUDGET=${BUDGET:-280}; LIMIT=${LIMIT:-290}
MIN_FREE_MIB=${MIN_FREE_MIB:-19000}
CUBIN_MD5=b14c0d95288b61a9215c871e223cf368
BAD=0
unset CMP50_QWEN_ATTN_FP32 CMP50_QWEN_LINEAR_FP32 CMP50_QWEN_TEXT_FP32   # переключатели ставит только сам сценарий
unset CMP50_QWEN_ATTN_MODE CMP50_QWEN_ATTN_FP32_SIGMA CMP50_QWEN_SCALES CMP50_QWEN_LORA_BRANCH CMP50_QWEN_GGUF_KERNEL CMP50_QWEN_LORA_CACHE_MB CMP50_GGUF_CUBIN
bad() { echo "PRE FAIL: $*"; BAD=1; }
ok() { echo "PRE ok:   $*"; }

case "$LIMIT" in ''|*[!0-9]*) bad "LIMIT не число: $LIMIT" ;; *) { [ "$LIMIT" -ge 1 ] && [ "$LIMIT" -le 300 ]; } || bad "LIMIT $LIMIT вне 1..300 с" ;; esac
for v in DIT VAE LORA; do [ -s "${!v}" ] && ok "$v ${!v} ($(stat -Lc %s "${!v}") байт)" || bad "$v: нет файла '${!v}'"; done
if [ -s "$EMBEDS" ]; then ok "EMBEDS $EMBEDS"; elif [ -s "$TE" ]; then ok "TE $TE"; else bad "нет ни EMBEDS '$EMBEDS', ни TE '$TE'"; fi
ND=$(cd "$(dirname "$NODE")" 2>/dev/null && pwd)
for f in "$NODE" "$ND/qwen_weights.py" "$ND/gguf_dequant_sm75.cubin" "$HERE/q1e_run.py" "$HERE/q1d_run.py" "$HERE/q1c_run.py" "$HERE/q0b_run.py" "$COMFY/comfy/ldm/qwen_image/model.py" "$GGUF_NODE/ops.py" "$GGUF_NODE/dequant.py"; do
  [ -s "$f" ] && ok "$f" || bad "нет $f"
done
grep -q "def _weight_ext" "$NODE" 2>/dev/null && grep -q "^VERSION = 4" "$NODE" && ok "узел v4" || bad "$NODE — не узел v4 (собирается build_node.py)"
M=$(md5sum < "$ND/gguf_dequant_sm75.cubin" 2>/dev/null | cut -d' ' -f1)
[ "$M" = "$CUBIN_MD5" ] && ok "cubin $M" || echo "PRE WARN: cubin $M, а проверялся $CUBIN_MD5 (пересобран? ворота A сверят веса 36 слоёв со штатной распаковкой)"
[ -x "$PY" ] && ok "$PY" || bad "python не запускается: $PY"
if pgrep -x SRBMiner-MULTI >/dev/null; then bad "майнер работает (нужен studio-cards take)"; else ok "майнер выключен"; fi
FREE=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
case "$FREE" in
  ''|*[!0-9]*) bad "nvidia-smi не ответил по карте $GPU" ;;
  *) [ "$FREE" -ge "$MIN_FREE_MIB" ] && ok "карта $GPU: свободно $FREE МиБ" || bad "карта $GPU: свободно $FREE МиБ < $MIN_FREE_MIB (выгрузить модели ComfyUI: POST /free)" ;;
esac
mkdir -p "$OUT" || bad "не создать $OUT"
DF=$(df -Pm "$OUT" | awk 'NR==2{print $4}')
[ "${DF:-0}" -ge 100 ] && ok "место в OUT: $DF МиБ" || bad "место в OUT: ${DF:-?} МиБ < 100"
if [ "$BAD" != 0 ]; then rmdir "$OUT" 2>/dev/null; echo "Q1E_VERDICT NOT_RUN"; exit 2; fi
if [ "${CHECK:-0}" = 1 ]; then rmdir "$OUT" 2>/dev/null; echo "Q1E_CHECK OK"; exit 0; fi

xid() { local t; t=$(dmesg 2>/dev/null) || t=$(journalctl -k --no-pager 2>/dev/null); [ -n "$t" ] || { echo "n/a"; return; }; grep -c "NVRM: Xid" <<< "$t" || true; }
X0=$(xid)
[ "$X0" = "n/a" ] && echo "PRE WARN: журнал ядра не читается, новые Xid не проверить (нужен sudo или группа adm)"
{
  date -u +"START %FT%TZ"; cat /proc/loadavg
  nvidia-smi -i "$GPU" --query-gpu=name,driver_version,power.limit,clocks.max.sm,temperature.gpu --format=csv
  md5sum "$NODE" "$ND/qwen_weights.py" "$ND/gguf_dequant_sm75.cubin" "$HERE/q1e_run.py" "$HERE/q1d_run.py" "$HERE/q1c_run.py" "$HERE/q0b_run.py" "$GGUF_NODE/dequant.py" "$GGUF_NODE/ops.py"
} > "$OUT/env.txt" 2>&1
nvidia-smi -i "$GPU" --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,clocks.sm,temperature.gpu \
  --format=csv,noheader -l 2 > "$OUT/smi.csv" 2>/dev/null &
SMI=$!
trap 'kill "$SMI" 2>/dev/null' EXIT

ARGS=(--comfy "$COMFY" --gguf-node "$GGUF_NODE" --node "$NODE" --dit "$DIT" --vae "$VAE" --lora "$LORA" --embeds "$EMBEDS" --out "$OUT" --budget "$BUDGET")
[ -n "$TE" ] && ARGS+=(--te "$TE")
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" LD_LIBRARY_PATH="$CULIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
  timeout -k 15 "$LIMIT" "$PY" "$HERE/q1e_run.py" "${ARGS[@]}" "$@" > "$OUT/q1e.log" 2>&1 </dev/null
RC=$?
X1=$(xid)
date -u +"END %FT%TZ rc=$RC xid_before=$X0 xid_after=$X1" | tee -a "$OUT/env.txt"
grep -E "GATE|INFO|SKIP|ВСЕГО|ВНИМАНИЕ|^TABLE|Q1E_SKIPPED|Cmp50QwenSafe: " "$OUT/q1e.log" | cut -c1-600 || echo "журнал без строк ворот: $OUT/q1e.log"
if [ "$X1" != "$X0" ]; then echo "НОВЫЕ Xid: $X0 -> $X1"; [ "$RC" = 0 ] && RC=1; fi
echo "журнал: $OUT/q1e.log   результат: $OUT/result.json"
[ "$RC" = 0 ] && echo "Q1E_VERDICT PASS" || echo "Q1E_VERDICT FAIL (rc=$RC)"
exit "$RC"
