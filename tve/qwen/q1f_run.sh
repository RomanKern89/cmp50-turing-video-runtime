#!/bin/bash
# Q1f: слитные поэлементные ядра узла Cmp50QwenSafe против узла v4. ОДНА карта CMP 50HX, ~4,5 минуты в первый раз (с готовым эталоном REF ~2,5), предел 300 с.
# Запускает ведущий после studio-cards take.
#   GPU=0 bash q1f_run.sh        — пути DIT, VAE, LORA, EMBEDS по умолчанию те же, что в прогоне Q1d (иначе мерка V7 не годится)
#   REF=/путь/ref_calls.pt   — эталон fp32: читается, если совпали md5 весов, LoRA, эмбеддингов и сид, иначе считается и записывается
#   CHECK=1 bash q1f_run.sh  — только проверка файлов и карты, без счёта. Эмбеддинги — готовые, от прогона Q0; если их нет, нужен TE.
# Ничего не останавливает, не ставит и не меняет: служб, профиль частот и дерево ComfyUI не трогает, пишет только в OUT и REF.
# timeout шлёт TERM, сценарий печатает таблицу по уже посчитанному; через 15 с зависший процесс добивается.
# Код: 0 = Q1F_VERDICT PASS, 1 = FAIL (в том числе новые Xid), 2 = не запускалось (предпосылки), 124/137 = убит по времени.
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
REF=${REF-$HERE/ref_calls.pt}
BUDGET=${BUDGET:-290}; LIMIT=${LIMIT:-300}
MIN_FREE_MIB=${MIN_FREE_MIB:-19000}
CUBIN_MD5=b14c0d95288b61a9215c871e223cf368
BAD=0
unset CMP50_QWEN_ATTN_FP32 CMP50_QWEN_LINEAR_FP32 CMP50_QWEN_TEXT_FP32   # переключатели ставит только сам сценарий
unset CMP50_QWEN_ATTN_MODE CMP50_QWEN_ATTN_FP32_SIGMA CMP50_QWEN_SCALES CMP50_QWEN_LORA_BRANCH CMP50_QWEN_GGUF_KERNEL CMP50_QWEN_LORA_CACHE_MB CMP50_GGUF_CUBIN CMP50_QWEN_FUSED CMP50_ELEM_CUBIN
bad() { echo "PRE FAIL: $*"; BAD=1; }
ok() { echo "PRE ok:   $*"; }

case "$LIMIT" in ''|*[!0-9]*) bad "LIMIT не число: $LIMIT" ;; *) { [ "$LIMIT" -ge 1 ] && [ "$LIMIT" -le 300 ]; } || bad "LIMIT $LIMIT вне 1..300 с" ;; esac
for v in DIT VAE LORA; do [ -s "${!v}" ] && ok "$v ${!v} ($(stat -Lc %s "${!v}") байт)" || bad "$v: нет файла '${!v}'"; done
if [ -s "$EMBEDS" ]; then ok "EMBEDS $EMBEDS"; elif [ -s "$TE" ]; then ok "TE $TE"; else bad "нет ни EMBEDS '$EMBEDS', ни TE '$TE'"; fi
ND=$(cd "$(dirname "$NODE")" 2>/dev/null && pwd)
for f in "$NODE" "$ND/qwen_weights.py" "$ND/gguf_dequant_sm75.cubin" "$ND/qwen_elem.py" "$ND/qwen_elem_sm75.cubin" "$HERE/qwen_safe_v4.py" "$HERE/q1f_run.py" "$HERE/q1e_run.py" "$HERE/q1d_run.py" "$HERE/q1c_run.py" "$HERE/q0b_run.py" "$COMFY/comfy/ldm/qwen_image/model.py" "$GGUF_NODE/ops.py" "$GGUF_NODE/dequant.py"; do
  [ -s "$f" ] && ok "$f" || bad "нет $f"
done
grep -q "def _weight_ext" "$NODE" 2>/dev/null && grep -q "def _fused" "$NODE" && ok "узел Q1f" || bad "$NODE — не узел Q1f (собирается build_node.py)"
V4=$(md5sum < "$HERE/qwen_safe_v4.py" 2>/dev/null | cut -d" " -f1)
[ "$V4" = 9757a75d185a6249d3d4e7f87db9e7de ] && ok "узел v4 $V4" || bad "qwen_safe_v4.py — не принятый узел v4: $V4"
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
if [ "$BAD" != 0 ]; then rmdir "$OUT" 2>/dev/null; echo "Q1F_VERDICT NOT_RUN"; exit 2; fi
if [ "${CHECK:-0}" = 1 ]; then rmdir "$OUT" 2>/dev/null; echo "Q1F_CHECK OK"; exit 0; fi

xid() { local t; t=$(dmesg 2>/dev/null) || t=$(journalctl -k --no-pager 2>/dev/null); [ -n "$t" ] || { echo "n/a"; return; }; grep -c "NVRM: Xid" <<< "$t" || true; }
X0=$(xid)
[ "$X0" = "n/a" ] && echo "PRE WARN: журнал ядра не читается, новые Xid не проверить (нужен sudo или группа adm)"
{
  date -u +"START %FT%TZ"; cat /proc/loadavg
  nvidia-smi -i "$GPU" --query-gpu=name,driver_version,power.limit,clocks.max.sm,temperature.gpu --format=csv
  md5sum "$NODE" "$ND/qwen_weights.py" "$ND/gguf_dequant_sm75.cubin" "$ND/qwen_elem.py" "$ND/qwen_elem_sm75.cubin" "$HERE/qwen_safe_v4.py" "$HERE/q1f_run.py" "$HERE/q1e_run.py" "$HERE/q1d_run.py" "$HERE/q1c_run.py" "$HERE/q0b_run.py" "$GGUF_NODE/dequant.py" "$GGUF_NODE/ops.py"
} > "$OUT/env.txt" 2>&1
nvidia-smi -i "$GPU" --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,clocks.sm,temperature.gpu \
  --format=csv,noheader -l 2 > "$OUT/smi.csv" 2>/dev/null &
SMI=$!
trap 'kill "$SMI" 2>/dev/null' EXIT

ARGS=(--comfy "$COMFY" --gguf-node "$GGUF_NODE" --node "$NODE" --dit "$DIT" --vae "$VAE" --lora "$LORA" --embeds "$EMBEDS" --out "$OUT" --budget "$BUDGET" --ref "$REF")
[ -n "$TE" ] && ARGS+=(--te "$TE")
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" LD_LIBRARY_PATH="$CULIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
  timeout -k 15 "$LIMIT" "$PY" "$HERE/q1f_run.py" "${ARGS[@]}" "$@" > "$OUT/q1f.log" 2>&1 </dev/null
RC=$?
X1=$(xid)
date -u +"END %FT%TZ rc=$RC xid_before=$X0 xid_after=$X1" | tee -a "$OUT/env.txt"
grep -E "GATE|INFO|SKIP|ВСЕГО|ВНИМАНИЕ|^TABLE|Q1F_SPEED|Q1F_SKIPPED|Cmp50QwenSafe: " "$OUT/q1f.log" | cut -c1-600 || echo "журнал без строк ворот: $OUT/q1f.log"
if [ "$X1" != "$X0" ]; then echo "НОВЫЕ Xid: $X0 -> $X1"; [ "$RC" = 0 ] && RC=1; fi
echo "журнал: $OUT/q1f.log   результат: $OUT/result.json"
[ "$RC" = 0 ] && echo "Q1F_VERDICT PASS" || echo "Q1F_VERDICT FAIL (rc=$RC)"
exit "$RC"
