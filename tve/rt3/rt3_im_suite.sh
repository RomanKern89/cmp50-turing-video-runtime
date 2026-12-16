#!/bin/bash
# RT3 inference-mode suite (after the 20:25Z gate failure). Run as root via lm.py scmd. CPU only.
# 1 im_semantics on the server torch; 2 patched prod vae.py + two mutants (block and vae without the inference-mode
# propagation); 3 test_vae_nodes_cpu: mutant MUST FAIL with the gate message, fix MUST PASS; 4 test_blend_cpu with the
# threaded CPU stager under inference_mode: mutant block MUST FAIL, fixed block MUST PASS; plus the sync stager outside
# inference_mode (the earlier mode) MUST PASS. Last line: RT3_IM_SUITE PASS|FAIL.
set -u
R=/data/ep01/ops4k/RT3
T=$R/tests
PY=/data/ai-venv-cu130/bin/python
RUN="bash $T/rt3_cpu_run.sh"
FAIL=""
cd $T || exit 2
last_log() { ls -t $R/logs/"$1"_*.log | head -n 1; }
res() { grep -E '^RESULT' "$1" | tail -n 1; }
echo "== 1 im_semantics"
CUDA_VISIBLE_DEVICES= nice -n 19 $PY -B $T/im_semantics.py || FAIL="$FAIL semantics"
echo "== 2 patch + mutants"
python3 -B $R/code/rt3_patch.py --in /opt/ai/ComfyUI/comfy/ldm/seedvr/vae.py --out $T/vae_prod_rt3.py --block $R/code/rt3_blend_block.py || FAIL="$FAIL patch"
python3 -B $R/code/rt3_patch.py --check $T/vae_prod_rt3.py || FAIL="$FAIL patch_check"
python3 -B $T/mk_mutant_noim.py $T/vae_prod_rt3.py $T/vae_prod_rt3_mutant_noim.py || FAIL="$FAIL mutant_vae"
python3 -B $T/mk_mutant_noim.py $R/code/rt3_blend_block.py $T/block_mutant_noim.py || FAIL="$FAIL mutant_block"
md5sum $T/vae_prod_rt3.py $T/vae_prod_rt3_mutant_noim.py $T/block_mutant_noim.py $R/code/rt3_blend_block.py
echo "== 3a nodes, MUTANT (must FAIL with the gate message)"
$RUN test_vae_nodes_cpu.py /opt/ai/ComfyUI $R/code $T/vae_prod_rt3_mutant_noim.py > /dev/null
L=$(last_log test_vae_nodes_cpu); N=$(grep -c 'Inplace update to inference tensor outside InferenceMode' "$L")
echo "$L: $(res "$L") | gate message x$N"
grep -qE '^RESULT FAIL' "$L" && [ "$N" -ge 1 ] && echo "PASS negative control: mutant nodes run failed with the gate message" \
  || { echo "FAIL negative control: mutant not detected"; FAIL="$FAIL neg_nodes"; }
echo "== 3b nodes, FIX (must PASS)"
$RUN test_vae_nodes_cpu.py /opt/ai/ComfyUI $R/code $T/vae_prod_rt3.py > /dev/null
L=$(last_log test_vae_nodes_cpu); echo "$L: $(res "$L")"; grep -E '^(PASS|FAIL)|^inference' "$L" | cut -c1-200
grep -qE '^RESULT PASS' "$L" || FAIL="$FAIL nodes"
echo "== 4a blend, threaded CPU stager + inference_mode, MUTANT block (must FAIL with the gate message)"
CMP50_RT3_CPU_STAGER=thread $RUN test_blend_cpu.py $T/block_mutant_noim.py /opt/ai/ComfyUI/comfy/ldm/seedvr/vae.py --quick --infer > /dev/null
L=$(last_log test_blend_cpu); N=$(grep -c 'Inplace update to inference tensor outside InferenceMode' "$L")
echo "$L: $(res "$L") | gate message x$N | $(grep -E '^mode' "$L")"
if ! grep -qE '^RESULT PASS' "$L" && [ "$N" -ge 1 ]; then
  echo "PASS negative control: mutant block failed with the gate message"
else
  echo "FAIL negative control: mutant block not detected"; FAIL="$FAIL neg_blend"
fi
echo "== 4b blend, threaded CPU stager + inference_mode, FIX (must PASS)"
CMP50_RT3_CPU_STAGER=thread $RUN test_blend_cpu.py $R/code/rt3_blend_block.py /opt/ai/ComfyUI/comfy/ldm/seedvr/vae.py --infer > /dev/null
L=$(last_log test_blend_cpu); echo "$L: $(res "$L") | $(grep -E '^mode' "$L") | PASS lines $(grep -c '^PASS' "$L")"
grep -qE '^RESULT PASS' "$L" || FAIL="$FAIL blend_thread_infer"
echo "== 4c blend, sync CPU stager, no inference_mode (the earlier mode, must PASS)"
$RUN test_blend_cpu.py $R/code/rt3_blend_block.py /opt/ai/ComfyUI/comfy/ldm/seedvr/vae.py > /dev/null
L=$(last_log test_blend_cpu); echo "$L: $(res "$L") | $(grep -E '^mode' "$L") | PASS lines $(grep -c '^PASS' "$L")"
grep -qE '^RESULT PASS' "$L" || FAIL="$FAIL blend_sync"
chown -R lmserver:lmserver $R/logs $T 2>/dev/null
if [ -z "$FAIL" ]; then echo "RT3_IM_SUITE PASS"; else echo "RT3_IM_SUITE FAIL:$FAIL"; fi
