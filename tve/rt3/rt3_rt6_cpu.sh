#!/bin/bash
# RT3 over the RT6 prod vae.py (2026-12-09): CPU re-check, light (one test at a time, 4 threads, nice 19). Root.
# 1 test_post_cpu (ref option); 2 patch the CURRENT prod vae.py + check; 3 test_vae_nodes_cpu (threaded stager under
# inference_mode, bit-exact vs stock); 4 test_blend_cpu: mutant block MUST FAIL with the gate message, fix thread+infer
# and sync MUST PASS. Last line: RT3_RT6_CPU PASS|FAIL.
set -u
R=/data/ep01/ops4k/RT3
T=$R/tests
RUN="bash $T/rt3_cpu_run.sh"
VP=/opt/ai/ComfyUI/comfy/ldm/seedvr/vae.py
FAIL=""
cd $T || exit 2
last_log() { ls -t $R/logs/"$1"_*.log | head -n 1; }
res() { grep -E '^RESULT' "$1" | tail -n 1; }
echo "== 0 prod vae.py $(md5sum $VP | cut -c1-8) (RT6 expected f366b4ba), dev vae.py $(md5sum /opt/ai/ComfyUI-dev/comfy/ldm/seedvr/vae.py | cut -c1-8)"
echo "== 1 test_post_cpu"
$RUN test_post_cpu.py > /dev/null
L=$(last_log test_post_cpu); echo "$L: $(res "$L")"; grep -E '^(PASS|FAIL)' "$L" | cut -c1-220
grep -qE '^RESULT PASS' "$L" || FAIL="$FAIL post"
echo "== 2 patch the current prod vae.py"
python3 -B $R/code/rt3_patch.py --in $VP --out $T/vae_prod_rt3.py --block $R/code/rt3_blend_block.py | cut -c1-250 || FAIL="$FAIL patch"
python3 -B $R/code/rt3_patch.py --check $T/vae_prod_rt3.py | cut -c1-200 || FAIL="$FAIL patch_check"
python3 -B $T/mk_mutant_noim.py $R/code/rt3_blend_block.py $T/block_mutant_noim.py > /dev/null || FAIL="$FAIL mutant_block"
echo "== 3 nodes over RT6 vae.py (must PASS)"
$RUN test_vae_nodes_cpu.py /opt/ai/ComfyUI $R/code $T/vae_prod_rt3.py > /dev/null
L=$(last_log test_vae_nodes_cpu); echo "$L: $(res "$L")"; grep -E '^(PASS|FAIL)|^inference' "$L" | cut -c1-200
grep -qE '^RESULT PASS' "$L" || FAIL="$FAIL nodes"
echo "== 4a blend vs RT6 vae.py, threaded stager + inference_mode, MUTANT block (must FAIL with the gate message)"
CMP50_RT3_CPU_STAGER=thread $RUN test_blend_cpu.py $T/block_mutant_noim.py $VP --quick --infer > /dev/null
L=$(last_log test_blend_cpu); N=$(grep -c 'Inplace update to inference tensor outside InferenceMode' "$L")
echo "$L: $(res "$L") | gate message x$N"
if ! grep -qE '^RESULT PASS' "$L" && [ "$N" -ge 1 ]; then echo "PASS negative control: mutant block failed"; else
  echo "FAIL negative control: mutant block not detected"; FAIL="$FAIL neg_blend"; fi
echo "== 4b blend vs RT6 vae.py, threaded stager + inference_mode, FIX (must PASS)"
CMP50_RT3_CPU_STAGER=thread $RUN test_blend_cpu.py $R/code/rt3_blend_block.py $VP --infer > /dev/null
L=$(last_log test_blend_cpu); echo "$L: $(res "$L") | $(grep -E '^mode' "$L") | PASS lines $(grep -c '^PASS' "$L")"
grep -qE '^RESULT PASS' "$L" || FAIL="$FAIL blend_thread_infer"
echo "== 4c blend vs RT6 vae.py, sync stager, no inference_mode (must PASS)"
$RUN test_blend_cpu.py $R/code/rt3_blend_block.py $VP > /dev/null
L=$(last_log test_blend_cpu); echo "$L: $(res "$L") | $(grep -E '^mode' "$L") | PASS lines $(grep -c '^PASS' "$L")"
grep -qE '^RESULT PASS' "$L" || FAIL="$FAIL blend_sync"
md5sum $T/vae_prod_rt3.py | cut -c1-8
chown -R lmserver:lmserver $R/logs $T 2>/dev/null
if [ -z "$FAIL" ]; then echo "RT3_RT6_CPU PASS"; else echo "RT3_RT6_CPU FAIL:$FAIL"; fi
