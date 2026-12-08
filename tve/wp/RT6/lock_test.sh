#!/bin/bash
# RT6: test of the md5 lock of rt6_gate.sh WITHOUT the GPU part (python line replaced by echo): positive + negative.
G=/home/lmserver/rt6/rt6_gate.sh
sed 's#^  /data/ai-venv-cu130/bin/python .*#  echo PYTHON_WOULD_RUN "$@"#' $G > /dev/shm/rt6_lt_pos.sh
grep -c PYTHON_WOULD_RUN /dev/shm/rt6_lt_pos.sh
sed 's#^ad8872e94ce0f295b83bdaaf83b0e618#ad8872e94ce0f295b83bdaaf83b0e619#' /dev/shm/rt6_lt_pos.sh > /dev/shm/rt6_lt_neg.sh
echo "== positive"; bash /dev/shm/rt6_lt_pos.sh kernel; echo "rc=$?"
echo "== negative (one md5 altered)"; bash /dev/shm/rt6_lt_neg.sh kernel; echo "rc=$?"
rm -f /dev/shm/rt6_lt_pos.sh /dev/shm/rt6_lt_neg.sh; ls /dev/shm | grep -c rt6_lock
md5sum $G
