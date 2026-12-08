#!/bin/bash
# wait (server side, <= 600 s) until the CPU suite log has its final rc line, then print the summary
for i in $(seq 1 120); do grep -q '^rc=' /data/ep01/ops4k/S2/cpu2.log 2>/dev/null && break; sleep 5; done
grep -E '^start|^md5|FAIL|^S2_CPU2|^rc=' /data/ep01/ops4k/S2/cpu2.log | cut -c1-300
