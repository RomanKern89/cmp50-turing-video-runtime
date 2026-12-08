#!/bin/bash
head -3 /data/ep01/ops4k/S2/mockshort/pos.log
timeout 900 bash /data/ep01/ops4k/S2/s2_short_mock.sh
