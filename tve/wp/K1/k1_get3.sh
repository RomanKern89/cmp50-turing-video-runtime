#!/bin/bash
cat /data/ep01/ops4k/K1/gate_dry_20261208T190141Z/v1.log | grep -v "^WARNING" | tail -12
