#!/bin/bash
date -u +%T
tail -n 60 /data/ep01/gpuwin/K1V1_20261208T191248Z.log 2>&1 | cut -c1-220
