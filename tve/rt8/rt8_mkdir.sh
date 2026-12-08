#!/bin/bash
# RT8: create the package dir on the server (root-owned parent) and hand it to lmserver. No GPU use.
mkdir -p /data/ep01/ops4k/RT8 && chown lmserver:lmserver /data/ep01/ops4k/RT8
ls -ld /data/ep01/ops4k /data/ep01/ops4k/RT8
