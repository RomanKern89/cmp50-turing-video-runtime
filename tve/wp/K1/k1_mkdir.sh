#!/bin/bash
# K1: own artifact dir on the server (ops4k is root-owned); nothing else is touched
set -e
mkdir -p /data/ep01/ops4k/K1
chown lmserver:lmserver /data/ep01/ops4k/K1
ls -ld /data/ep01/ops4k/K1
mkdir -p /home/lmserver/tve5
chown lmserver:lmserver /home/lmserver/tve5
ls -ld /home/lmserver/tve5
command -v python3 && python3 --version
echo MKDIR_DONE
