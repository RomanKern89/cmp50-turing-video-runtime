#!/bin/bash
# s2_fake_devc.sh N start|stop - stand-in for devcomfy.sh in s2_gate.sh S2_GATE_DRY=1: starts nothing, touches no GPU.
case "${2:-}" in
  start|stop) echo "$(date -u +%T) DRY devcomfy card ${1:-?} $2: ok (nothing started or stopped)"; exit 0 ;;
  *) echo "usage: s2_fake_devc.sh N start|stop" >&2; exit 2 ;;
esac
