#!/bin/bash
P=$(command -v studio-cards); echo "path=$P"; [ -n "$P" ] && head -60 "$P"
