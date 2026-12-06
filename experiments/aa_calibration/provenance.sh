#!/usr/bin/env bash
set -eu
root=$1
cd "$(dirname "$0")/../.."
git rev-parse HEAD > "$root/engine_commit.txt"
git diff --binary HEAD -- python/sglang > "$root/engine.patch"
sha256sum experiments/aa_calibration/*.py experiments/aa_calibration/*.sh experiments/coupled_motivation/traces.py > "$root/script_hashes.txt"
nvidia-smi --query-gpu=index,uuid,name,driver_version,power.limit --format=csv > "$root/gpus.csv"
