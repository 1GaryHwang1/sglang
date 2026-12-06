#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
root="${1:-/home/hrx/sglang-trace-results/aa-calibration-$(date +%Y%m%d-%H%M%S)}"
mkdir "$root"
bash provenance.sh "$root"
python3 prepare.py "$root"
# Reproduce the successful B setup. AA_B_ORIGINAL=1 selects the unpatched build.
spf_flag=(--spf-backport)
if [[ ${AA_B_ORIGINAL:-0} == 1 ]]; then spf_flag=(); fi
python3 -u run.py "$root" A B "${spf_flag[@]}" >"$root/gpu0.log" 2>&1 &
first_gpu=$!
python3 -u run.py "$root" D >"$root/gpu1.log" 2>&1 &
second_gpu=$!
python3 close_boundary.py "$root/A" "$root/B" &
first_close=$!
python3 close_boundary.py "$root/D" &
second_close=$!
status=0
for job in "$first_gpu" "$second_gpu" "$first_close" "$second_close"; do
    wait "$job" || status=1
done
if ((status)); then exit "$status"; fi
python3 windows.py "$root"
python3 decisions.py "$root"
python3 report.py "$root"
