# Coupled scheduling headroom experiment

Use the host Python standard library to generate traces, control Docker and score completed runs. The exact-token SSE client runs inside the same container as the server. It sends the trace RID and exercises native request parameters for separate output lengths and budgets. Mount this checkout and the model read-only. The driver assigns A/B to GPU 0 and C/D to GPU 1. Each trial starts and removes its own service container. Host ports 31680 and 31681 correspond to those GPUs.

## Reproduce the frozen workload

From this directory, create a new output directory and generate the four streams used in the sweep. A version 2 uses 6 s bursts, C version 2 adjusts the sustained arrival rate. The fixed seeds reproduce exact token IDs.

```sh
export PYTHONDONTWRITEBYTECODE=1
ROOT="/home/hrx/sglang-trace-results/coupled-motivation-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$ROOT"
python3 traces.py "$ROOT/traces" A --version 2 --rate 2.4
python3 traces.py "$ROOT/traces" B
python3 traces.py "$ROOT/traces" C --version 2 --rate 2.3
python3 traces.py "$ROOT/traces" D
```

Run fresh FCFS calibration services. Operations on different GPUs can run in parallel. Use the image and model paths in `run.py`. In the current checkout mixed chunk defaults off and is enabled explicitly for all default-arm comparisons.

```sh
python3 run.py "$ROOT" B-v1.jsonl calibration/B-131072-v1 --kv 131072
python3 run.py "$ROOT" C-v2.jsonl calibration/C-131072-v2 --kv 131072
python3 run.py "$ROOT" A-v2.jsonl calibration/A-65536-v2
python3 run.py "$ROOT" B-v1.jsonl calibration/B-65536-v1-final
python3 run.py "$ROOT" C-v2.jsonl calibration/C-65536-v2
python3 run.py "$ROOT" D-v1.jsonl calibration/D-65536-v1
python3 freeze.py "$ROOT" A-65536-v2 B-65536-v1-final C-65536-v2 D-65536-v1
python3 sweep.py "$ROOT"
python3 report.py "$ROOT"
```

`freeze.py` verifies the calibration gates, SHA-256 and GPU assignment. `sweep.py` first runs the five policies and six nondefault configurations per regime, then reuses or executes each local winner on all four regimes. It repeats the local default, policy-only and coupled finalists on the assigned GPU. Selection uses the predeclared scan, preserving repetitions as independent checks. The reported Oracle describes the searched set. `report.py` reads validated measurements, writes the Markdown report in this directory, and writes the complete CSV and machine-readable summary under the output root.

Each run contains the exact CLI, resolved server configuration, byte-identical trace digest, request-by-request timestamps, dispatch lag, all streamed token timestamps, cache tokens, Prometheus/load snapshots and the server log. Completed calibration baselines are reused with the same KV pool, trace and GPU. Metrics use the first 180 seconds for engine averages and J₂/J₃ right censoring, and run to the last completed response for full latency and throughput. A control-plane human or external router could use these offline measurements; the experiment itself runs no online agent or policy switch.

Run the 1.32 req/s C comparison and rebuild the report after the main sweep:

```sh
python3 near_capacity.py "$ROOT"
python3 report.py "$ROOT"
```

The C comparison uses the same GPU and KV capacity, with its measurements under `C-near-capacity/`. The Pareto table uses the four original frozen arrival streams. It applies 60 ms and 120 ms P99 ITL caps together with the existing throughput floor.

The sweep records native KV allocation failures as infeasible and preserves the first error and all partial responses. It excludes these arms from the Oracle. Other failures stop the affected worker for inspection. After choosing winners it also tests three one-knob D interventions against the same small-chunk FCFS configuration. These quantify prefill budget, running cap, and mixed chunk individually. The report includes both selection measurements and fresh confirmation measurements.
