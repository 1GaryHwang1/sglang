"""Build a TTFT workload with fixed request mixtures and three arrival rates."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

from build_regime_shift_trace import token_pool


MIX = {"cold-short": 13, "cold-long": 2, "shared-long": 4, "shared-short": 1}


def build(model_path, output_dir, reference_rps, phase_seconds=120, seed=42,
          calibration_requests=0):
    pool, tokenizer_hash = token_pool(model_path)
    rng = random.Random(seed)
    if calibration_requests:
        counts = [calibration_requests]
        names, rates = ["calibration"], [None]
    else:
        names = ["low", "medium", "high"]
        rates = [reference_rps * factor for factor in (0.5, 0.9, 1.25)]
        counts = [max(20, round(rate * phase_seconds / 20) * 20) for rate in rates]
    if any(count % 20 for count in counts):
        raise ValueError("Request counts must be multiples of 20")
    prefix_tokens, prefix_groups = 8192, 8
    markers = iter(rng.sample(pool, sum(counts) + prefix_groups))
    prefixes = [[next(markers), *rng.choices(pool, k=prefix_tokens - 1)]
                for _ in range(prefix_groups)]
    output_dir.mkdir(parents=True, exist_ok=False)
    trace_path = output_dir / "trace.jsonl"
    trace_hash = hashlib.sha256()
    phases = []
    index = 0
    with trace_path.open("wb") as output:
        for phase_index, (name, count, target_rate) in enumerate(zip(names, counts, rates)):
            kinds = [kind for kind, weight in MIX.items() for _ in range(weight * count // 20)]
            rng.shuffle(kinds)
            # Conditional Poisson arrivals: no periodic empty interval provided
            # deliberately for the long requests to catch up.
            arrival_rng = random.Random(seed + 1000 + phase_index)
            times = sorted(arrival_rng.random() * phase_seconds for _ in range(count))
            times[0] = 0
            start = phase_index * phase_seconds
            lengths, outputs = [], []
            for kind, elapsed in zip(kinds, times):
                marker = next(markers)
                group = None
                if kind.startswith("shared-"):
                    group = rng.choices(range(prefix_groups), weights=[1 / (g + 1) ** 1.2 for g in range(prefix_groups)])[0]
                    suffix = rng.choice((4096, 8192)) if kind == "shared-long" else rng.choice((128, 512))
                    ids = prefixes[group] + [marker, *rng.choices(pool, k=suffix - 1)]
                else:
                    length = rng.choice((256, 512, 1024)) if kind == "cold-short" else rng.choice((16384, 24576))
                    ids = [marker, *rng.choices(pool, k=length - 1)]
                output_length = rng.choice((64, 128))
                # Round down so the last arrival cannot round into the next phase.
                timestamp = 0 if calibration_requests else math.floor((start + elapsed) * 1000)
                row = {
                    "rid": f"ttft-{index:06d}", "timestamp": timestamp,
                    "phase": name, "request_class": kind,
                    "prefix_group": f"hot-{group}" if group is not None else None,
                    "shared_prefix_tokens": prefix_tokens if group is not None else 0,
                    "input_length": len(ids), "output_length": output_length,
                    "input_ids": ids,
                }
                encoded = (json.dumps(row, separators=(",", ":")) + "\n").encode()
                output.write(encoded)
                trace_hash.update(encoded)
                lengths.append(len(ids))
                outputs.append(output_length)
                index += 1
            phases.append({
                "phase": name, "start_s": start,
                "end_s": start + phase_seconds, "requests": count,
                "target_rps": target_rate,
                "actual_rps": None if calibration_requests else count / phase_seconds,
                "class_counts": dict(Counter(kinds)),
                "mean_input_tokens": sum(lengths) / count,
                "mean_output_tokens": sum(outputs) / count,
            })
    manifest = {
        "schema": "ttft-load-sweep-v1", "origin": "synthetic exact token IDs",
        "seed": seed, "tokenizer_sha256": tokenizer_hash,
        "trace_sha256": trace_hash.hexdigest(), "requests": index,
        "reference_rps": reference_rps, "phase_seconds": phase_seconds,
        "prefix_groups": prefix_groups, "prefix_tokens": prefix_tokens,
        "phases": phases,
        "notes": [
            "Rates are relative to one saturated FCFS batch, not proven steady-state capacity.",
            "Confirm actual queue pressure from measurements; phase names only identify target rates.",
            "All policies use the same trace; phases keep cache and in-flight requests.",
            "Cold prompts and shared suffixes have unique first-token markers across all phases.",
            "Shared-long requests may have more cached tokens but more remaining work than cold-short requests.",
            "One run per policy is an initial comparison; small cohorts give unstable P99 estimates.",
        ],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"trace": str(trace_path), "requests": index, "sha256": trace_hash.hexdigest()}))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-rps", type=float, default=1)
    parser.add_argument("--phase-seconds", type=float, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibration-requests", type=int, default=0)
    args = parser.parse_args()
    if min(args.reference_rps, args.phase_seconds) <= 0:
        parser.error("Rates and durations must be positive")
    if args.calibration_requests < 0 or args.calibration_requests % 20:
        parser.error("Calibration requests must be a positive multiple of 20, or zero")
    build(args.model_path, args.output_dir, args.reference_rps, args.phase_seconds,
          args.seed, args.calibration_requests)


if __name__ == "__main__":
    main()
