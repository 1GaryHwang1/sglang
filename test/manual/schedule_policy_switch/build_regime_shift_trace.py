"""Build an exact-token, three-regime synthetic serving trace.

No model weights or network access are needed. Read a local tokenizer.json to
choose valid non-special token IDs. Save generated data outside the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path


def percentile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def token_pool(model_path):
    path = model_path / "tokenizer.json"
    data = json.loads(path.read_text())
    vocab = data["model"]["vocab"]
    ids = vocab.values() if isinstance(vocab, dict) else range(len(vocab))
    special = {token["id"] for token in data.get("added_tokens", []) if token.get("special")}
    pool = sorted(set(ids) - special)
    config = json.loads((model_path / "config.json").read_text())
    assert pool and min(pool) >= 0 and max(pool) < config["vocab_size"]
    return pool, hashlib.sha256(path.read_bytes()).hexdigest()


def timestamps(rng, count, start_s, duration_s, phase):
    values = []
    for _ in range(count):
        if phase == "A":
            # A batch about every three seconds, spread over 80 ms.
            slot = rng.randrange(max(1, math.ceil(duration_s / 3)))
            elapsed = slot * 3 + rng.random() * 0.08
        elif phase == "B":
            # In each 20-second period, four seconds carry 80% of arrivals.
            # Arrival density is 4x mean in the burst, 0.25x outside it.
            period = rng.randrange(max(1, math.ceil(duration_s / 20)))
            offset = rng.random() * 4 if rng.random() < 0.8 else rng.uniform(4, 20)
            elapsed = period * 20 + offset
        else:
            # Uniform times conditional on the fixed request count approximate
            # a Poisson arrival stream without artificial concurrency limits.
            elapsed = rng.random() * duration_s
        values.append(round((start_s + min(elapsed, duration_s - 0.001)) * 1000))
    values.sort()
    if start_s == 0:
        values[0] = 0
    return values


def build(args):
    pool, tokenizer_sha256 = token_pool(args.model_path)
    counts = [round(rate * args.phase_seconds) for rate in args.rates]
    if min(counts) < 10:
        raise ValueError("Each phase needs at least 10 requests")
    rng = random.Random(args.seed)
    # Unique first-token markers make independent prompts share zero prefix
    # tokens. Group markers give hot prompts their exact shared prefix.
    marker_count = sum(counts) + args.prefix_groups
    if marker_count > len(pool):
        raise ValueError("Request count exceeds available unique prefix markers")
    markers = iter(rng.sample(pool, marker_count))
    prefixes = [
        [next(markers), *rng.choices(pool, k=args.prefix_tokens - 1)]
        for _ in range(args.prefix_groups)
    ]
    group_weights = [1 / (index + 1) ** 1.2 for index in range(args.prefix_groups)]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    trace_path = args.output_dir / "trace.jsonl"
    phase_results, prefix_seen = [], set()
    file_hash = hashlib.sha256()
    phase_names = {"A": "shared-prefix", "B": "mixed-prefill", "C": "decode-heavy"}
    global_index = 0

    with trace_path.open("wb") as output:
        for phase_index, (phase, count, rate) in enumerate(zip("ABC", counts, args.rates)):
            arrival_rng = random.Random(args.seed + 1000 + phase_index)
            arrivals = timestamps(
                arrival_rng, count, phase_index * args.phase_seconds, args.phase_seconds, phase
            )
            if phase == "A":
                kinds = ["hot"] * round(count * 0.8)
                kinds += ["cold"] * (count - len(kinds))
            elif phase == "B":
                kinds = ["short"] * round(count * 0.8)
                kinds += ["long"] * (count - len(kinds))
            else:
                kinds = ["short-output"] * round(count * 0.5)
                kinds += ["long-output"] * (count - len(kinds))
            rng.shuffle(kinds)
            input_lengths, output_lengths = [], []
            group_counts = Counter()
            ideal_cached_tokens = 0

            for timestamp, kind in zip(arrivals, kinds):
                marker = next(markers)
                group = None
                shared = 0
                if phase == "A" and kind == "hot":
                    group = rng.choices(range(args.prefix_groups), weights=group_weights, k=1)[0]
                    suffix_len = rng.choice((128, 256, 512))
                    ids = prefixes[group] + [marker, *rng.choices(pool, k=suffix_len - 1)]
                    shared = args.prefix_tokens
                    output_length = rng.choice((64, 128))
                    group_counts[group] += 1
                    if group in prefix_seen:
                        ideal_cached_tokens += shared
                    prefix_seen.add(group)
                else:
                    if phase == "A":
                        input_length, output_length = 8192, rng.choice((64, 128))
                    elif phase == "B":
                        input_length = rng.choice((256, 512, 1024)) if kind == "short" else rng.choice((8192, 16384))
                        output_length = rng.choice((16, 32, 64))
                    else:
                        input_length = rng.choice((512, 1024, 2048))
                        output_length = 128 if kind == "short-output" else 2048
                    ids = [marker, *rng.choices(pool, k=input_length - 1)]

                row = {
                    "rid": f"regime-{global_index:06d}",
                    "timestamp": timestamp,
                    "phase": phase,
                    "request_class": kind,
                    "input_length": len(ids),
                    "output_length": output_length,
                    "prefix_group": f"A-{group}" if group is not None else None,
                    "shared_prefix_tokens": shared,
                    "input_ids": ids,
                }
                encoded = (json.dumps(row, separators=(",", ":")) + "\n").encode()
                output.write(encoded)
                file_hash.update(encoded)
                input_lengths.append(len(ids))
                output_lengths.append(output_length)
                global_index += 1

            bins = Counter((timestamp - phase_index * args.phase_seconds * 1000) // 1000 for timestamp in arrivals)
            phase_results.append({
                "phase": phase,
                "name": phase_names[phase],
                "start_s": phase_index * args.phase_seconds,
                "end_s": (phase_index + 1) * args.phase_seconds,
                "requests": count,
                "mean_request_rate": count / args.phase_seconds,
                "peak_fixed_1s_requests": max(bins.values()),
                "mean_input_tokens": sum(input_lengths) / count,
                "p95_input_tokens": percentile(input_lengths, 0.95),
                "mean_output_tokens": sum(output_lengths) / count,
                "p95_output_tokens": percentile(output_lengths, 0.95),
                "max_input_plus_output_tokens": max(i + o for i, o in zip(input_lengths, output_lengths)),
                "input_tokens_per_s": sum(input_lengths) / args.phase_seconds,
                "output_tokens_per_s": sum(output_lengths) / args.phase_seconds,
                "class_counts": dict(Counter(kinds)),
                "prefix_group_counts": dict(group_counts),
                "ideal_prior_group_prefix_tokens": ideal_cached_tokens,
                "ideal_prior_group_prefix_ratio": ideal_cached_tokens / sum(input_lengths),
            })

    manifest = {
        "schema": "sglang-exact-token-regime-trace-v1",
        "origin": "synthetic; no external business traces or text were used",
        "seed": args.seed,
        "tokenizer_sha256": tokenizer_sha256,
        "valid_token_pool_sha256": hashlib.sha256(json.dumps(pool).encode()).hexdigest(),
        "model_name": args.model_path.name,
        "requests": global_index,
        "duration_s": args.phase_seconds * 3,
        "phase_seconds": args.phase_seconds,
        "rates": args.rates,
        "prefix_groups": args.prefix_groups,
        "prefix_tokens": args.prefix_tokens,
        "trace_sha256": file_hash.hexdigest(),
        "phases": phase_results,
        "notes": [
            "Token IDs bypass text tokenization; model tokenizer compatibility must match.",
            "Ideal prefix reuse assumes previous requests populated an unlimited cache; it is not a measured cache hit rate.",
            "Rates are initial workload settings; queueing, policy rankings and preemption must be measured.",
            "Preserve caches, running requests and queues across phase boundaries; do not flush between phases.",
        ],
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    lines = [
        "# 三阶段合成 trace", "",
        f"请求数：{global_index}；到达阶段：{args.phase_seconds * 3:g} 秒；seed：{args.seed}。", "",
        "| 阶段 | 请求数 | 请求/秒 | 平均输入 tokens | P95 输入 | 平均输出 tokens | 峰值固定 1 秒请求数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in phase_results:
        lines.append(f"| {row['phase']} {row['name']} | {row['requests']} | {row['mean_request_rate']:.2f} | {row['mean_input_tokens']:.1f} | {row['p95_input_tokens']:.0f} | {row['mean_output_tokens']:.1f} | {row['peak_fixed_1s_requests']} |")
    lines += ["", "A 为 80% 热前缀请求与 20% 冷请求；B 为 80% 短输入与 20% 长输入，周期突发；C 为 50% 输出 128 tokens 与 50% 输出 2048 tokens。", "", "长度均为实际发送的 token ID 数；真实缓存命中率、排队和抢占次数需要服务端实验确认。", ""]
    (args.output_dir / "README.md").write_text("\n".join(lines))
    print("Wrote", trace_path)
    print("SHA256", file_hash.hexdigest())
    print("\n".join(lines[4:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--phase-seconds", type=float, default=300)
    parser.add_argument("--rates", type=float, nargs=3, default=[6, 4, 2], metavar=("A", "B", "C"))
    parser.add_argument("--prefix-groups", type=int, default=8)
    parser.add_argument("--prefix-tokens", type=int, default=4096)
    args = parser.parse_args()
    if args.phase_seconds <= 0 or min(args.rates) <= 0:
        parser.error("Duration and arrival rates must be positive")
    if args.prefix_groups < 1 or args.prefix_tokens < 2:
        parser.error("Use at least one prefix group and two prefix tokens")
    build(args)


if __name__ == "__main__":
    main()
