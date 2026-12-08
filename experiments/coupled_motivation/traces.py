"""Produce deterministic, exact-token, open-loop 180 s traffic."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from statistics import mean

DURATION = 180
DEFAULT_RATE = dict(A=3.5, B=5.0, C=3.9, D=8.0)
GPU = dict(A=0, B=0, C=1, D=1)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def generate(directory, regime, rate, version=1, *, seed=None, seconds=None):
    directory.mkdir(parents=True, exist_ok=True)
    trace = directory / f"{regime}-v{version}.jsonl"
    if trace.exists():
        raise FileExistsError(trace)
    rng = random.Random(4200 + ord(regime) if seed is None else seed)
    duration = DURATION if seconds is None else seconds
    n = round(duration * rate)
    prefixes = [
        [100 + i] + [rng.randrange(3000, 9000) for _ in range(8191)] for i in range(8)
    ]
    lengths, outputs, budgets = [], [], []
    with trace.open("x") as stream:
        for i in range(n):
            t = (i + rng.random() * 0.4) / rate
            if regime == "A":
                # Version 2 uses shorter bursts to isolate the A queue from KV exhaustion.
                period = 6 if version >= 2 else 10
                t = int(t // period) * period + (t % period) / 10
                length = (
                    rng.randint(8192, 16384) if i % 5 == 0 else rng.randint(256, 1024)
                )
                out = rng.choice((32, 64, 96, 128))
            elif regime == "B":
                length = (
                    (8192 + rng.randint(32, 256))
                    if i % 5 < 3
                    else rng.randint(256, 2048)
                )
                out = rng.choice((64, 96, 128, 256))
            elif regime == "C":
                length = rng.randint(1024, 4096)
                out = rng.choices((256, 384, 768, 1280, 1536), (1, 1, 2, 3, 3))[0]
            else:
                length = (
                    rng.randint(8192, 16384)
                    if i % round(2 * rate) == 0
                    else rng.randint(160, 640)
                )
                out = rng.choice((160, 224, 320, 384))
            budget = out + 64 if regime == "C" else out
            group = (i // 5 * 3 + i % 5) % 8 if regime == "B" and i % 5 < 3 else None
            prefix = [] if group is None else prefixes[group]
            suffix = [20000 + i] + [
                rng.randrange(300, 5500) for _ in range(length - len(prefix) - 1)
            ]
            row = dict(
                rid=f"{regime}-{i:05d}",
                timestamp=round(1000 * t, 3),
                input_ids=prefix + suffix,
                input_length=length,
                output_length=out,
                max_new_tokens=budget,
                prefix_group=group,
            )
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            lengths.append(length)
            outputs.append(out)
            budgets.append(budget)
    stats = dict(
        regime=regime,
        version=version,
        rate=rate,
        seconds=duration,
        requests=n,
        input_range=[min(lengths), max(lengths)],
        input_mean=mean(lengths),
        output_range=[min(outputs), max(outputs)],
        output_mean=mean(outputs),
        budget_mean=mean(budgets),
        sha256=sha(trace),
        trace=trace.name,
    )
    write(trace.with_suffix(".json"), stats)
    return trace


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("regime", choices=GPU)
    p.add_argument("--rate", type=float)
    p.add_argument("--version", type=int, default=1)
    a = p.parse_args()
    print(generate(a.directory, a.regime, a.rate or DEFAULT_RATE[a.regime], a.version))
