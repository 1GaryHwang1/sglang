"""Generate and verify the long-horizon calibration traces."""

import argparse
import json
from collections import Counter
from heapq import merge
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.coupled_motivation import traces

ROOT = Path("/home/hrx/sglang-trace-results/benchmarks-v1")
SOURCES = Path("/home/hrx/datasets/qwen-bailian")
MODEL = Path("/home/hrx/huggingface/Qwen3-0.6B")


def dump(stream, row):
    stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def synthetic(tag, rate, seconds, seed=None):
    # Keep the established generator's request sequence, including its seeded warm prefixes.
    with TemporaryDirectory() as tmp:
        path = traces.generate(
            Path(tmp), tag, rate, 2 if tag == "A" else 1, seed=seed, seconds=seconds
        )
        for line in path.open():
            row = json.loads(line)
            if tag == "C":
                row["max_new_tokens"] = row["output_length"]
            yield row


def calibration(tag, rate, root):
    dest = root / "calibration" / f"{tag}-{rate:g}"
    dest.mkdir(parents=True)
    trace = dest / "trace.jsonl"
    with trace.open("x") as out:
        for row in synthetic(tag, rate, 900):
            dump(out, row)
    traces.write(
        dest / "manifest.json",
        dict(regime=tag, rate=rate, seconds=900, sha256=traces.sha(trace)),
    )
    return trace


def suite1(out, c_rate, d_rate, spike):
    stages = []
    extra_count = 0
    for i, (tag, rate) in enumerate(
        (("A", 2.4), ("B", 5), ("C", c_rate), ("D", d_rate), ("A2", 2.4))
    ):
        start = i * 720
        seed = 8042 if tag == "A2" else None
        rows = synthetic("A" if tag == "A2" else tag, rate, 720, seed)
        # Distinct first suffix token namespaces keep cold requests independent across stages.
        offsets = {"A": 0, "B": 0, "C": 20000, "D": 40000, "A2": 60000}
        # A/B reproduce the previous smoke verbatim: their cold requests can share
        # a single initial ID, but no synthetic hot prefix.
        n = 0
        if tag == "A2" and spike:
            # Inject two additional independent 2.4 req/s streams only in the
            # marked interval. The base stream, including its suffixes, stays identical.
            rows = list(rows)
            times = [r["timestamp"] for r in rows if 420000 <= r["timestamp"] < 440000]
            extra_count = 2 * len(times)

            def burst(lane):
                for j, (t, row) in enumerate(
                    zip(times, synthetic("A", rate, 30, 8100 + lane))
                ):
                    row["timestamp"] = t
                    row["rid"] = f"A2-spike{lane}-{j:05d}"
                    row["input_ids"][0] += 10000 * (lane + 1)
                    yield row

            rows = merge(rows, burst(0), burst(1), key=lambda r: r["timestamp"])
        for row in rows:
            if tag == "A2" and not row["rid"].startswith("A2-"):
                row["rid"] = "A2-" + row["rid"].split("-", 1)[1]
            if offsets[tag]:
                row["input_ids"][0] += offsets[tag]
            row["timestamp"] += 1000 * start
            dump(out, row)
            n += 1
        stages.append(
            dict(
                name={"C": "C_pressure", "D": "D_stable"}.get(tag, tag),
                rate=rate,
                seconds=[start, start + 720],
                seed=seed if seed is not None else 4200 + ord(tag),
                requests=n,
            )
        )
    return dict(
        suite="suite1_diurnal",
        seconds=3600,
        requests=sum(s["requests"] for s in stages),
        stages=stages,
        spike=(
            dict(seconds=[3300, 3320], factor=3, extra_requests=extra_count)
            if spike
            else None
        ),
    )


def vocab_ids():
    tokenizer = json.loads((MODEL / "tokenizer.json").read_text())
    added = {r["id"] for r in tokenizer["added_tokens"]}
    return sorted(set(tokenizer["model"]["vocab"].values()) - added)


def production_rows(source, start, length):
    for i, line in enumerate(source.open()):
        row = json.loads(line)
        if row["timestamp"] >= start + length:
            break
        if row["timestamp"] >= start:
            yield i, row


def suite2(out, source, start, length, scale, input_cap, output_cap):
    # Consecutive block hashes uniquely identify all full blocks. Additionally
    # colour sibling hashes differently in the first token to avoid even
    # one fabricated token of LCP before a divergent block.
    import hashlib
    from collections import defaultdict

    safe = vocab_ids()
    siblings = defaultdict(set)
    rows = list(production_rows(source, start, length))
    nodes = {}
    for _, r in rows:
        parent = 0
        for h in r["hash_ids"][: (min(input_cap, r["input_length"]) + 15) // 16]:
            edge = (parent, h)
            if edge not in nodes:
                nodes[edge] = len(nodes) + 1
                siblings[parent].add(h)
            parent = nodes[edge]
    # Greedy colouring of the co-occurrence graph. A hash gets the same
    # first token in every context, even when it occurs under multiple parents.
    parents = defaultdict(list)
    for parent, children in siblings.items():
        for h in children:
            parents[h].append(parent)
    used = defaultdict(set)
    cache = {}
    for h in sorted(parents):
        color = h % len(safe)
        while any(color in used[p] for p in parents[h]):
            color = (color + 1) % len(safe)
            if color == h % len(safe):
                raise ValueError("vocabulary cannot distinguish sibling hashes")
        for parent in parents[h]:
            used[parent].add(color)
        # Two base-V digits make the block encoding injective independent of colour.
        if not 0 <= h < len(safe) ** 2:
            raise ValueError("hash exceeds injective encoding range")
        digest = hashlib.shake_128(str(h).encode()).digest(26)
        cache[h] = [safe[color], safe[h % len(safe)], safe[h // len(safe)]] + [
            safe[int.from_bytes(digest[i : i + 2], "big") % len(safe)]
            for i in range(0, 26, 2)
        ]
    clipped_in = clipped_out = clipped_any = 0
    for line, r in rows:
        n = min(input_cap, r["input_length"])
        o = min(output_cap, r["output_length"])
        blocks = r["hash_ids"][: (n + 15) // 16]
        ids = [token for h in blocks for token in cache[h]][:n]
        if len(ids) != n or min(n, o) < 1:
            raise ValueError("invalid source request")
        clipped_in += n < r["input_length"]
        clipped_out += o < r["output_length"]
        clipped_any += n < r["input_length"] or o < r["output_length"]
        dump(
            out,
            dict(
                rid=f"Q-{line:06d}",
                timestamp=(r["timestamp"] - start) * scale * 1000,
                input_ids=ids,
                input_length=n,
                output_length=o,
                max_new_tokens=o,
            ),
        )
    return dict(
        suite="suite2_bailian",
        seconds=length * scale,
        requests=len(rows),
        source=source.name,
        source_sha256=traces.sha(source),
        source_seconds=[start, start + length],
        time_scale=scale,
        input_cap=input_cap,
        output_cap=output_cap,
        clipped_inputs=clipped_in,
        clipped_outputs=clipped_out,
        clipped_either=clipped_any,
        unique_hashes=len(cache),
        trie_edges=len(nodes),
        mapping="sibling-colour + injective two base-V digits + SHAKE128; 16 ordinary token IDs per hash",
        tokenizer_sha256=traces.sha(MODEL / "tokenizer.json"),
    )


def generate(args):
    dest = args.root / (args.output or args.suite)
    reference = None
    if path := getattr(args, "from_manifest", None):
        reference = json.loads(path.read_text())
        if reference["suite"] != args.suite:
            raise ValueError("manifest belongs to a different suite")
        if args.suite == "suite1_diurnal":
            rates = {s["name"]: s["rate"] for s in reference["stages"]}
            args.c_rate, args.d_rate = rates["C_pressure"], rates["D_stable"]
            args.no_spike = args.no_spike or reference["spike"] is None
        else:
            args.source = reference["source"]
            args.start, end = reference["source_seconds"]
            args.length = end - args.start
            args.scale = reference["time_scale"]
            args.input_cap = reference["input_cap"]
            args.output_cap = reference["output_cap"]
    dest.mkdir(parents=True, exist_ok=False)
    p = dest / "trace.jsonl"
    with p.open("x") as out:
        if args.suite == "suite1_diurnal":
            meta = suite1(out, args.c_rate, args.d_rate, not args.no_spike)
        else:
            meta = suite2(
                out,
                SOURCES / args.source,
                args.start,
                args.length,
                args.scale,
                args.input_cap,
                args.output_cap,
            )
    meta.update(
        sha256=traces.sha(p), trace=p.name, kv_capacity=65536, model="Qwen3-0.6B"
    )
    if (
        reference
        and meta.get("spike") == reference.get("spike")
        and reference["sha256"] != meta["sha256"]
    ):
        raise ValueError("regenerated trace differs from the reference manifest")
    traces.write(dest / "manifest.json", meta)
    return dest


def verify(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    trace = directory / manifest["trace"]
    if traces.sha(trace) != manifest["sha256"]:
        raise ValueError("trace checksum mismatch")
    safe = set(vocab_ids())
    seen = set()
    previous = 0
    groups = Counter()
    diurnal = manifest["suite"] == "suite1_diurnal"
    first_tokens = {"A": set(), "A2": set()}
    spike_counts = Counter()
    for line in trace.open():
        r = json.loads(line)
        ids = r["input_ids"]
        t = r["timestamp"]
        rid = r["rid"]
        if (
            rid in seen
            or not previous <= t < manifest["seconds"] * 1000
            or not len(ids) == r["input_length"]
            or not set(ids) <= safe
            or not 0 < r["output_length"] == r["max_new_tokens"]
        ):
            raise ValueError(f"invalid request {rid}")
        seen.add(rid)
        previous = t
        group = rid.split("-")[0]
        groups[group] += 1
        if diurnal:
            stage = manifest["stages"][int(t // 720000)]
            if group != stage["name"].split("_")[0]:
                raise ValueError(f"wrong arrival phase for {rid}")
            if group in first_tokens:
                first_tokens[group].add(ids[0])
            extra = rid.startswith("A2-spike")
            if 3300000 <= t < 3320000:
                spike_counts["extra" if extra else "base"] += 1
            elif extra:
                raise ValueError(f"spike arrival outside the marked interval: {rid}")
    n = manifest.get("requests") or sum(s["requests"] for s in manifest["stages"])
    if len(seen) != n:
        raise ValueError("wrong request count")
    if diurnal:
        stages = manifest["stages"]
        if [s["name"] for s in stages] != ["A", "B", "C_pressure", "D_stable", "A2"]:
            raise ValueError("incorrect phase order")
        if any(
            s["seconds"] != [i * 720, (i + 1) * 720]
            or groups[s["name"].split("_")[0]] != s["requests"]
            for i, s in enumerate(stages)
        ):
            raise ValueError("incorrect phase boundaries or counts")
        spike = manifest["spike"]
        expected_extra = 2 * spike_counts["base"] if spike else 0
        if spike_counts["extra"] != expected_extra or (
            spike
            and (
                spike["seconds"] != [3300, 3320]
                or spike["extra_requests"] != expected_extra
            )
        ):
            raise ValueError("spike census mismatch")
        if (
            first_tokens["A"] & first_tokens["A2"]
            or groups["A"] != groups["A2"] - expected_extra
        ):
            raise ValueError("A2 cold namespace or base census mismatch")
    else:
        # Independent two-way block identity and sibling divergence check on replay IDs.
        source = SOURCES / manifest["source"]
        if (
            traces.sha(source) != manifest["source_sha256"]
            or traces.sha(MODEL / "tokenizer.json") != manifest["tokenizer_sha256"]
        ):
            raise ValueError("source or tokenizer checksum mismatch")
        start, end = manifest["source_seconds"]
        blocks = {}
        reverse = {}
        edges = {}
        nodes = {}
        for (idx, r), line in zip(
            production_rows(source, start, end - start), trace.open(), strict=True
        ):
            q = json.loads(line)
            ids = q["input_ids"]
            pos = 0
            if (
                q["rid"] != f"Q-{idx:06d}"
                or q["timestamp"]
                != (r["timestamp"] - start) * manifest["time_scale"] * 1000
                or len(ids) != min(r["input_length"], manifest["input_cap"])
                or q["output_length"] != min(r["output_length"], manifest["output_cap"])
            ):
                raise ValueError("source projection mismatch")
            for j in range(0, len(ids), 16):
                h = r["hash_ids"][j // 16]
                block = tuple(ids[j : j + 16])
                known = blocks.get(h, ())
                if (
                    known[: min(len(block), len(known))]
                    != block[: min(len(block), len(known))]
                ):
                    raise ValueError("inconsistent block prefix")
                if len(block) > len(known):
                    blocks[h] = block
                if len(block) == 16 and reverse.setdefault(block, h) != h:
                    raise ValueError("full block collision")
                if edges.setdefault((pos, block[0]), h) != h:
                    raise ValueError("false partial prefix match")
                pos = nodes.setdefault((pos, h), len(nodes) + 1)
        if (
            len(blocks) != manifest["unique_hashes"]
            or len(nodes) != manifest["trie_edges"]
        ):
            raise ValueError("hash or trie edge census mismatch")
    print(f"verified {len(seen)} requests: {manifest['sha256']}")
    return manifest


def freeze(root):
    from .benchmark_report import (
        qualified,
        production_directory,
        production_evidence,
        read_runs,
        report,
    )
    from .benchmark_drift import scan

    runs = read_runs(root)
    rates = qualified(root, runs)
    locks = {}
    paths = {}
    for name in ("suite1_diurnal", "suite2_bailian"):
        directory = (
            production_directory(root, runs)
            if name == "suite2_bailian"
            else root / name
        )
        if not (directory / "manifest.json").exists():
            continue
        manifest = verify(directory)
        if name == "suite1_diurnal":
            needed = {"C_pressure": rates.get("C"), "D_stable": rates.get("D")}
            if not all(
                v is not None
                and any(
                    stage["name"] == k and stage["rate"] == v[0]
                    for stage in manifest["stages"]
                )
                for k, v in needed.items()
            ):
                continue
        else:
            drift = scan(directory)
            matching = {
                r["config_name"]: r
                for r in runs.values()
                if r["trace_sha256"] == manifest["sha256"]
            }
            if not drift["triggers"] or not production_evidence(matching):
                continue
        locks[name] = manifest["sha256"]
        paths[name] = str(directory.relative_to(root))
    lockfile = root / "frozen.json"
    previous = json.loads(lockfile.read_text())["sha256"] if lockfile.exists() else {}
    if any(locks.get(k) != h for k, h in previous.items()):
        raise ValueError("frozen evidence or checksum changed")
    if locks:
        frozen_dir = root / "frozen"
        frozen_dir.mkdir(exist_ok=True)
        for name in locks:
            for filename in ("trace.jsonl", "manifest.json"):
                (root / paths[name] / filename).chmod(0o444)
            link = frozen_dir / name
            target = Path("..") / paths[name]
            if not link.is_symlink():
                link.symlink_to(target, target_is_directory=True)
            elif link.readlink() != target:
                raise ValueError(f"frozen path changed: {link}")
        traces.write(lockfile, dict(sha256=locks, directories=paths))
    report(root)
    return locks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    cal = sub.add_parser("calibrate-trace")
    cal.add_argument("tag", choices=("C", "D"))
    cal.add_argument("rate", type=float)
    cal.add_argument("--root", type=Path, default=ROOT)
    gen = sub.add_parser("generate")
    gen.add_argument("suite", choices=("suite1_diurnal", "suite2_bailian"))
    gen.add_argument("--root", type=Path, default=ROOT)
    gen.add_argument("--output")
    gen.add_argument("--from-manifest", type=Path, help="reproduce a calibrated trace")
    gen.add_argument("--c-rate", type=float, default=1.4)
    gen.add_argument("--d-rate", type=float, default=7.0)
    gen.add_argument("--no-spike", action="store_true")
    gen.add_argument("--source", default="qwen_traceA_blksz_16.jsonl")
    gen.add_argument("--start", type=int, default=0)
    gen.add_argument("--length", type=int, default=2700)
    gen.add_argument("--scale", type=float, default=4 / 3)
    gen.add_argument("--input-cap", type=int, default=6144)
    gen.add_argument("--output-cap", type=int, default=768)
    ver = sub.add_parser("verify")
    ver.add_argument("directory", type=Path)
    lock = sub.add_parser("freeze")
    lock.add_argument("--root", type=Path, default=ROOT)
    drift = sub.add_parser("drift")
    drift.add_argument("directory", type=Path)
    a = p.parse_args()
    if a.action == "verify":
        verify(a.directory)
    elif a.action == "generate":
        verify(generate(a))
    elif a.action == "freeze":
        print(freeze(a.root))
    elif a.action == "drift":
        from .benchmark_drift import scan

        print(scan(a.directory)["triggers"])
    else:
        print(calibration(a.tag, a.rate, a.root))


if __name__ == "__main__":
    main()
