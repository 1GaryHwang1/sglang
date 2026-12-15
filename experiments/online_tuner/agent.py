"""Structured candidate proposals, local validation and persistent trial memory."""

import configparser
import json
import os
import threading
import time
from concurrent.futures import Future, wait
from math import hypot
from pathlib import Path

from .observation import shift

ACTIONS = dict(
    schedule_policy=["fcfs", "spf", "hrrn", "lpm", "lof"],
    chunked_prefill_size=[512, 1024, 2048, 4096, 8192],
    max_prefill_tokens=[4096, 8192, 16384],
    enable_mixed_chunk=[True, False],
    max_running_requests=[16, 32, 64, 128, 256, 2048],
    radix_eviction_policy=["lru", "lfu"],
)
DEFAULT = dict(
    schedule_policy="fcfs",
    chunked_prefill_size=4096,
    max_prefill_tokens=16384,
    max_running_requests=2048,
    enable_mixed_chunk=True,
    radix_eviction_policy="lru",
)
DIRECTIONS = {"down", "up", "flat", "flat_or_up", "flat_or_down"}
METRICS = {
    "j2",
    "itl_p99",
    "cache_hit_rate",
    "retract",
    "kv_usage",
    "waiting",
    "output_tps",
    "eviction_count",
    "evicted_tokens",
    "tpot_ms",
    "ttft_p99",
    "ttft_max",
}
SYSTEM = """You tune an SGLang instance. First diagnose a physical bottleneck using the supplied arrival features
and engine measurements. Then propose one coupled action from the allowed values within startup limits.
Use observed effects and rejection feedback when revising. Return one JSON object with bottleneck_diagnosis,
candidate_config (all six keys), predicted_effects (metric -> direction), and a short rationale.
phi coordinates are log arrivals/s, log mean input, squashed interarrival CV, squashed input CV,
token prefix reuse, squashed hot-set/KV ratio. TTFT values are seconds, ITL and TPOT milliseconds.

First seek compliance on all three guards: at most 1% of token intervals above slo_ms,
5% of arrivals with S_i = TTFT_seconds / (1 + original_input_tokens / 20000) above 2,
and 2% of active requests preempted. A one-sided 99% Wilson lower bound determines each
significant breach. Repair clears every significant breach with a material improvement
on previously breached guards. When both configurations comply, reduce J2 (RMS S_i)
by at least 10%. When both breach, reduce aggregate normalized excess severity U by at
least 20%. A banked severity gain becomes the baseline for the next attempt; address its
remaining breaches.

SGLang scheduling controls:
- chunked_prefill_size caps prefill work per step. Smaller chunks are a primary lever
for reducing decode P99 ITL. Extra steps can change TTFT substantially with queue order.
- max_prefill_tokens caps total prefill input tokens per batch. Tune it with chunk size
to balance decode interruptions against prefill throughput and waiting.
- enable_mixed_chunk permits decode and prefill chunks in one batch. Turning it off
separates their steps and can lower ITL with small chunks and high concurrency, at
the cost of alternating service. Check both ITL and waiting.
- schedule_policy orders waiting requests. fcfs serves arrival order, protecting older
long requests under pressure. spf favors short uncached prefill work and can reduce
head-of-line blocking for heterogeneous inputs. hrrn favors short work with aging to
limit starvation. lpm prioritizes long matching prefixes and can improve RadixCache
hits while delaying cold requests. lof favors long expected outputs.
- When ttft_p99 or ttft_max is far above ttft_p50 while running is high, a short-job-first
policy such as spf may be starving a small number of long requests. Consider aging with hrrn,
or fcfs with mixed chunks disabled to balance long-tail TTFT and decode ITL.
- max_running_requests bounds concurrency and decode batch size. At high KV usage with a
positive cache_capture_gap or retractions, a tighter cap can free evictable KV capacity
and preserve reusable prefixes, at the cost of additional admission waiting.
- radix_eviction_policy selects recency (lru) or frequency (lfu). High theoretical reuse,
a substantial positive cache_capture_gap and positive eviction_count suggest hot prefixes
may benefit from lfu with tighter concurrency. Check actual hits and eviction activity.

Read history using accepted, verdict, after_breaches and absolute after_metrics.
Breach percentages are on a 0–100 scale. Check after_assessed before interpreting an empty
breach list as full compliance. trigger_reason is why tuning started. A false
prediction_all_matched means some directions missed; accepted independently records the
controller's decision. Compare tried_cfg to old_cfg before attributing an effect to a knob."""


def append(path, record):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")


def normalize(c):
    c = dict(c)
    if c.get("schedule_policy") == "shortest-prefill-first":
        c["schedule_policy"] = "spf"
    return c


def validate(proposal, limits, blocked, old, actions=ACTIONS, metrics=METRICS):
    c = normalize(proposal["candidate_config"])
    if c.keys() != ACTIONS.keys():
        raise ValueError("candidate must supply exactly the six knobs")
    for key, choices in actions.items():
        if type(c[key]) is not type(choices[0]) or c[key] not in choices:
            raise ValueError(f"unsupported {key}={c[key]}")
        if key in limits and c[key] > limits[key]:
            raise ValueError(f"{key} exceeds startup limit {limits[key]}")
    if c["chunked_prefill_size"] > c["max_prefill_tokens"]:
        raise ValueError("chunk exceeds prefill budget")
    if c == old:
        raise ValueError("candidate repeats the current configuration")
    if c in blocked:
        raise ValueError(f"Tier 0 blacklist contains {c}")
    if not all(
        isinstance(proposal.get(k), str) and proposal[k].strip()
        for k in ("bottleneck_diagnosis", "rationale")
    ):
        raise ValueError("missing diagnosis or rationale")
    p = proposal["predicted_effects"]
    if (
        not isinstance(p, dict)
        or not p
        or any(k not in metrics or v not in DIRECTIONS for k, v in p.items())
    ):
        raise ValueError("invalid predicted effects")
    return c


class History:
    def __init__(self, root, state_dir=None, *, mode):
        self.mode = mode
        self.path = root / "history.jsonl"
        self.path.touch(exist_ok=True)
        self.blacklist = root / "blacklist.jsonl"
        self.blacklist.touch(exist_ok=True)
        state = state_dir / mode if state_dir is not None else root
        state.mkdir(parents=True, exist_ok=True)
        self.shared_history = state / "history.jsonl"
        self.shared_blacklist = state / "blacklist.jsonl"
        self.rows = [
            r for r in self.read(self.shared_history) if r.get("agent_mode") == mode
        ]

    @staticmethod
    def read(path):
        if path.exists():
            with path.open() as stream:
                for line in stream:
                    yield json.loads(line)

    @property
    def blocked(self):
        return [
            r["config"]
            for r in self.read(self.shared_blacklist)
            if r.get("agent_mode") == self.mode
        ]

    def nearest(self, phi, slo, k=5):
        return sorted(
            (r for r in reversed(self.rows) if r["slo_profile"] == slo),
            key=lambda r: hypot(*shift(phi, r["W_6d"])),
        )[:k]

    def block(self, c, reason):
        if c not in self.blocked:
            for path in {self.blacklist, self.shared_blacklist}:
                append(path, dict(config=c, reason=reason, agent_mode=self.mode))

    def record(self, row):
        row = dict(row, agent_mode=self.mode)
        for path in {self.path, self.shared_history}:
            append(path, row)
        self.rows.append(row)


def effects(old, new, predicted):
    delta = {
        k: new[k] - old[k]
        for k in METRICS
        if old.get(k) is not None and new.get(k) is not None
    }
    matches = {}
    for k, direction in predicted.items():
        if k not in delta:
            matches[k] = None
            continue
        absolute = {"cache_hit_rate": 0.01, "waiting": 0.2}.get(k, 0)
        tolerance = max(0.05 * abs(old[k]), absolute)
        actual = (
            "up"
            if delta[k] > tolerance
            else "down"
            if delta[k] < -tolerance
            else "flat"
        )
        matches[k] = actual in direction.split("_or_")
    return (
        delta,
        matches,
        (
            all(v is True for v in matches.values())
            if matches and None not in matches.values()
            else None
        ),
    )


class Agent:
    def __init__(self, mode, model=None, *, system=SYSTEM, on_call=None, temperature=0):
        self.temperature = temperature
        self.system = system
        self.on_call = on_call
        config = configparser.ConfigParser(interpolation=None)
        if mode != "mock":
            config.read(
                Path.home() / ".config/sglang-online-tuner/openai.ini", encoding="utf-8"
            )
        self.api_key = os.getenv("OPENAI_API_KEY") or config.get(
            "openai", "OPENAI_API_KEY", fallback=""
        )
        self.base_url = (
            os.getenv("OPENAI_BASE_URL")
            or config.get("openai", "OPENAI_BASE_URL", fallback="")
            or "https://api.openai.com/v1"
        )
        self.mode = mode or ("gpt" if self.api_key else "mock")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-6.2-sol")

    def propose_online(self, obs, check_engine):
        if self.mode == "mock":
            return self.propose(obs)
        import requests

        for delay in (2, 5, 10, None):
            try:
                return self._online_attempt(obs, check_engine)
            except requests.RequestException as exc:
                status = exc.response.status_code if exc.response is not None else 0
                transient = (
                    isinstance(exc, (requests.Timeout, requests.ConnectionError))
                    or status in (403, 429)
                    or 500 <= status < 600
                )
                if delay is None or not transient:
                    raise
            deadline = time.monotonic() + delay
            while (remaining := deadline - time.monotonic()) > 0:
                check_engine()
                time.sleep(min(remaining, 0.1))
            check_engine()

    def _online_attempt(self, obs, check_engine):
        # The engine watchdog remains interruptible during the external HTTP call.
        result = Future()

        def worker():
            try:
                result.set_result(self.propose(obs))
            except Exception as exc:
                result.set_exception(exc)

        threading.Thread(target=worker, daemon=True).start()
        while not wait([result], timeout=0.1).done:
            check_engine()
        check_engine()
        return result.result()

    def propose(self, obs):
        if self.mode == "mock":
            hot = obs["W_6d"][4] > 0.30
            cfg = DEFAULT | dict(
                schedule_policy="spf",
                chunked_prefill_size=2048 if hot else 1024,
                max_prefill_tokens=8192 if hot else 16384,
                max_running_requests=16 if hot else 2048,
                radix_eviction_policy="lfu" if hot else "lru",
            )
            attempted = [r["tried_cfg"] for r in obs["reflection"]]
            options = [
                c
                for c in (
                    cfg,
                    cfg | {"chunked_prefill_size": 512},
                    cfg | {"schedule_policy": "hrrn"},
                    cfg | {"schedule_policy": "lpm"},
                )
                if c != obs["current"] and c not in attempted
            ]
            number = len(obs.get("rejection_feedback", []))
            if number >= len(options):
                raise ValueError("mock candidate list exhausted")
            cfg = options[number]
            return dict(
                bottleneck_diagnosis=(
                    "Hot prefix capacity competition"
                    if hot
                    else "Prefill interrupts decode"
                ),
                candidate_config=cfg,
                predicted_effects={
                    "itl_p99": "down",
                    ("cache_hit_rate" if hot else "j2"): (
                        "up" if hot else "flat_or_up"
                    ),
                },
                rationale="Limit prefill work; protect recurring prefixes when present.",
            )
        import requests

        payload = dict(
            model=self.model,
            messages=[
                dict(role="system", content=self.system),
                dict(role="user", content=json.dumps(obs)),
            ],
            response_format={"type": "json_object"},
        )
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        try:
            return self._post(payload)
        except requests.HTTPError as exc:
            if not getattr(exc, "unsupported_temperature", False):
                raise
            self.temperature = None
            return self._post({k: v for k, v in payload.items() if k != "temperature"})

    def _post(self, payload):
        import requests

        url = self.base_url.rstrip("/") + "/chat/completions"
        start = time.monotonic()
        record = dict(
            model=self.model,
            temperature=payload.get("temperature"),
            status=None,
            prompt_tokens=None,
            completion_tokens=None,
        )
        try:
            response = requests.post(
                url,
                json=payload,
                headers={"Authorization": "Bearer " + self.api_key},
                timeout=(10, 60),
                allow_redirects=False,
            )
            record["status"] = response.status_code
            try:
                response.raise_for_status()
            except requests.HTTPError as exc:
                message = response.text.lower()
                if (
                    response.status_code == 400
                    and "temperature" in payload
                    and "temperature" in message
                    and any(
                        term in message
                        for term in (
                            "unsupported",
                            "not support",
                            "doesn't support",
                            "only",
                            "not allowed",
                            "not permitted",
                            "unrecognized",
                            "unknown parameter",
                            "not available",
                        )
                    )
                ):
                    exc.unsupported_temperature = True
                    record["fallback"] = "retry_without_temperature"
                raise
            data = response.json()
            usage = data.get("usage") or {}
            for key in ("prompt_tokens", "completion_tokens"):
                record[key] = usage.get(key)
            return json.loads(data["choices"][0]["message"]["content"])
        except Exception as exc:
            record["error"] = type(exc).__name__
            raise
        finally:
            if self.on_call:
                self.on_call(dict(record, latency_ms=1000 * (time.monotonic() - start)))
