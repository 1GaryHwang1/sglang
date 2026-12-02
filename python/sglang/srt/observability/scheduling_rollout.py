"""Apply a window decision through the serving instance's scheduling controls."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from pkgutil import resolve_name
from tempfile import NamedTemporaryFile
from types import ModuleType
from typing import TYPE_CHECKING, Callable
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from sglang.srt.managers.scheduler_components.schedule_events import SchedulingEvent
from sglang.srt.observability.scheduling_state import (
    INPUT_TOKEN_BOUNDS,
    PolicySnapshot,
    TTFTStats,
)

if TYPE_CHECKING:
    from sglang.srt.observability.scheduling_shadow import WindowDelta


@dataclass
class RankedSource:
    name: str
    path: Path
    function: Callable
    version: str

    @property
    def source_ref(self) -> str:
        return f"{self.path}:{self.function.__name__}"


class SchedulingRollout:
    def __init__(self, settings: dict, report_dir: Path):
        self.url = settings["control_url"].rstrip("/")
        self.headers = {"Content-Type": "application/json"}
        if key_env := settings.get("api_key_env"):
            self.headers["Authorization"] = f"Bearer {os.environ[key_env]}"
        self.rollback = (
            resolve_name(settings["rollback"]) if settings.get("rollback") else None
        )
        self.directory = (report_dir / "policy_sources").resolve()
        self.builtin_names: tuple[str, ...] | None = None
        self.versions: dict[str, RankedSource] = {}
        self.candidates: dict[str, RankedSource] = {}
        self.registered_versions: dict[tuple[str, str], str] = {}

    def rank(self, name: str) -> Callable | None:
        if name in self.versions:
            return self.versions[name].function
        if ":" not in name:
            if self.builtin_names is not None and name not in self.builtin_names:
                raise ValueError(f"Policy {name} is unavailable on the live scheduler")
            return None
        module_name, function_name = name.split(":")
        spec = importlib.util.find_spec(module_name)
        if spec is None or not spec.origin or not spec.origin.endswith(".py"):
            raise ValueError(f"Cannot locate Python source for {name}")
        pinned = self._pin(name, function_name, Path(spec.origin).read_bytes())
        self.candidates[name] = pinned
        return pinned.function

    def _pin(self, name: str, function_name: str, source: bytes) -> RankedSource:
        digest = hashlib.sha256(source).hexdigest()
        identity = hashlib.sha256(name.encode() + b"\0" + source).hexdigest()
        registered_name = f"agent_{identity}"
        if registered_name not in self.versions:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / f"{digest}.py"
            # Keep the evaluated bytes independently of subsequent edits to the proposal.
            if not path.exists():
                with NamedTemporaryFile(dir=self.directory, delete=False) as artifact:
                    artifact.write(source)
                Path(artifact.name).replace(path)
            module = ModuleType(f"_sglang_schedule_policy_{registered_name}")
            module.__file__ = str(path)
            sys.modules[module.__name__] = module
            try:
                exec(
                    compile(source, str(path), "exec", dont_inherit=True),
                    module.__dict__,
                )
                lifecycle = (
                    "initialize_request",
                    "initialize_policy",
                    *(e.value for e in SchedulingEvent),
                )
                if any(hasattr(module, attr) for attr in lifecycle):
                    raise ValueError(
                        "Online replay currently supports stateless rank functions"
                    )
                fn = getattr(module, function_name)
                if not callable(fn) or getattr(fn, "__name__", None) != function_name:
                    raise ValueError("Expected a named top-level rank function")
            except Exception:
                sys.modules.pop(module.__name__, None)
                raise
            self.versions[registered_name] = RankedSource(
                registered_name, path, fn, digest
            )
        return self.versions[registered_name]

    def replay_name(self, policy: PolicySnapshot) -> str:
        """Bind a historical registration to the bytes that the engine loaded."""
        ref = policy.source_ref
        if not ref or not ref.rpartition(":")[0].endswith(".py"):
            return policy.name
        pinned = self.versions.get(policy.name)
        if pinned and (pinned.version, pinned.source_ref) == (policy.version, ref):
            return pinned.name
        key = (ref, policy.version)
        if key not in self.registered_versions:
            path, _, function = ref.rpartition(":")
            source = Path(path).read_bytes()
            if hashlib.sha256(source).hexdigest() != policy.version:
                raise ValueError(f"Registered source changed: {ref}")
            self.registered_versions[key] = self._pin(ref, function, source).name
        return self.registered_versions[key]

    def _post(self, endpoint: str, fields: dict) -> dict:
        request = Request(
            f"{self.url}/{endpoint}",
            data=json.dumps(fields).encode(),
            headers=self.headers,
        )
        try:
            with urlopen(request, timeout=15) as response:
                result = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(
                f"HTTP {exc.code}: {exc.read().decode(errors='replace')}"
            ) from exc
        if not result["success"]:
            raise RuntimeError(result["message"])
        return result

    def switch(
        self,
        selected: str,
        delta: WindowDelta,
        end: float,
        *,
        rollback_reason: str | None = None,
    ) -> dict:
        fields = {"window_token": delta.window_token, "new_schedule_policy": selected}
        action = "rollback" if rollback_reason is not None else "switch"
        try:
            if action == "rollback":
                previous = delta.previous
                fields.update(
                    target_version=previous.version,
                    target_source_ref=previous.source_ref,
                    restore_previous=True,
                )
            elif pinned := self.candidates.get(selected) or self.versions.get(selected):
                fields.update(
                    new_schedule_policy=pinned.name,
                    target_version=pinned.version,
                    target_source_ref=pinned.source_ref,
                )
                self._post(
                    "schedule_policy_register",
                    dict(
                        register_path=str(pinned.path),
                        rank_fn_name=pinned.function.__name__,
                        policy_name=pinned.name,
                        source_sha256=pinned.version,
                        window_token=delta.window_token,
                    ),
                )
            result = self._post("schedule_policy_switch", fields)
            if result["new_schedule_policy"] != fields["new_schedule_policy"]:
                raise RuntimeError(
                    f"Unexpected policy in switch acknowledgement: {result}"
                )
            return {
                "action": action,
                "from": result["old_schedule_policy"],
                "to": result["new_schedule_policy"],
                "target_version": fields.get("target_version"),
                "target_source_ref": fields.get("target_source_ref"),
                "reason": rollback_reason or "lowest_eligible_mean",
                "confirmed_after_close_s": time.perf_counter() - end,
            }
        except Exception as exc:
            return {
                "action": "unconfirmed",
                "requested_action": action,
                "target": fields["new_schedule_policy"],
                "reason": str(exc),
                "rollback_reason": rollback_reason,
            }

    def check_window(
        self, report: dict, delta: WindowDelta, start: float, end: float
    ) -> dict | None:
        self.builtin_names = delta.builtin_names
        report["policy_changes"] = [
            {"offset_s": when - start, "name": p.name, "version": p.version}
            for when, p in delta.switches
        ]
        if delta.previous is None:
            return None
        buckets = [[] for _ in range(len(INPUT_TOKEN_BOUNDS) + 1)]
        for bucket, ttft in delta.post_switch_ttft:
            buckets[bucket].append(ttft)
        post = {
            "ttft": asdict(
                TTFTStats.from_samples(t for _, t in delta.post_switch_ttft)
            ),
            "ttft_by_input_length": [
                asdict(TTFTStats.from_samples(b)) for b in buckets
            ],
        }
        report["post_switch"] = post
        report["previous_policy"] = asdict(delta.previous)
        if delta.activated_at > start or report["observed"]["policy"] is None:
            return {"action": "keep", "reason": "awaiting_full_window"}
        if not post["ttft"]["samples"]:
            return {"action": "keep", "reason": "no_post_switch_ttft"}
        if self.rollback:
            reason = self.rollback(
                {
                    "observed": report["observed"],
                    "post_switch": post,
                    "previous_policy": asdict(delta.previous),
                }
            )
            if reason is not None:
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError("rollback must return a reason string or None")
                return self.switch(
                    delta.previous.name, delta, end, rollback_reason=reason
                )
        return None
