"""Run a continuous 12-minute A -> 12-minute B trial on a dedicated GPU."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

from .agent import Agent, DEFAULT, append
from .controller import Controller
from .observation import TRIGGER
from .server import Server
from .traffic import Horizon, Traffic


def make_trace(root):
    from experiments.coupled_motivation import traces

    directory = root / "traces"
    traces.DURATION = 720
    combined = directory / "stream.jsonl"
    directory.mkdir()
    n = 0
    with combined.open("x") as out:
        for regime, rate, version, offset in (("A", 2.4, 2, 0), ("B", 5, 1, 720000)):
            path = traces.generate(directory, regime, rate, version)
            for line in path.open():
                row = json.loads(line)
                row["timestamp"] += offset
                out.write(json.dumps(row, separators=(",", ":")) + "\n")
                n += 1
    return combined, n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--agent-mode",
        choices=["mock", "gpt"],
    )
    p.add_argument("--model")
    p.add_argument("--temperature", type=float, default=0)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--port", type=int, default=31961)
    p.add_argument("--root", type=Path)
    p.add_argument(
        "--state-dir", type=Path, help="shared trial history and Tier 0 blacklist"
    )
    p.add_argument("--slo-ms", type=int, choices=(60, 120), default=120)
    p.add_argument(
        "--entry-window",
        type=int,
        choices=range(120, 301),
        metavar="120..300",
        default=120,
    )
    p.add_argument("--theta-trigger", type=float, nargs=6, default=TRIGGER)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--min-requests", type=int, default=2)
    a = p.parse_args()
    agent = Agent(a.agent_mode, a.model, temperature=a.temperature)
    if agent.mode == "gpt" and not agent.api_key:
        p.error(
            "set OPENAI_API_KEY in ~/.config/sglang-online-tuner/openai.ini or the environment"
        )
    if min(a.theta_trigger) <= 0 or a.top_k < 0 or a.min_requests < 2:
        p.error("invalid trigger scale or history size")
    root = (
        a.root
        or Path("/home/hrx/sglang-trace-results")
        / datetime.now().strftime("online-tuner-%Y%m%d-%H%M%S")
    ).resolve()
    root.mkdir(exist_ok=True)
    trace, n = make_trace(root)
    server = Server(root, a.gpu, a.port)
    io = Traffic(server, root, a.slo_ms, 1440)
    agent.on_call = lambda row: append(
        root / "agent.jsonl", dict(t=io.now(), event="http", **row)
    )
    ctl = Controller(
        io,
        agent,
        DEFAULT,
        root,
        a.entry_window,
        a.theta_trigger,
        a.top_k,
        a.min_requests,
        state_dir=a.state_dir,
    )
    if DEFAULT in ctl.history.blocked:
        raise RuntimeError("initial FCFS configuration is blacklisted")
    try:
        server.start()
        startup = json.loads((root / "server-1.json").read_text())
        ctl.safe_configs.insert(0, {k: startup[k] for k in DEFAULT})
        response = server.switch(DEFAULT)
        io.start(trace)
        ctl.log("initial", config=DEFAULT, response=response)
        try:
            ctl.run()
        except Horizon:
            pass
        except BaseException:
            io.stop.set()
            raise
        finally:
            io.finish()
        sections = []
        switches = [
            (e.get("ack", e["t"]), e["config"])
            for e in map(json.loads, (root / "events.jsonl").read_text().splitlines())
            if e["event"] in {"switch", "restart"}
        ]
        for tag, begin, end in (("A", 0, 720), ("B", 720, 1440)):
            points = [begin, *(t for t, _ in switches if begin < t < end), end]
            for left, right in zip(points, points[1:]):
                v = io.view(((left, right),))
                if not v:
                    continue
                cfg = next((c for t, c in reversed(switches) if t <= left), DEFAULT)
                sections.append(
                    dict(regime=tag, begin=left, end=right, config=cfg, **v["e"])
                )
        summary = dict(
            mode=agent.mode,
            slo_ms=a.slo_ms,
            model=agent.model if agent.mode == "gpt" else None,
            planned=n,
            successful=io.success,
            failed=io.failed,
            admitted=len(io.obs.admitted),
            finished=len(io.obs.finished),
            missing_lifecycle=sorted(set(io.obs.requests) - set(io.obs.finished)),
            restarts=server.generation - 1,
            trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
            sections=sections,
        )
        (root / "summary.json").write_text(json.dumps(summary, indent=2))
        from .report import render

        render(root)
        if io.success != n or io.failed or summary["missing_lifecycle"]:
            raise RuntimeError("request integrity failed")
        print(root, flush=True)
    finally:
        server.stop()


if __name__ == "__main__":
    main()
