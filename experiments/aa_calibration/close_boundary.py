"""Issue the last same-policy control at the end of the 1200 s arrival horizon."""

import argparse
import json
import time
import urllib.request
from pathlib import Path

from prepare import DURATION
from traces import write


def close(folder):
    deadline = time.monotonic() + 4000
    while not (folder / "clock.json").exists():
        if time.monotonic() > deadline or (folder / "failure.json").exists():
            raise RuntimeError(f"Client did not start in {folder}")
        time.sleep(1)
    epoch = json.loads((folder / "clock.json").read_text())["epoch"]
    launch = json.loads((folder / "launch.json").read_text())
    policy = launch["config"]["policy"]
    while (left := epoch + DURATION - time.perf_counter()) > 0:
        if (folder / "failure.json").exists():
            raise RuntimeError(f"Run failed before closing boundary in {folder}")
        time.sleep(min(5, left))
    req = urllib.request.Request(
        f"http://127.0.0.1:{31870 + launch['gpu']}/schedule_policy_switch",
        data=json.dumps({"new_schedule_policy": policy}).encode(),
        headers={"Content-Type": "application/json"},
    )
    sent = time.perf_counter() - epoch
    with urllib.request.urlopen(req, timeout=30) as res:
        body = json.load(res)
    ack = time.perf_counter() - epoch
    write(
        folder / "closing_switch.json",
        dict(target=DURATION, sent=sent, ack=ack, body=body),
    )
    assert body["success"] and body["old_config"] == body["new_config"]
    assert body["new_schedule_policy"] == body["old_schedule_policy"] == policy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    for folder in parser.parse_args().folders:
        close(folder)
