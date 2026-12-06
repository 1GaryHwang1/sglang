"""Passive scheduler observations on the monotonic clock shared with the client."""

import os
import time


def rank(waiting_queue):
    raise RuntimeError("The measurement observer must never be selected")


def initialize_policy():
    log = open(os.environ["AA_EVENTS"], "x", buffering=65536)
    log.write(f"pid\t{time.perf_counter()}\t{os.getpid()}\n")
    return log


def enable(req, policy_data):
    policy_data.write(f"+\t{time.perf_counter()}\t{req.rid}\n")


def on_preempt(req, policy_data):
    policy_data.write(f"r\t{time.perf_counter()}\t{req.rid}\n")


def on_stop(reqs, batch, policy_data):
    # The post-settlement length identifies the token ordinal, including mixed rows.
    # Intermediate chunk-prefills can repeat the previous ordinal.
    stamp = time.perf_counter()
    rows = " ".join(f"{r.rid}:{len(r.output_ids)}" for r in reqs)
    policy_data.write(f"s\t{stamp}\t{rows}\n")


def disable(req, policy_data):
    policy_data.write(f"-\t{time.perf_counter()}\t{req.rid}\n")
    if req.rid == "aa-flush-observer":
        policy_data.flush()
