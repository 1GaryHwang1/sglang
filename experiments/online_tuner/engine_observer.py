"""Passive, per-RID lifecycle events for the preemption guard denominator."""

import os
import time


def rank(waiting_queue):
    raise RuntimeError("measurement observer cannot be selected")


def initialize_policy():
    return open(os.environ["TUNER_LIFECYCLE"], "a", buffering=1)


def enable(req, policy_data):
    policy_data.write(f"+ {time.monotonic()} {req.rid}\n")


def on_preempt(req, policy_data):
    policy_data.write(f"r {time.monotonic()} {req.rid}\n")


def disable(req, policy_data):
    policy_data.write(f"- {time.monotonic()} {req.rid}\n")
