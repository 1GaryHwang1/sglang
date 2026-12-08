"""Offline ingress-only projection of the tuner's two-window arrival trigger."""

import json
from math import hypot

from experiments.coupled_motivation.traces import write
from .observation import Observation, TRIGGER, shift, cosine

DIMENSIONS = (
    "log_rate",
    "log_mean_input",
    "s_cv_iat",
    "s_cv_input",
    "prefix_reuse",
    "s_hot_set",
)


def scan(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    state = Observation()
    output = {}
    for line in (directory / manifest["trace"]).open():
        row = json.loads(line)
        state.arrive(row["rid"], row["timestamp"] / 1000, row["input_ids"])
        output[row["rid"]] = row["output_length"]
    windows = []
    triggers = []
    anchor = previous = None
    for end in range(180, int(manifest["seconds"]) + 1, 180):
        start = end - 180
        view = state.view(((start, end),), end)
        phi = view["phi"]
        if anchor is None:
            anchor = phi
        vector = shift(anchor, phi, TRIGGER)
        if start < 300:
            vector = (*vector[:4], 0, 0)
        distance = hypot(*vector)
        direction = cosine(previous, vector) if previous is not None else 0
        fired = (
            previous is not None
            and min(hypot(*previous), distance) >= 1
            and direction >= 0.5
        )
        ids = [r for r in state.requests.values() if start <= r.start < end]
        row = dict(
            start=start,
            end=end,
            phi=phi,
            n=len(ids),
            mean_out=sum(output[r.rid] for r in ids) / len(ids),
            norm=distance,
            cosine=direction,
            dominant=DIMENSIONS[max(range(6), key=lambda i: abs(vector[i]))],
            trigger=fired,
        )
        windows.append(row)
        if fired:
            triggers.append(row)
            anchor = phi
            previous = None
        else:
            previous = vector
    result = dict(
        windows=windows,
        triggers=triggers,
        theta=TRIGGER,
        coordinates=DIMENSIONS,
        window_seconds=180,
        anchor="first window, reset on confirmed change; arrival-only projection",
    )
    write(directory / "drift.json", result)
    return result
