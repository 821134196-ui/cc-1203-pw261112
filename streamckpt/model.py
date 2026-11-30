"""Records, workload generation, cost model, and the sequential reference."""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Record:
    seq: int          # source offset / output sequence number (1 record -> 1 output)
    key: str
    delta: int


@dataclass(frozen=True)
class Costs:
    """Abstract time units for the recovery wait-time model."""
    read_entry: float = 1.0      # read one state/log entry from durable storage
    process_record: float = 1.0  # apply one input record (state update)
    send_output: float = 0.5     # emit one output to the sink


def make_workload(n_records=5000, n_keys=200, seed=7, skew=1.2):
    """Zipf-skewed key stream so the hot/cold split is meaningful."""
    rng = random.Random(seed)
    keys = [f"k{i:03d}" for i in range(n_keys)]
    weights = [1.0 / (rank + 1) ** skew for rank in range(n_keys)]
    return [
        Record(seq, rng.choices(keys, weights)[0], rng.randint(1, 5))
        for seq in range(n_records)
    ]


def classify_hot(records, n_hot):
    """Profile pass: the n_hot most frequent keys are 'hot', the rest 'cold'."""
    freq = {}
    for r in records:
        freq[r.key] = freq.get(r.key, 0) + 1
    return frozenset(sorted(freq, key=lambda k: -freq[k])[:n_hot])


def reference_run(records):
    """Sequential, failure-free reference model: the ground-truth output stream.

    Output i is (seq, key, running_sum_for_key) after applying record i.
    """
    state = {}
    out = []
    for r in records:
        state[r.key] = state.get(r.key, 0) + r.delta
        out.append((r.seq, r.key, state[r.key]))
    return out


def reference_state_at(records, offset):
    """Reference keyed state after applying the first `offset` records."""
    state = {}
    for r in records[:offset]:
        state[r.key] = state.get(r.key, 0) + r.delta
    return state
