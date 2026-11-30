"""Idempotent downstream sink with acknowledgements."""
from __future__ import annotations


class Sink:
    """Durable, idempotent sink.

    Dedups by output seq: a re-delivered seq carrying the *same* value is
    dropped and re-acked (this is what absorbs a lost ack plus replay).
    A re-delivered seq carrying a *different* value means the executor
    recomputed from an inconsistent boundary -- a hard correctness error.
    """

    def __init__(self):
        self.outputs = {}        # seq -> (key, value), durable
        self.received_total = 0  # including duplicates
        self.dedup_dropped = 0   # duplicates absorbed

    def receive(self, seq, key, value):
        self.received_total += 1
        prev = self.outputs.get(seq)
        if prev is not None:
            if prev != (key, value):
                raise AssertionError(
                    f"seq {seq} recomputed to a different value: {prev} -> {(key, value)}"
                )
            self.dedup_dropped += 1
        else:
            self.outputs[seq] = (key, value)

    def committed_stream(self):
        """The downstream-visible result, in seq order, each seq exactly once."""
        return [(seq, *self.outputs[seq]) for seq in sorted(self.outputs)]
