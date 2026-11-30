"""Durable storage (survives crashes) and one-shot fault injection."""
from __future__ import annotations


class Crash(Exception):
    """Kills the executor process. Disk and Sink survive; memory does not."""


class FaultInjector:
    """One-shot faults, shared across executor incarnations."""

    def __init__(self):
        self._crash_at = {}   # checkpoint phase -> ckpt_id to fire on
        self._lost_acks = set()

    def arm_crash(self, phase, ckpt_id):
        self._crash_at[phase] = ckpt_id

    def arm_lost_ack(self, seq):
        self._lost_acks.add(seq)

    def check(self, phase, ckpt_id):
        if self._crash_at.get(phase) == ckpt_id:
            del self._crash_at[phase]
            raise Crash(f"{phase} @ ckpt {ckpt_id}")

    def drop_ack(self, seq):
        """Returns True (once) if the ack for `seq` is lost in transit."""
        if seq in self._lost_acks:
            self._lost_acks.discard(seq)
            return True
        return False


class Disk:
    """Files plus an append-only cold changelog, with IO accounting.

    `files` holds snapshots and commit records; `cold_log` is the hybrid
    strategy's durable increment log for cold keys.
    """

    def __init__(self):
        self.files = {}
        self.cold_log = []
        self.ckpt_entries_written = 0    # full-state / hot-snapshot entries
        self.cold_entries_written = 0    # incremental cold deltas appended
        self.entries_read = 0            # reads during recovery

    @staticmethod
    def _n(payload):
        return len(payload) if hasattr(payload, "__len__") else 1

    def put(self, name, payload, entries=None, control=False):
        self.files[name] = payload
        if not control:
            self.ckpt_entries_written += self._n(payload) if entries is None else entries

    def get(self, name, entries=None):
        payload = self.files[name]
        self.entries_read += self._n(payload) if entries is None else entries
        return payload

    def has(self, name):
        return name in self.files

    # ---- cold changelog (hybrid strategy only) ----

    def append_cold(self, key, delta):
        self.cold_log.append((key, delta))
        self.cold_entries_written += 1

    def truncate_cold(self, n):
        """Drop the uncommitted tail beyond entry n on recovery."""
        del self.cold_log[n:]

    def read_cold(self, n):
        self.entries_read += n
        return self.cold_log[:n]
