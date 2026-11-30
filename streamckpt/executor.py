"""Stateful stream executor: monolithic vs hybrid checkpointing.

Recovery-boundary protocol (shared by both strategies):

  1. write the state part      (full snapshot | hot-key snapshot;
                                cold-key deltas flow to the changelog continuously)
  2. write the commit record   (source_offset, state_ref, cold_log_len, ack_mark)
     -- atomically, in one put; a crash before this point leaves the
        previous committed boundary fully intact.

Recovery restores all three components of the boundary from the last
commit, truncates the uncommitted cold-log tail, then replays the source
from the committed offset. Outputs at or below the restored ack watermark
are known to be confirmed downstream and are not re-sent; anything above
is re-sent and absorbed by the idempotent sink.
"""
from __future__ import annotations

from .model import Costs
from .storage import Crash  # noqa: F401  (re-exported for callers)

MONOLITHIC = "monolithic"
HYBRID = "hybrid"


def bootstrap(disk, mode):
    """Commit an empty checkpoint 0 so recovery always has a boundary."""
    if mode == HYBRID:
        disk.put("hot_0", {})
        disk.put("commit_0", {"offset": 0, "hot_ref": "hot_0",
                              "cold_len": 0, "ack_mark": -1}, entries=1)
    else:
        disk.put("snap_0", {})
        disk.put("commit_0", {"offset": 0, "snap_ref": "snap_0",
                              "ack_mark": -1}, entries=1)
    disk.put("last_commit", 0, entries=1)


class Executor:
    """One incarnation of the executor process.

    Everything held directly on this object is volatile: a Crash discards
    it, and a fresh Executor must recover() from Disk before running.
    """

    def __init__(self, disk, sink, faults, mode, hot_keys, ckpt_interval,
                 costs=Costs()):
        assert mode in (MONOLITHIC, HYBRID)
        self.disk = disk
        self.sink = sink
        self.faults = faults
        self.mode = mode
        self.hot_keys = hot_keys
        self.ckpt_interval = ckpt_interval
        self.costs = costs
        # volatile runtime state
        self.state = {}
        self.next_seq = 0
        self.ack_mark = -1            # highest contiguous acked output seq
        self._pending_acks = set()
        self.ckpt_id = 0
        # recovery metrics
        self.crash_horizon = 0        # next_seq reached before the crash
        self.input_replayed = 0       # source records reprocessed after recovery
        self.resent_outputs = 0       # outputs re-sent during replay
        self.restore_entries = 0      # durable entries read to rebuild state

    # ---- normal processing -------------------------------------------------

    def run(self, records):
        for i in range(self.next_seq, len(records)):
            self.process(records[i])
            if self.next_seq % self.ckpt_interval == 0:
                self.checkpoint()

    def process(self, rec):
        self.state[rec.key] = self.state.get(rec.key, 0) + rec.delta
        if self.mode == HYBRID and rec.key not in self.hot_keys:
            self.disk.append_cold(rec.key, rec.delta)   # cold keys: increments only
        if rec.seq > self.ack_mark:
            # seq <= ack_mark is already confirmed downstream: do not re-send.
            self.emit(rec.seq, rec.key, self.state[rec.key])
        if rec.seq < self.crash_horizon:
            self.input_replayed += 1
        self.next_seq = rec.seq + 1

    def emit(self, seq, key, value):
        if seq < self.crash_horizon:
            self.resent_outputs += 1
        self.sink.receive(seq, key, value)
        if not self.faults.drop_ack(seq):
            self._pending_acks.add(seq)
            while self.ack_mark + 1 in self._pending_acks:
                self.ack_mark += 1
                self._pending_acks.discard(self.ack_mark)

    # ---- checkpoint ----------------------------------------------------------

    def checkpoint(self):
        self.ckpt_id += 1
        if self.mode == HYBRID:
            # hot keys: periodic full rewrite
            hot = {k: self.state[k] for k in self.hot_keys if k in self.state}
            self.disk.put(f"hot_{self.ckpt_id}", hot)
            self.faults.check("after_hot_write", self.ckpt_id)
            commit = {"offset": self.next_seq,
                      "hot_ref": f"hot_{self.ckpt_id}",
                      "cold_len": len(self.disk.cold_log),
                      "ack_mark": self.ack_mark}
        else:
            # monolithic: whole state in one snapshot
            self.disk.put(f"snap_{self.ckpt_id}", dict(self.state))
            self.faults.check("after_state_write", self.ckpt_id)
            commit = {"offset": self.next_seq,
                      "snap_ref": f"snap_{self.ckpt_id}",
                      "ack_mark": self.ack_mark}
        # atomic commit of the recovery boundary: offset + state ref + ack mark
        self.disk.put(f"commit_{self.ckpt_id}", commit, entries=1)
        self.disk.put("last_commit", self.ckpt_id, entries=1)

    # ---- recovery ------------------------------------------------------------

    def recover(self, crash_horizon):
        """Restore the last committed boundary; discard anything uncommitted."""
        self.crash_horizon = crash_horizon
        before = self.disk.entries_read
        self.ckpt_id = self.disk.get("last_commit", entries=1)
        commit = self.disk.get(f"commit_{self.ckpt_id}", entries=1)
        if self.mode == HYBRID:
            hot = dict(self.disk.get(commit["hot_ref"]))
            # cold keys: replay only the committed prefix of the changelog
            cold = {}
            for k, d in self.disk.read_cold(commit["cold_len"]):
                cold[k] = cold.get(k, 0) + d
            self.disk.truncate_cold(commit["cold_len"])
            cold.update(hot)  # hot and cold key sets are disjoint
            self.state = cold
        else:
            self.state = dict(self.disk.get(commit["snap_ref"]))
        self.next_seq = commit["offset"]
        self.ack_mark = commit["ack_mark"]
        self._pending_acks = set()
        self.restore_entries = self.disk.entries_read - before

    # ---- metrics ---------------------------------------------------------------

    def recovery_wait(self):
        """Modelled downtime: restore + input replay + output resend."""
        c = self.costs
        return (self.restore_entries * c.read_entry
                + self.input_replayed * c.process_record
                + self.resent_outputs * c.send_output)
