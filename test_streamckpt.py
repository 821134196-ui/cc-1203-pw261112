"""Unit tests for the checkpointing executor. Run: python3 -m unittest -v"""
import unittest

from streamckpt.model import (make_workload, classify_hot, reference_run,
                              reference_state_at)
from streamckpt.storage import Disk, FaultInjector, Crash
from streamckpt.sink import Sink
from streamckpt.executor import Executor, bootstrap, MONOLITHIC, HYBRID

RECORDS = make_workload(1200, 40, seed=3)
HOT = classify_hot(RECORDS, 5)
INTERVAL = 100
REFERENCE = reference_run(RECORDS)


def fresh(mode):
    disk, sink, faults = Disk(), Sink(), FaultInjector()
    bootstrap(disk, mode)
    return disk, sink, faults


class TestNoFailure(unittest.TestCase):
    def test_clean_run_matches_reference(self):
        for mode in (MONOLITHIC, HYBRID):
            disk, sink, faults = fresh(mode)
            Executor(disk, sink, faults, mode, HOT, INTERVAL).run(RECORDS)
            self.assertEqual(sink.committed_stream(), REFERENCE, mode)
            self.assertEqual(sink.dedup_dropped, 0, mode)


class TestMidCheckpointCrash(unittest.TestCase):
    def run_crash(self, mode, crash_ckpt=8):
        disk, sink, faults = fresh(mode)
        phase = "after_hot_write" if mode == HYBRID else "after_state_write"
        faults.arm_crash(phase, crash_ckpt)
        horizon = crash_ckpt * INTERVAL
        with self.assertRaises(Crash):
            Executor(disk, sink, faults, mode, HOT, INTERVAL).run(RECORDS)
        proc = Executor(disk, sink, faults, mode, HOT, INTERVAL)
        proc.recover(horizon)
        return disk, sink, proc, horizon

    def test_partial_checkpoint_is_invisible(self):
        for mode in (MONOLITHIC, HYBRID):
            disk, sink, proc, horizon = self.run_crash(mode)
            partial = f"hot_8" if mode == HYBRID else f"snap_8"
            self.assertTrue(disk.has(partial), mode)          # state part written
            self.assertFalse(disk.has("commit_8"), mode)      # commit never happened
            self.assertEqual(disk.get("last_commit", entries=1), 7, mode)
            self.assertEqual(proc.next_seq, 700, mode)        # boundary = ckpt 7

    def test_restored_boundary_is_consistent(self):
        for mode in (MONOLITHIC, HYBRID):
            _, _, proc, _ = self.run_crash(mode)
            # state, read offset and ack mark all describe offset 700
            self.assertEqual(proc.state, reference_state_at(RECORDS, 700), mode)
            self.assertEqual(proc.next_seq, 700, mode)
            self.assertEqual(proc.ack_mark, 699, mode)

    def test_hybrid_truncates_uncommitted_cold_tail(self):
        disk, _, proc, _ = self.run_crash(HYBRID)
        commit = disk.get("commit_7", entries=1)
        self.assertEqual(len(disk.cold_log), commit["cold_len"])

    def test_output_has_no_duplicates_after_recovery(self):
        for mode in (MONOLITHIC, HYBRID):
            _, sink, proc, _ = self.run_crash(mode)
            proc.run(RECORDS)
            self.assertEqual(sink.committed_stream(), REFERENCE, mode)
            self.assertGreater(sink.dedup_dropped, 0, mode)   # replay really happened
            self.assertEqual(len(sink.outputs), len(RECORDS), mode)


class TestLostAck(unittest.TestCase):
    def test_lost_ack_is_absorbed_without_duplicate_output(self):
        for mode in (MONOLITHIC, HYBRID):
            disk, sink, faults = fresh(mode)
            phase = "after_hot_write" if mode == HYBRID else "after_state_write"
            faults.arm_crash(phase, 8)
            faults.arm_lost_ack(750)          # inside the uncommitted window
            with self.assertRaises(Crash):
                Executor(disk, sink, faults, mode, HOT, INTERVAL).run(RECORDS)
            proc = Executor(disk, sink, faults, mode, HOT, INTERVAL)
            proc.recover(800)
            self.assertLess(proc.ack_mark, 750, mode)  # lost ack kept the mark back
            proc.run(RECORDS)
            self.assertEqual(sink.committed_stream(), REFERENCE, mode)
            self.assertEqual(proc.ack_mark, len(RECORDS) - 1, mode)  # mark caught up

    def test_divergent_recompute_is_rejected(self):
        sink = Sink()
        sink.receive(5, "k", 10)
        sink.receive(5, "k", 10)              # same value: dedup absorbs it
        self.assertEqual(sink.dedup_dropped, 1)
        with self.assertRaises(AssertionError):
            sink.receive(5, "k", 11)          # different value: inconsistent state


if __name__ == "__main__":
    unittest.main()
