"""Experiment: mid-checkpoint crash + lost downstream ack, under both
checkpointing strategies. Compares replay length / recovery wait, and
verifies exactly-once output against a sequential reference model.

Run:  python3 compare_checkpoints.py
"""
from __future__ import annotations

from streamckpt.model import (make_workload, classify_hot, reference_run,
                              reference_state_at)
from streamckpt.storage import Disk, FaultInjector, Crash
from streamckpt.sink import Sink
from streamckpt.executor import Executor, bootstrap, MONOLITHIC, HYBRID

N_RECORDS = 5000
N_KEYS = 200
N_HOT = 10
CKPT_INTERVAL = 250
CRASH_CKPT = 15                 # crash during the checkpoint at offset 3750
LOST_ACK_SEQ = 3700             # inside the uncommitted window (3500, 3750)


def run_scenario(mode, records, hot_keys):
    disk, sink, faults = Disk(), Sink(), FaultInjector()
    bootstrap(disk, mode)
    phase = "after_hot_write" if mode == HYBRID else "after_state_write"
    faults.arm_crash(phase, CRASH_CKPT)     # die after the state part is written,
    faults.arm_lost_ack(LOST_ACK_SEQ)       # before the commit record exists

    crash_horizon = CRASH_CKPT * CKPT_INTERVAL
    proc1 = Executor(disk, sink, faults, mode, hot_keys, CKPT_INTERVAL)
    try:
        proc1.run(records)
    except Crash:
        pass
    else:
        raise AssertionError("fault did not fire")

    # The state part of ckpt N exists, but its commit does not: the partial
    # checkpoint must be invisible to recovery.
    partial = f"hot_{CRASH_CKPT}" if mode == HYBRID else f"snap_{CRASH_CKPT}"
    assert disk.has(partial), "crash landed before the state write?"
    assert not disk.has(f"commit_{CRASH_CKPT}"), "partial checkpoint got committed?"
    assert disk.get("last_commit", entries=1) == CRASH_CKPT - 1

    # Fresh process on the same disk: recover the last committed boundary.
    proc2 = Executor(disk, sink, faults, mode, hot_keys, CKPT_INTERVAL)
    proc2.recover(crash_horizon)
    restored_state, restored_offset = dict(proc2.state), proc2.next_seq
    restored_mark = proc2.ack_mark
    proc2.run(records)

    return {
        "mode": mode,
        "disk": disk,
        "sink": sink,
        "proc": proc2,
        "restored_state": restored_state,
        "restored_offset": restored_offset,
        "restored_mark": restored_mark,
        "committed_offset": (CRASH_CKPT - 1) * CKPT_INTERVAL,
    }


def main():
    records = make_workload(N_RECORDS, N_KEYS)
    hot_keys = classify_hot(records, N_HOT)
    reference = reference_run(records)

    print(f"workload: {N_RECORDS} records, {N_KEYS} keys "
          f"({N_HOT} hot / {N_KEYS - N_HOT} cold), checkpoint every {CKPT_INTERVAL}")
    print(f"faults:   crash after state write of ckpt {CRASH_CKPT} "
          f"(offset {CRASH_CKPT * CKPT_INTERVAL}); ack for seq {LOST_ACK_SEQ} lost\n")

    rows = []
    for mode in (MONOLITHIC, HYBRID):
        r = run_scenario(mode, records, hot_keys)
        proc, sink, disk = r["proc"], r["sink"], r["disk"]

        # --- exactly-once verification against the sequential reference ---
        committed = sink.committed_stream()
        assert committed == reference, f"{mode}: output diverges from reference"
        assert len(committed) == N_RECORDS and sink.dedup_dropped > 0

        # --- recovery-boundary consistency: offset, state, ack mark agree ---
        boundary = r["committed_offset"]
        assert r["restored_offset"] == boundary
        assert r["restored_state"] == reference_state_at(records, boundary), \
            f"{mode}: restored state is not the reference state at offset {boundary}"
        assert r["restored_mark"] < boundary
        # everything the boundary claims as confirmed is really downstream
        assert all(seq in sink.outputs for seq in range(r["restored_mark"] + 1))

        rows.append({
            "mode": mode,
            "ckpt_full_entries": disk.ckpt_entries_written,
            "cold_delta_entries": disk.cold_entries_written,
            "restore_entries": proc.restore_entries,
            "input_replayed": proc.input_replayed,
            "resent_outputs": proc.resent_outputs,
            "dedup_dropped": sink.dedup_dropped,
            "recovery_wait": proc.recovery_wait(),
            "exactly_once": "PASS",
        })

    hdr = ["strategy", "ckpt full-write", "cold deltas", "restore read",
           "input replay", "outputs resent", "sink dedup", "recovery wait",
           "exactly-once"]
    print(f"{hdr[0]:<12} {hdr[1]:>15} {hdr[2]:>12} {hdr[3]:>12} {hdr[4]:>12} "
          f"{hdr[5]:>14} {hdr[6]:>10} {hdr[7]:>14} {hdr[8]:>13}")
    for row in rows:
        print(f"{row['mode']:<12} {row['ckpt_full_entries']:>15} "
              f"{row['cold_delta_entries']:>12} {row['restore_entries']:>12} "
              f"{row['input_replayed']:>12} {row['resent_outputs']:>14} "
              f"{row['dedup_dropped']:>10} {row['recovery_wait']:>14.1f} "
              f"{row['exactly_once']:>13}")

    mono, hyb = rows
    print(f"\nhybrid vs monolithic: steady-state writes "
          f"{mono['ckpt_full_entries']} -> {hyb['ckpt_full_entries'] + hyb['cold_delta_entries']} entries, "
          f"recovery wait x{hyb['recovery_wait'] / mono['recovery_wait']:.2f}")
    print("both strategies: output identical to the sequential reference, "
          "no seq emitted twice downstream")


if __name__ == "__main__":
    main()
