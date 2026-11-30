"""Stateful stream executor with comparable checkpointing strategies.

Two strategies share one recovery-boundary protocol:

- monolithic: every checkpoint writes the full keyed state;
- hybrid: hot keys are rewritten in full each checkpoint, cold keys only
  append deltas to a changelog.

A checkpoint commits (source read offset, state reference, downstream ack
watermark) atomically -- the three always describe the same boundary.
"""
