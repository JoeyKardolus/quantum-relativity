"""Collapse limit: where the pull draws a volume's energy faster than it can leak away.

The law, by proportion (owner, 2026-11-23). Every volume leaks one seventh of what it holds
a turn (`LEAK_SHARE`). The pull on a volume is a share too (`cell_share`): every other
volume's share of all the energy, over the square of its distance. A volume is past the
limit where the pull's share is at least the leak's: what leaks there cannot get away.
That is a black hole, and no number is set for it.

The same limit is used twice, with no second rule: a joint whose two volumes are both past
it has nothing left to hold apart and collapses (`collapse.py`), and out of a volume past
it nothing leaves, by the leak or by the crossing. The first volume, alone, has no other
volume to pull on it, so it leaks: a universe can always begin.

The top speed is one speed for the whole universe, `TOP_SPEED` calm lengths a turn of a
calm swirl: how fast the pull travels and the fastest a fluid crosses. Chosen before any
run, 110; the fit may search it.
"""
from physics.engine.axiom_4_crossing.definitions.leak_share import LEAK_SHARE

TOP_SPEED = 110.0


def past_limit(share):
    """Whether the pull's share `share` is past the limit: at least the leak's."""
    return share >= LEAK_SHARE
