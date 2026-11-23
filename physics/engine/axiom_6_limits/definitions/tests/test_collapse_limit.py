"""The limit is where the pull's share passes the leak's, one mark for the whole universe."""
import numpy as np

from physics.engine.axiom_6_limits.definitions.collapse_limit import LEAK_SHARE, past_limit


def test_a_volume_is_past_the_limit_where_the_pulls_share_is_at_least_the_leaks():
    assert past_limit(LEAK_SHARE) and not past_limit(0.999 * LEAK_SHARE)
    shares = np.array([0.0, 0.01, 0.1428, 1 / 7, 3.0])  # alone; far off; just under; the edge; beside a hole
    assert past_limit(shares).tolist() == [False, False, False, True, True]


def test_a_volume_alone_is_never_past_the_limit_whatever_it_holds():
    assert not past_limit(0.0)  # nothing else pulls on the first volume: a universe can always begin
