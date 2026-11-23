"""What reading far volumes by groups leaves out in an uneven block of 512 volumes."""
import numpy as np
import pytest

from physics.engine.axiom_3_structure.logic.spare import spare
from physics.engine.axiom_5_packing.definitions.pull import REACH
from physics.engine.axiom_5_packing.logic.line import calm_block
from physics.engine.axiom_5_packing.logic.pull import pull


@pytest.fixture(scope="module")
def block():
    """An uneven block of 512 volumes held still: what reading by groups is off by on each volume, and its pull."""
    drawn = {}
    for near in (0, 1):
        store = calm_block((8, 8, 8), {(1, 2, 3): 4, (6, 5, 1): 9, (3, 3, 4): 0.3, (0, 7, 7): 20})
        store.near = near
        for _ in range(REACH):
            pull(store)
            store.step += 1
        drawn[near] = spare(store, "drawn", 0, None).numpy()
    return np.linalg.norm(drawn[1] - drawn[0], axis=1), np.linalg.norm(drawn[0], axis=1)


def test_in_an_uneven_block_of_512_volumes_groups_leave_out_under_a_hundredth_in_the_middle_volume(block):
    off, size = block
    assert off.max() > 0 and np.median(off / size) < 0.01  # 3.6e-03 of itself


@pytest.mark.xfail(strict=True, reason="the thin volume (0.3 of a calm one) now has the largest pull, 3.5 times the "
                   "next by its own width cubed, and groups leave out 2.4e-02 of it (4.7e-02 of itself at most on another)")
def test_in_an_uneven_block_of_512_volumes_groups_leave_out_under_a_hundredth_of_the_largest_pull(block):
    off, size = block
    assert off.max() < 0.01 * size.max()
