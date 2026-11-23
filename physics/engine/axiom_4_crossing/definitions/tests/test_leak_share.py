"""Every volume leaks a seventh of itself a turn; a phase points to each of the 26 directions alike."""
import numpy as np
import warp as wp

from physics.engine.axiom_3_structure.definitions.places import steps_of
from physics.engine.axiom_4_crossing.definitions.leak_share import LEAK_SHARE, pointed, toward
from physics.engine.axiom_6_limits.definitions.least_whirl import PARTS


def test_every_volume_leaks_one_of_its_seven_parts_a_turn():
    assert LEAK_SHARE == 1 / PARTS == 1 / 7  # itself and its six sides: no new number


@wp.kernel
def _picks(cell: wp.int32, side: wp.int32, found: wp.array(dtype=wp.int32)):
    points = pointed((wp.float64(wp.tid()) + wp.float64(0.5)) / wp.float64(2600.0))  # through a turn
    found[wp.tid()] = toward(cell, side, wp.int32(points[0]))
    if points[1] < wp.float64(0.0) or points[1] >= wp.float64(1.0):
        found[wp.tid()] = -7  # the rest of the turn's share must lie from 0 up to 1


def test_a_phase_going_round_points_to_each_of_the_26_places_round_a_volume_alike():
    side, middle, corner = 5, 62, 0
    found = wp.zeros(2600, dtype=wp.int32, device="cpu")
    wp.launch(_picks, dim=2600, inputs=[middle, side, found], device="cpu")
    places, times = np.unique(found.numpy(), return_counts=True)
    assert len(places) == 26 and (times == 100).all() and middle not in places
    assert (np.abs(steps_of(places, side) - 2).max(axis=1) == 2).all()  # two steps on: volumes' places
    wp.launch(_picks, dim=2600, inputs=[corner, side, found], device="cpu")
    assert (found.numpy() == -1).sum() == 1900  # 19 of 26 lie past the room's end
