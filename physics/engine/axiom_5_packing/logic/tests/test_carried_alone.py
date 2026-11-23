"""The same line: a lone fuller volume stays, one set going is cut short; the crossing alone keeps a steady pace and books the flow."""
import numpy as np
import pytest

from physics.engine import step
from physics.engine.axiom_1_energy.logic.flow_inside import flow_inside
from physics.engine.axiom_4_crossing.logic.cross import cross
from physics.engine.axiom_5_packing.logic.lumps import FULLER
from physics.engine.axiom_5_packing.logic.line import VOLUMES
from physics.engine.axiom_5_packing.logic.tests.test_carried import CALM, _at, _held, _line, _turns


def test_a_lone_fuller_volume_stays_put():
    store, cells = _line((7,))
    start = _at(store, cells)
    _turns(store, 4)
    assert abs(_at(store, cells) - start) < 0.5  # 0.17 calm lengths toward the middle in 4 turns; 2.14 before, so it now holds


@pytest.mark.xfail(strict=True, reason="a fuller volume set going at a calm length a turn goes from volume 1 to volume 5 "
                   "in 8 turns (2, 3, 3, 4, 4, 5, 5 after the first) and thins as it goes: its fullest volume holds "
                   "2.57 after a turn and 2.03 at the least, and 2.3 is the mark for a body")
def test_a_fuller_volume_set_going_coasts_across_the_cells_as_a_body():
    store, cells = _line((1,), going=1.0)  # a calm length a turn of a calm swirl: the units' own speed
    peaks = []
    for _ in range(8):
        _turns(store, 1, step)
        peaks.append(_held(store, cells))
    place = [int(np.argmax(one)) for one in peaks]
    assert place == sorted(place) and place[-1] >= 6  # it gets on, six volumes at least
    assert min(one.max() for one in peaks) > 2.3  # it stays a body


def test_with_the_crossing_alone_the_pace_is_steady_and_the_flow_is_kept_to_the_whole_number():
    store, cells = _line((1,), going=1.0)
    at = []
    for _ in range(6):
        _turns(store, 1, lambda one: (flow_inside(one), cross(one)))
        at.append(float((np.clip(_held(store, cells) - 1, 0, None) * np.arange(VOLUMES)).sum() / 3))
        assert store.cell_flow.numpy()[:, 1].sum() == FULLER * CALM  # friction holds energy back, the flow goes on
    assert np.all(np.diff(at) > 0.35) and np.all(np.diff(at) < 0.7)  # 0.57, 0.55, 0.53, 0.54, 0.55 a turn after the first
