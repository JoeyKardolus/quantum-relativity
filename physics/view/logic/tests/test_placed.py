"""The picture's distances are the engine's: joined volumes are drawn as far apart as `apart` says."""
import numpy as np
import pytest

from physics.engine.axiom_3_structure.definitions.places import steps_of
from physics.view.logic.placed import placed, settle
from physics.view.logic.title_line import squeeze_read

NEAR = 0.5  # a joint's drawn length may be this share off the engine's (measured: 0.20 in the ball, 0.48 under the old leak)


def _settled(store, times: int = 60) -> tuple:
    """The grown patch, its middles settled `times` times from nothing, as the window does a frame."""
    middle = np.zeros((0, 3))
    for _ in range(times):
        middle = settle(store, middle)[0]
    return store, *settle(store, middle)


def test_centre_and_rim_joints_are_drawn_at_the_engine_s_distance_and_volumes_at_one_scale(grown_patch):
    store, middle, size, joints, volumes, apart = _settled(grown_patch)
    cell, before, after, _axis = joints.T
    drawn = np.linalg.norm(middle[after] - middle[before], axis=1) / apart
    out = np.abs(steps_of(cell, store.side) - store.side // 2).max(axis=1)
    centre, rim = out <= 2, out >= out.max() - 1
    assert out.max() >= 4 and centre.sum() > 20 and rim.sum() > 2  # two layers stand
    assert np.median(apart[centre]) < 0.85 * np.median(apart[rim])  # the engine: closer at the centre (4.5 and 65 calm lengths)
    for part in (centre, rim):
        assert abs(np.median(drawn[part]) - 1) < 0.15
    assert np.sqrt(np.mean((drawn - 1) ** 2)) < 0.2  # what the title calls "drawn off" (measured: 0.09)
    assert "red to red: centre" in squeeze_read(store, middle) and "drawn off" in squeeze_read(store, middle)
    shapes = placed(store, middle, size, joints, 7.0).numpy()
    own = store.own_cell.numpy()[:store.count]
    wide = shapes[np.isin(own, volumes), 1, 0] / size[own[np.isin(own, volumes)]]  # the ball's collapsed joint is no volume
    assert np.allclose(wide, 1 / 7.0, rtol=1e-5)  # every volume as wide as its size, one scale


def test_no_joint_is_drawn_more_than_half_off_the_engine_s_distance(grown_patch):
    _store, middle, _size, joints, _volumes, apart = _settled(grown_patch)
    _cell, before, after, _axis = joints.T
    assert np.abs(np.linalg.norm(middle[after] - middle[before], axis=1) / apart - 1).max() < NEAR


def test_a_joint_s_block_leans_from_the_one_of_its_volumes_to_the_other(grown_patch):
    store, middle, size, joints, _volumes, _apart = _settled(grown_patch)
    shapes = placed(store, middle, size, joints, 1.0).numpy()
    slot = np.full(len(size), -1)
    slot[store.own_cell.numpy()[:store.count]] = np.arange(store.count)
    cell, before, after, axis = joints[store.cell_quanta.numpy()[joints[:, 0]] < 0].T  # the collapsed one is drawn a ball
    lean = np.zeros((len(cell), 3))
    np.put_along_axis(lean, np.array([[1, 2], [0, 2], [0, 1]])[axis], shapes[slot[cell], 2, :2], 1)
    lean[np.arange(len(cell)), axis] = 1.0
    gap = middle[after] - middle[before]
    straight = gap[np.arange(len(cell)), axis] > 0.2 * np.linalg.norm(gap, axis=1)  # the rest are held from lying flat
    assert straight.mean() > 0.9 and np.allclose((lean * shapes[slot[cell], 1, :1])[straight], gap[straight], atol=1e-3)
    assert np.allclose(shapes[slot[cell], 2, 2], -1.0 - axis)
