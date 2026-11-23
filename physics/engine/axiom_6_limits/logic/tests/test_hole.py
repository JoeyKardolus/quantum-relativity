"""A packed region does not give way by proportion: nothing pulls a packed volume past the limit, and it leaks away."""
import numpy as np
import pytest

import physics.engine as engine
from physics.engine import step
from physics.engine.axiom_3_structure.definitions.places import steps_of
from physics.engine.axiom_3_structure.logic.first_volume import FIRST_QUANTA
from physics.engine.axiom_5_packing.logic.lumps import region
from physics.engine.axiom_5_packing.logic.squeeze import squeeze
from physics.engine.axiom_5_packing.logic.staging import copy_of, packed
from physics.engine.axiom_6_limits.definitions.collapse_limit import LEAK_SHARE


def _apart(store) -> dict:
    """How far apart the two volumes of each joint stand, for the joints 2 to 4 steps from the middle."""
    squeeze(store)
    own, felt = store.own_cell.numpy()[:store.count], store.own_squeeze.numpy()[:store.count, 2]
    out = np.abs(steps_of(own, store.side) - store.side // 2).max(axis=1)
    return {int(cell): far for cell, far, steps in zip(own, felt, out) if far > 0 and 2 <= steps <= 4}


@pytest.fixture(scope="module")
def packed_middle(grown_patch):
    """The patch with the first volume and the six at its sides packed, 60 steps on; the same
    packing beside it, not yet run; what the region held and how many joints had fallen, step by step."""
    store = copy_of(grown_patch)
    middle = region(store, (0, 0, 0))
    packed(store, middle, FIRST_QUANTA)
    plain = copy_of(store)
    joints = [(middle[0] + cell) // 2 for cell in middle[1:]]
    inside, fallen = [], []
    for _ in range(60):
        step(store)
        held = store.cell_quanta.numpy()
        inside.append(int(held[middle].sum() + held[joints].clip(0).sum()))
        fallen.append(store.collapses - grown_patch.collapses)  # the ball brings one collapse of its own
    return store, plain, middle, joints, np.array(inside), np.array(fallen)


def test_a_packed_region_does_not_collapse_and_leaks_away(packed_middle):
    store, _plain, middle, joints, inside, fallen = packed_middle
    # a packed volume is narrow, so every other volume stands far off counted in its own widths: the pull's
    # share on the seven is 2e-8 against the leak's 0.143, and no volume anywhere is past the limit (0.015)
    assert fallen[-1] == 0 and (store.cell_quanta.numpy()[joints] < 0).all()
    assert store.cell_share.numpy()[middle].max() < 1e-6 and store.cell_share.numpy().max() < LEAK_SHARE
    assert (np.diff(inside) < 0).all() and 0.75 < inside[-1] / inside[0] < 0.85  # 11,552 to 9,238 calm volumes in 2.4 turns


@pytest.mark.xfail(strict=True, reason="a packed middle does not collapse by proportion: no joint falls in 60 steps, "
                   "the pull's share on the seven packed volumes is 2e-8 (the limit is 0.143) and they leak from "
                   "11,552 to 9,238 calm volumes; under the old limit 54 joints fell at step 3 and nothing left")
def test_a_packed_region_collapses_stays_small_and_keeps_its_energy(packed_middle):
    store, _plain, middle, joints, inside, fallen = packed_middle
    fell = int(np.argmax(fallen > 0)) + 1
    assert fallen[-1] > 0 and fell < 26 and (store.cell_quanta.numpy()[joints] > 0).all()  # 3 steps on: each one's pull is a step late
    assert fallen[fell + 10] == fallen[-1] < 60 and (store.cell_share.numpy()[middle] >= LEAK_SHARE).all()
    kept = inside[fell + 10:]
    assert (np.diff(kept) >= 0).all() and kept[-1] > kept[0]  # nothing leaves; it takes in


@pytest.mark.xfail(strict=True, reason="not measured: the packed middle does not collapse, so there is no collapse "
                   "to compare the grid beyond with (under the old limit one distance of 249 differed by 2.2%, the mark 2%)")
def test_a_collapse_leaves_the_grid_beyond_as_it_was(packed_middle, monkeypatch):
    store, plain, _middle, _joints, _inside, fallen = packed_middle
    assert fallen[-1] > 0  # a collapse to compare
    plain = copy_of(plain)
    monkeypatch.setattr(engine, "collapse", lambda store: None)
    for _ in range(60):
        step(plain)
    with_it, without = _apart(store), _apart(plain)
    changed = np.array([with_it[cell] / without[cell] - 1 for cell in with_it])
    assert len(changed) > 200 and np.abs(changed).max() < 0.02
