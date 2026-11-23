"""The pull, pair by pair and by proportion: each volume toward the other by the other's share, late by the distance, and nothing of it is cut off."""
import numpy as np
import pytest

from physics.engine import line_cells, three_cells
from physics.engine.axiom_5_packing.logic.pull import pull
from physics.engine.axiom_6_limits.definitions.collapse_limit import TOP_SPEED

A, _JOINT, B = line_cells()
APART = 0.5 / 1.5 + 1 + 0.5 / 0.5  # A holds 1.5 calm volumes, B a half: two half widths and the joint
SHARES = np.array([0.5, 1.5]) / 2  # what pulls on A is B's share of all the energy, and on B A's


def _pulled(store, steps: int) -> np.ndarray:
    """A's and B's flow along the line after `steps` steps of the pull alone."""
    for _ in range(steps):
        pull(store)
        store.step += 1
    return store.cell_flow.numpy()[[A, B], 1]


def test_before_the_pull_has_had_a_step_to_arrive_there_is_none():
    store = three_cells()
    assert (_pulled(store, 1) == 0).all()
    assert (store.cell_share.numpy()[[A, B]] == 0).all()  # no share of a pull on either yet


def test_each_is_pulled_toward_the_other_by_its_share_over_the_distance_in_its_own_widths():
    store = three_cells()
    flow = _pulled(store, 2)  # the second step reads what the other held a step ago
    speed, widths = flow / [972_000, 324_000], np.array([1 / 1.5, 1 / 0.5])
    law = SHARES / APART ** 2 * widths ** 3 * [1, -1]  # 0.0136 and -1.102 calm lengths a turn, each turn
    assert np.allclose(speed, law * store.turn_per_step / (2 * np.pi), rtol=1e-3)
    assert np.allclose(store.cell_share.numpy()[[A, B]], SHARES / APART ** 2 * widths ** 2)  # 0.0204 and 0.551


@pytest.mark.xfail(strict=True, reason="by proportion the two do not gain alike: after one step of pull A gains "
                   "530 toward B and B 14,318 toward A (quanta times calm lengths a turn), 27 times as much")
def test_what_one_gains_toward_the_other_the_other_gains_back():
    flow = _pulled(three_cells(), 2)
    assert abs(int(flow.sum())) <= 1  # equal and opposite


def test_no_volume_pulls_itself_and_its_own_energy_sets_only_its_own_widths():
    assert (_pulled(three_cells(parts=(4, -2, 0)), 5) == 0).all()  # alone, with a joint: nothing moves it
    for own in (1.0, 2.0):  # calm volumes it holds; the other holds a half
        apart, share = 0.5 / own + 1 + 1, 0.5 / (own + 0.5)
        store = three_cells(parts=(int(2 * own), -2, 1))
        gained = _pulled(store, 5)[0] / (own * 648_000)  # 0.00856 and 0.00079: four steps have arrived
        law = share / apart ** 2 / own ** 3 * 4 * store.turn_per_step / (2 * np.pi)
        assert np.isclose(gained, law, rtol=2e-3)  # a whole quantum a step: a five hundredth at most


def test_the_flow_keeps_all_the_pull_gives_it_even_past_the_top_speed():
    store = three_cells(parts=(1, -2000, 40_000))  # half a calm volume, 20,000 a thin joint away
    speed = _pulled(store, 400)[0] / 324_000  # 399 steps have arrived, 0.32 calm lengths a turn each
    a_step = 1 / (1 + 0.001 + 0.000025) ** 2 / 0.5 ** 3 * store.turn_per_step / (2 * np.pi)  # its share is all but all
    assert speed > TOP_SPEED and np.isclose(speed, 399 * a_step, rtol=1e-3)  # 127.7: none cut off; the crossing holds the speed
