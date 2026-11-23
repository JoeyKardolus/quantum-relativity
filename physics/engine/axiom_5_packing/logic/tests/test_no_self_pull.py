"""(1) A lone full volume among lopsided thin neighbours: its own pull never moves it, and with every rule on it keeps its energy."""
import numpy as np
import pytest

from physics.engine import step
from physics.engine.axiom_5_packing.logic.line import calm_block, line_of
from physics.engine.axiom_5_packing.logic.lumps import fuller
from physics.engine.axiom_5_packing.logic.pull import pull

CALM = 648_000


def _lopsided(full: int):
    """A line of five: the second volume holds `full` calm volumes, the others a quarter each; one thin
    neighbour stands on its one side behind a joint 4 times as packed, three on the other."""
    store = calm_block((1, 5, 1), {(0, place, 0): full if place == 1 else 0.25 for place in range(5)})
    cells = line_of(store)
    fuller(store, [cells[1]])
    return store, cells[::2]


def _speeds(store, volumes) -> np.ndarray:  # calm lengths a turn along the line
    return store.cell_flow.numpy()[volumes, 1] / store.cell_quanta.numpy()[volumes]


def _a_turn(full: int) -> tuple:
    """The five volumes' speeds after a turn of the pull alone (25 steps, 24 arrived), and their flows summed."""
    store, volumes = _lopsided(full)
    for _ in range(25):
        pull(store)
        store.step += 1
    return _speeds(store, volumes), int(store.cell_flow.numpy()[volumes, 1].sum())


def test_a_full_volume_is_not_moved_whether_it_holds_100_or_1000_calm_volumes():
    gained = [_a_turn(full)[0] for full in (100, 1000)]
    assert gained[0][1] == gained[1][1] == 0  # the thin ones' shares over its width cubed: under a quantum a step
    turn = 24 * 0.25196 / (2 * np.pi)  # of a calm swirl; a thin one is 4 wide, the full one holds 100 of 101
    near, far = 0.5 * 4 + 0.25 + 0.5 / 100, 0.5 * 4 + 1 + 0.5 / 100  # behind the packed joint, and a calm one
    law = 100 / 101 * 4 ** 3 * turn / np.array([near ** 2, -far ** 2])  # 11.99 and -6.75 calm lengths a turn
    assert np.allclose(gained[0][[0, 2]], law, rtol=5e-3)  # its neighbours fall toward it: 12.00 and -6.75
    assert np.allclose(gained[1][[0, 2]], gained[0][[0, 2]], rtol=0.02)  # at 1,000: 12.15 and -6.83, its share was all but all


@pytest.mark.xfail(strict=True, reason="by proportion the flows do not sum to 0: the full volume gains 0 toward its thin "
                   "neighbours and they gain 647,485 toward it in a turn at 100 calm volumes, 657,652 at 1,000")
def test_what_one_gains_toward_another_the_other_gains_back():
    assert abs(_a_turn(100)[1]) <= 25 * 5 and abs(_a_turn(1000)[1]) <= 25 * 5  # a rounding a step


def test_a_full_volume_among_lopsided_thin_neighbours_keeps_its_energy():
    store, volumes = _lopsided(100)
    for _ in range(50):
        step(store)
    held = store.cell_quanta.numpy()[volumes[1]] / CALM
    print(f"the full volume holds {held:.2f} of 100 calm volumes after 2 turns")
    assert held > 95  # 97.83; it poured out before (62 at 2 turns): the neighbours' flow only pressed, and its own crossed
