"""A universe grown 40 turns by proportion: the first volume leaks itself away, what leaks gets away, and no hole forms by gathering."""
import numpy as np
import pytest

from physics.engine import first_volume, step
from physics.engine.axiom_3_structure.definitions.places import steps_of
from physics.engine.axiom_6_limits.definitions.collapse_limit import LEAK_SHARE


@pytest.fixture(scope="module")
def grown_40_turns():
    """A universe stepped 1,000 times (40 s): the turn each layer came at, the strongest pull's share
    at each step, what the first volume held at each whole turn (calm volumes) and the collapses by then."""
    store, strongest, layers, first, fallen = first_volume(layers=7), [], [], [], []
    for _ in range(1000):
        step(store)
        strongest.append(float(store.cell_share.numpy().max()))
        out = np.abs(steps_of(store.own_cell.numpy()[:store.count], store.side) - store.side // 2).max() // 2
        if out > len(layers):
            layers.append(store.step / 25)
        if store.step % 25 == 0:
            first.append(int(store.cell_quanta.numpy()[store.side ** 3 // 2]) // 648_000)
            fallen.append(store.collapses)
    print(f"layers at {layers} turns; strongest pull's share {max(strongest):.2f}, after a turn "
          f"{max(strongest[25:]):.4f}; collapses {store.collapses}")
    print(f"the first volume at 1, 2, 4, 8, 40 turns: {[first[turn - 1] for turn in (1, 2, 4, 8, 40)]}")
    return np.array(strongest), layers, first, fallen


def test_growth_by_layers_still_happens(grown_40_turns):
    _strongest, layers, _first, _fallen = grown_40_turns
    assert len(layers) >= 5 and layers[0] < 1  # layers at 0.08, 0.84, 5.3, 15.0 and 30.6 turns, by the leak alone


def test_the_first_volume_sheds_about_a_seventh_of_itself_in_each_early_turn(grown_40_turns):
    _strongest, _layers, first, _fallen = grown_40_turns
    assert 1657 * 6 / 7 <= first[0] < 1657 * 0.88  # 1,437 after a turn: a seventh gone, a little come back
    assert first[1] < 0.88 * first[0] and first[3] < 1000  # 1,250 at two turns, 956 at four


def test_what_leaks_gets_away_and_the_first_volume_keeps_leaking(grown_40_turns):
    strongest, _layers, first, _fallen = grown_40_turns
    assert strongest[25:].max() < LEAK_SHARE > 10 * strongest[-25:].max()  # after the first turn none is past the limit: 0.091 at most, 0.008 in the last turn
    assert first[39] < 0.1 * first[7] and (np.diff(first) < 0).all()  # 582 at 8 turns, 53 at 40, less every turn


@pytest.mark.xfail(strict=True, reason="in the first turn volumes are past the limit at steps 2, 3, 4 and 23: "
                   "the pull's share is 7.99 on a volume one step old at an edge of the first volume (no cell "
                   "stands between them yet, the way counts 0.35 of its own width) and 0.145 on one of the "
                   "second layer; one joint collapses at step 3")
def test_no_volume_is_past_the_limit_while_the_universe_grows(grown_40_turns):
    strongest, _layers, _first, fallen = grown_40_turns
    assert strongest.max() < LEAK_SHARE and fallen[39] == 0


@pytest.mark.xfail(strict=True, reason="no joint collapses later, by energy gathering: the one collapse comes at "
                   "step 3 and none after; the energy spreads out instead (53, 639, 625, 229, 46 and 6 calm "
                   "volumes by layer at 40 turns, the fullest 19 volumes hold 35%)")
def test_a_joint_collapses_later_where_energy_gathers(grown_40_turns):
    _strongest, _layers, _first, fallen = grown_40_turns
    assert fallen[39] > fallen[9]
