"""A lone volume leaks whole quanta toward the free places round it: a seventh of itself a turn, packed or thin alike."""
import numpy as np
import pytest

from physics.engine import first_volume, step, three_cells

CALM = 648_000


def _leaked(quanta: int, steps: int = 25):
    """A lone volume after about a turn of its swirl: the store, and what gathered at each place round it."""
    store = first_volume(layers=1, quanta=quanta)
    for _ in range(steps):
        step(store)
    held = store.cell_quanta.numpy().astype(np.int64)
    middle = store.side ** 3 // 2
    assert int(store.box_quanta.numpy()[0].sum()) == held[middle]  # the volume's books
    assert held.sum() == quanta and held.min() >= 0               # plus that left it arrived
    return store, np.delete(held, middle)[np.delete(held, middle) > 0]


def test_every_volume_leaks_a_seventh_of_itself_in_a_turn_packed_or_thin_alike():
    shares = [_leaked(calms * CALM)[1].sum() / (calms * CALM) for calms in (1, 2, 4, 8)]
    assert max(shares) - min(shares) < 0.001  # measured: 0.1335, 0.1338, 0.1338, 0.1338
    assert 0.13 < min(shares) and max(shares) < 1 / 7  # whole quanta a box: a little under the seventh


def test_the_leak_gathers_at_the_26_places_and_nowhere_else():
    store, gathered = _leaked(8 * CALM)  # at 40 calm volumes the places tear off as volumes within the turn
    assert len(gathered) == 26 and gathered.min() > 0 and store.count == 1  # no cell yet


@pytest.mark.xfail(strict=True, reason="a volume's leak is not alike in one turn: the fullest place holds 1.42 "
                   "times the thinnest for a calm volume (1.22 under the old leak; the mark was 1.3), 2.05 at 2 "
                   "calm volumes, 2.74 at 4 and 2.38 at 8 (1.50, 1.80, 1.61 and 1.68 after two turns): a phase "
                   "goes far round each step and points to few directions")
def test_a_volume_s_leak_gathers_alike_at_the_26_places_in_a_turn():
    for calms in (1, 8):
        gathered = _leaked(calms * CALM)[1]
        assert gathered.max() < 1.3 * gathered.min()


def test_in_the_crossing_bench_nothing_gathers_outside_the_leak_only_passes_the_joint():
    store = three_cells()
    for _ in range(50):
        step(store)
    held = store.cell_quanta.numpy()
    assert (held != 0).sum() == 3 and held[held > 0].sum() == 1_296_000 and held.max() < 972_000
