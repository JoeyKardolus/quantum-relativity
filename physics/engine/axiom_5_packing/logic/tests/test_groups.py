"""The card's pull against the law read pair by pair on the host, and what reading the ball's far volumes by groups leaves out."""
import numpy as np
import pytest

from physics.engine import first_volume, step
from physics.engine.axiom_3_structure.logic.spare import spare
from physics.engine.axiom_5_packing.definitions.groups import wide_of
from physics.engine.axiom_5_packing.definitions.pull import REACH
from physics.engine.axiom_5_packing.logic.pairs import pulls
from physics.engine.axiom_5_packing.logic.pull import pull
from physics.engine.axiom_5_packing.logic.staging import copy_of


def _held_still(grown_patch, near: int) -> tuple:
    """The ball held still until every pull has arrived, read with `near`: the pull's shares and the pulls on its volumes."""
    store = copy_of(grown_patch)
    store.near, store.cell_past = near, None
    for _ in range(REACH):
        pull(store)
        store.step += 1
    return store, store.cell_share.numpy(), spare(store, "drawn", wide_of(store.side) ** 3, None).numpy()


@pytest.fixture(scope="module")
def read(grown_patch):
    """The ball's pull read on the host pair by pair, and on the card with `near` 0, 1 and 2."""
    store, share, drawn = _held_still(grown_patch, 0)
    cells, host_share, host_drawn = pulls(store)
    at = np.stack(np.unravel_index(cells, (store.side,) * 3), axis=-1) // 2
    column = np.ravel_multi_index(tuple(at.T), (wide_of(store.side),) * 3)
    by = {near: _held_still(grown_patch, near)[1:] for near in (1, 2)}
    return cells, column, (host_share, host_drawn), (share, drawn), by


def test_all_pairs_on_the_card_is_the_host_s_pair_by_pair_pull(read):
    cells, column, (host_share, host_drawn), (share, drawn), _by = read
    off_share = np.abs(share[cells] / host_share - 1).max()
    off_drawn = (np.linalg.norm(drawn[column] - host_drawn, axis=1) / np.linalg.norm(host_drawn, axis=1)).max()
    print(f"{len(cells)} volumes: the share is off by {off_share:.1e} of itself at most, the pull by {off_drawn:.1e}")
    assert len(cells) > 100 and off_share < 1e-6 and off_drawn < 1e-9  # 118: 5.4e-08, a 32-bit share; 9.0e-16, the sums' order
    assert np.isfinite(host_drawn).all() and (host_share > 0).all()  # shares 3.9e-08 to 0.018: none past the leak's seventh


def test_reading_far_volumes_by_groups_leaves_out_little(read):
    cells, column, _host, (share, drawn), by = read
    worst = {}
    for near, (grouped_share, grouped_drawn) in by.items():
        off = np.linalg.norm(grouped_drawn[column] - drawn[column], axis=1) / np.linalg.norm(drawn[column], axis=1)
        worst[near] = (float(off.max()), float(np.median(off)), float(np.abs(grouped_share[cells] / share[cells] - 1).max()))
        print(f"near {near}: the pull is off by {worst[near][0]:.1e} of itself at most, {worst[near][1]:.1e} in the "
              f"middle volume; the share by {worst[near][2]:.1e}")
    assert worst[1][0] < 1e-2 and worst[1][2] < 1e-2  # 8.3e-03 and 8.3e-03: the first volume holds half of it, not nearly all
    assert worst[1][1] < 1e-3  # 1.7e-04 in the middle volume
    assert worst[2][0] < 1e-12  # 6.3e-16, the sums' order: with two groups near, every volume is read by itself


def test_a_universe_grown_reading_by_groups_keeps_its_books_and_repeats():
    runs = [first_volume(layers=7, near=1) for _ in range(2)]
    for _ in range(120):
        for store in runs:
            step(store)
    store, held = runs[0], runs[0].cell_quanta.numpy()
    own = store.own_cell.numpy()[:store.count]
    assert store.count > 27 and (store.box_quanta.numpy()[:store.count].astype(np.int64).sum(axis=1) == held[own]).all()
    assert held[held > 0].sum() - held[held < 0].sum() - store.cell_made.numpy().sum() == 2 ** 30
    assert np.array_equal(held, runs[1].cell_quanta.numpy())
    assert np.array_equal(store.box_quanta.numpy(), runs[1].box_quanta.numpy())
