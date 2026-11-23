"""The ball the engine grew (`ball.py`): half in its first volume, nearly all the rest in the 26 round it; that volume pulls hardest."""
import numpy as np

from physics.engine.axiom_3_structure.definitions.places import steps_of
from physics.engine.axiom_5_packing.logic.ball import PAIR, staged
from physics.engine.axiom_5_packing.logic.between import between, held_of, volumes_of
from physics.engine.axiom_5_packing.logic.weighed import volumes_held


def test_the_ball_holds_half_in_its_first_volume_and_nearly_all_the_rest_in_the_26_round_it(grown_patch):
    held = volumes_held(grown_patch) * (held_of(grown_patch)[::2, ::2, ::2] > 0)  # standing volumes only
    out = np.abs(np.indices(held.shape) - held.shape[0] // 2).max(axis=0)
    layer = [held[(out == one) & (held > 0)] for one in range(4)]
    print(f"the ball at {grown_patch.step / 25:.1f} turns: " + "; ".join(
        f"layer {one}: {len(has)} volumes, {has.sum():.2f} calm volumes, median {np.median(has):.3f}" for one, has in enumerate(layer)))
    assert 800 < layer[0][0] < 816 and 0.48 < layer[0][0] / held.sum() < 0.51  # 808 of 1,634 after 5.3 turns: it leaks a seventh a turn
    assert [len(one) for one in layer] == [1, 26, 90, 1]  # grown layer by layer, 118 volumes
    assert 0.45 < layer[1].sum() / held.sum() < 0.49 and layer[1].min() > 1  # the 26 hold 768: 1.8 to 105 each, median 12.7
    assert layer[2].sum() < 60 and np.median(layer[2]) < 0.2 and layer[3][0] < 0.2  # then thin: 57.8 in 90, median 0.14; one of 0.10


def test_the_first_volume_s_pull_on_a_region_is_16_times_the_other_region_s():
    store = staged(PAIR)
    held = held_of(store)
    cells = volumes_of(store, held)
    at = steps_of(cells, store.side) // 2 - store.side // 4
    apart = np.linalg.norm(between(held, steps_of(cells, store.side)), axis=2)
    here, first = np.flatnonzero((at == PAIR[1]).all(axis=1))[0], np.flatnonzero((at == 0).all(axis=1))[0]
    other = np.flatnonzero(np.abs(at - PAIR[0]).sum(axis=1) <= 1)
    energy = held[tuple(steps_of(cells, store.side).T)]
    by_first, by_other = energy[first] / apart[here, first] ** 2, (energy[other] / apart[here, other] ** 2).sum()
    print(f"pull on the region's middle: {by_first:.3f} by the first volume, {by_other:.2e} by the other region, "
          f"{apart[here, first]:.0f} and {apart[here, other].mean():.0f} calm lengths off")
    assert 12 * by_other < by_first < 20 * by_other  # 0.208 against 0.013, 62 and 129 calm lengths off; 16,000 times before
