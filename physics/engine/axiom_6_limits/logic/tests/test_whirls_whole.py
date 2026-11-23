"""Whether the volumes stay whirls as the universe grows: by their quanta, and by their whole turns."""
import pytest

from physics.engine import first_volume, step
from physics.engine.axiom_2_swirls.logic.read_swirl import whole_turns
from physics.engine.axiom_6_limits.definitions.least_whirl import least_whirl
from physics.engine.axiom_6_limits.logic.tests.test_grow import _grown

grown = pytest.fixture(scope="module")(lambda: _grown())


def _whole(store) -> list:
    """For each own volume: whether its fluid winds its whirl's whole turn in all three rings."""
    held = store.cell_quanta.numpy()[store.own_cell.numpy()[:store.count]]
    phase = store.box_phase.numpy()
    return [all(whole_turns(phase[slot], ring) == -1 for ring in range(3))
            for slot in range(store.count) if held[slot] > 0]


def test_the_leaking_volume_and_the_volumes_torn_off_it_are_whole_whirls_when_they_form():
    store = first_volume(layers=2)
    while store.count == 1:
        step(store)
    print(f"the first volumes tear off at step {store.step}")
    assert all(_whole(store)) and store.step == 2  # a seventh a turn tears volumes off at once: 6 of them, with 4 joints


# The mark is every volume: axiom 2, cells are swirls. Kept now, but over a short while: by proportion the
# layers come fast, so two layers stand at 0.84 turns and three at 5.3 (18 and 108 turns before, when 84 of
# 111 volumes were whole). Further out is not measured under this leak.
def test_every_volume_is_a_whole_whirl_at_two_layers_and_at_three(grown, grown_patch):
    assert all(_whole(grown[0])) and len(_whole(grown[0])) > 27  # 28 of 28 at step 21
    whole = _whole(grown_patch)
    print(f"whole whirls at three layers, step {grown_patch.step}: {sum(whole)} of {len(whole)} volumes")
    assert all(whole) and len(whole) > 100  # 118 of 118 volumes at step 133, and the one collapsed joint


def test_the_leak_never_takes_a_volume_below_a_whirl_s_least_through_two_layers(grown):
    store, seen = grown
    print(f"the least a volume held: {seen['least'] / least_whirl(store.across):.2f} least whirls")
    assert seen["least"] >= 1.5 * least_whirl(store.across)  # measured: 5.98 least whirls, at every step (0.33 before)
