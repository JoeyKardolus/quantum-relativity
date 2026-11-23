"""The same limit a second time: out of a volume past it nothing leaves, by the crossing or by the leak."""
from physics.engine import first_volume, step
from physics.engine.axiom_3_structure.definitions.store import put
from physics.engine.axiom_4_crossing.logic.leak import leak
from physics.engine import three_cells
from physics.engine.axiom_4_crossing.logic.tests.test_cross import A, B
from physics.engine.axiom_5_packing.logic.lumps import moving
from physics.engine.axiom_6_limits.definitions.collapse_limit import LEAK_SHARE


def _gained(way: int, past=None) -> int:
    """What A gains in 30 steps, its fluid moving toward B (`way` 1) or away; `past` is held past the limit."""
    store = three_cells(parts=(2, -2, 2))
    moving(store, [A], 1, way * 1.0)
    for _ in range(30):
        if past is not None:
            put(store.cell_share, past, 2 * LEAK_SHARE)
        step(store)
    return int(store.cell_quanta.numpy()[A]) - 648_000


def test_nothing_crosses_out_of_a_volume_past_the_limit_though_it_still_takes_in():
    assert _gained(1) < -1000 and _gained(1, past=B) < -1000  # A gives; into a B past the limit too
    assert _gained(1, past=A) >= 0 and _gained(-1, past=A) > 1000  # out of an A past the limit nothing; in, yes


def test_a_volume_past_the_limit_does_not_leak():
    left = []
    for pull in (0.999 * LEAK_SHARE, LEAK_SHARE):
        store = first_volume(layers=1)
        put(store.cell_share, store.side ** 3 // 2, pull)
        for _ in range(25):
            leak(store)
        left.append(2 ** 30 - int(store.cell_quanta.numpy()[store.side ** 3 // 2]))
    assert left[0] > 2 ** 30 // 8 and left[1] == 0  # 0.134 of itself in a turn (143,656,704); past the limit: nothing
