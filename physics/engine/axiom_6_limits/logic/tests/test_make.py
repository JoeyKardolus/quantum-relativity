"""A squeezed joint makes quanta out of itself, booked exactly, until its push answers the pull."""
import numpy as np

from physics.engine import line_cells, step, three_cells
from physics.engine.axiom_3_structure.definitions.size_law import size_of
from physics.engine.axiom_5_packing.logic.squeeze import pull_push


CELLS = list(line_cells())
JOINT = CELLS[1]


def _run(parts: tuple, steps: int):
    """The store after `steps` steps, each checked: the joint only gains, and only while squeezed;
    and the pull and push at the last step it gained."""
    store, plus, last = three_cells(parts=parts), (parts[0] + parts[2]) * 324_000, (0.0, 0.0)
    for _ in range(steps):
        before = int(store.cell_quanta.numpy()[JOINT])
        step(store)
        pull, push = store.own_squeeze.numpy()[1, :2]  # the squeeze as the step's making saw it
        held = store.box_quanta.numpy().astype(np.int64).sum(axis=1)
        gained = before - int(held[1])
        assert gained >= 0 and (gained == 0 or pull > push)  # never falls; rises only squeezed
        assert held[1] == parts[1] * 324_000 - store.cell_made.numpy()[JOINT]  # booked to the quantum
        assert held[0] + held[2] == plus and (held == store.cell_quanta.numpy()[CELLS]).all()
        last = (pull, push) if gained else last
    return store, last


def test_the_joint_shrinks_under_the_squeeze_and_stops_where_push_equals_pull():
    # 4 calm volumes, a joint of half a one, half a one: by proportion only an uneven pair squeezes its
    # joint (pull 0.365, push 0.111 at the start)
    store, (pull, push) = _run((8, -1, 1), 600)
    made, joint = store.cell_made.numpy()[JOINT], int(store.cell_quanta.numpy()[JOINT])
    assert abs(pull - push) < 0.001 * pull  # the balance at its last gain, step 589: 1.11283 and 1.11249
    assert abs(size_of(joint, 6) - 0.1997) < 0.001 and abs(made - 2_920_075) < 300  # 2 calm lengths thick at the start
    for _ in range(200):
        step(store)
    assert store.cell_made.numpy()[JOINT] - made < 10  # it has stopped
    pull, push = pull_push(store, JOINT)
    assert pull < 0.9 * push  # and the pull falls away as the leak evens the two: 0.940 to 1.113


def test_a_stronger_pull_gives_a_smaller_joint():
    weak, strong = _run((6, -1, 1), 400)[0], _run((8, -1, 1), 400)[0]  # a fuller volume beside the thin one
    assert strong.cell_quanta.numpy()[JOINT] < 1.3 * weak.cell_quanta.numpy()[JOINT] < 0  # 4.11 and 2.78 calm volumes of minus


def test_no_squeeze_no_change():
    # no volumes; two calm volumes, then two of 2: equal volumes pull across less than the joint pushes
    # (0.25 to 0.5, 0.111 to 0.25), though they squeezed it under the old pull
    for parts in ((0, -2, 0), (2, -2, 2), (4, -2, 4)):
        store = _run(parts, 100)[0]
        assert store.cell_made.numpy().max() == 0 and store.collapses == 0
        assert store.cell_quanta.numpy()[JOINT] == parts[1] * 324_000


def test_a_joint_thinner_than_0_87_of_its_two_equal_volumes_widths_collapses_by_itself():
    for halves, falls in ((-2, 0), (-3, 1), (-6, 1)):  # the pull's share on each volume: 0.125, 0.18, 0.281
        store = three_cells(parts=(2, halves, 2))
        for _ in range(3):
            step(store)
        assert store.collapses == falls and store.flipped == falls * -halves * 324_000
