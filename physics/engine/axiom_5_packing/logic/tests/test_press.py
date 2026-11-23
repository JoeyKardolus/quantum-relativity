"""The squeeze is read off the cells' quanta, and it presses the joint's facing fluid."""
import numpy as np

from physics.engine import line_cells, step, three_cells
from physics.engine.axiom_2_swirls.definitions.ring_boxes import cap_boxes
from physics.engine.axiom_3_structure.logic.boxes_of import swirl_of
from physics.engine.axiom_5_packing.definitions.pull_push import GIVE
from physics.engine.axiom_5_packing.logic.press import press
from physics.engine.axiom_5_packing.logic.pull import pull
from physics.engine.axiom_5_packing.logic.squeeze import pull_push

JOINT = line_cells()[1]
UNEVEN = (2 / 0.5 ** 2 + 0.5 / 2 ** 2) / (2.5 * (0.25 + 1 + 1) ** 2)  # 2 and a half calm volumes pull 0.642 across a calm joint


def _felt(store) -> np.ndarray:
    """The pull across the joint and its push once each volume's pull has reached the other."""
    for _ in range(2):
        pull(store)
        store.step += 1
    return pull_push(store, JOINT)


def test_the_squeeze_is_the_two_volumes_pull_on_each_other_and_the_joint_s_share_beside_them():
    apart = 0.5 / 1.5 + 1 + 0.5 / 0.5  # half widths and the joint
    assert np.allclose(pull_push(three_cells(), JOINT), [0, 0])  # before a pull has run: not squeezed
    shares = 0.75 / 0.5 ** 2 + 0.25 / 1.5 ** 2  # each one's share of all, in the other's widths
    assert np.allclose(_felt(three_cells()), [shares / apart ** 2, 1 / 2])  # 0.571 and a half: squeezed
    assert np.allclose(_felt(three_cells(parts=(4, -2, 1))), [UNEVEN, 1 / 2.5])
    assert np.allclose(_felt(three_cells(parts=(2, -2, 2))), [0.25, 0.5])  # two calm volumes: not squeezed
    assert np.allclose(_felt(three_cells(parts=(3, 0, 1))), [0, 0])  # no joint between


def test_one_press_turns_only_the_joint_s_facing_phases_by_what_it_gives():
    store = three_cells(parts=(4, -2, 1))  # A holds 6,000 a box, B 1,500
    quanta, before = store.box_quanta.numpy().copy(), store.box_phase.numpy().copy()
    front, back = cap_boxes(6, 1, 1), cap_boxes(6, 1, 0)  # the caps that face on and back
    quanta[0, front[:3]], quanta[0, front[3:]] = 7200, 4800  # A presses its rows unevenly
    store.box_quanta.assign(quanta)
    _felt(store)
    press(store)
    turned = (store.box_phase.numpy() - before + np.pi) % (2 * np.pi) - np.pi
    pressed = (quanta[0, front] / 6000 + quanta[2, back] / 1500) / 2  # each over its volume's mean box
    gives = GIVE * store.turn_per_step * (1 - 0.4 / UNEVEN)  # of a whole turn: the share the push of 0.4 leaves
    assert np.allclose(turned[1, back], gives * pressed, atol=1e-5) and pressed.std() > 0.09
    assert np.allclose(turned[1, front], gives * pressed, atol=1e-5)
    turned[1, front + back] = 0  # nothing else is turned, and no quantum moves
    assert np.abs(turned).max() == 0 and (store.box_quanta.numpy() == quanta).all()


def test_a_squeezed_joint_s_swirl_goes_irregular_and_one_not_squeezed_stays_as_laid():
    squeezed, held = three_cells(parts=(4, -2, 1)), three_cells(parts=(2, -2, 2))  # pull 0.642 on push 0.4; 0.25 on 0.5
    for _ in range(300):
        step(squeezed)
        step(held)
    assert swirl_of(squeezed, JOINT)["off_rule"] > 100  # measured: 421
    calm = swirl_of(held, JOINT)  # plain counting noise is 1 (measured: 0.021)
    assert calm["off_rule"] < 1 and calm["turns"] == (1, 1, 1)  # a joint: the mirror's turn
