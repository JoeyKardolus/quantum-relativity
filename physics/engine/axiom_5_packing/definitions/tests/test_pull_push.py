"""Two volumes stand their half widths and their joint's thickness apart; the pull across and the push back are both shares."""
import numpy as np
import warp as wp

from physics.engine.axiom_5_packing.definitions.pull_push import (
    GIVE, apart_of, given, pull_across, push_back)


@wp.kernel
def _read(held: wp.array(dtype=wp.vec3d), others: wp.float64, found: wp.array(dtype=wp.vec4d)):
    left, right, joint = held[wp.tid()][0], held[wp.tid()][1], held[wp.tid()][2]
    apart = apart_of(left, right, joint)
    pull, push = pull_across(left, right, apart, left + right + others), push_back(joint, left, right)
    gives = given(wp.vec4d(pull, push, pull, pull), wp.float64(0.01))
    found[wp.tid()] = wp.vec4d(pull, push, gives, apart)


def _forces(*held: tuple, others: float = 0.0) -> np.ndarray:
    """Pull, push, what is given in a hundredth of a turn and the distance, for each (left, right,
    joint) quanta; all the energy there is: the two volumes' and `others`."""
    found = wp.zeros(len(held), dtype=wp.vec4d, device="cpu")
    wp.launch(_read, dim=len(held), device="cpu",
              inputs=[wp.array(held, dtype=wp.vec3d, device="cpu"), wp.float64(others), found])
    return found.numpy()


def test_the_distance_is_half_a_width_the_joint_s_thickness_and_half_the_other_width():
    fresh, squeezed, uneven = _forces((1, 1, 1), (1, 1, 2), (2, 0.5, 1))[:, 3]
    assert np.isclose(fresh, 0.5 + 1 + 0.5) and np.isclose(squeezed, 0.5 + 0.5 + 0.5)
    assert np.isclose(uneven, 0.25 + 1 + 1)  # sizes 0.5 and 2, a joint 1 thick


def test_two_joined_volumes_never_stand_closer_than_their_widths_however_squeezed():
    held = [(left, right, joint) for left in (0.02, 1, 50) for right in (0.02, 1, 50)
            for joint in (0.01, 1, 1e6)]  # joints from fresh and fat to squeezed a million times
    apart = _forces(*held)[:, 3]
    widths = np.array([0.5 / left + 0.5 / right for left, right, _joint in held])
    assert (apart > widths).all() and np.allclose(apart - widths, [1 / one[2] for one in held])


def test_two_volumes_that_hold_the_same_never_squeeze_their_joint_however_packed():
    calm = _forces((1, 1, 1))[0]
    assert np.allclose(calm[:3], [0.25, 0.5, 0])  # each half of all, 2 apart: a quarter; the joint's share a half
    held = [(both, both, joint) for both in (0.02, 1, 50) for joint in (0.01, 1, 1e6)]
    pull, push, gives, _apart = _forces(*held).T  # the joint `part` of a volume: pull part squared
    assert (pull < push).all() and (gives == 0).all()  # over (1 + part) squared, push half of part


def test_the_pull_is_each_volume_s_share_over_the_distance_in_the_other_s_widths():
    base, uneven, turned, fatter_joint = _forces((1, 1, 1), (1.5, 0.5, 1), (0.5, 1.5, 1), (1, 1, 0.5))
    shares = 0.75 / 0.5 ** 2 + 0.25 / 1.5 ** 2  # A's share in B's widths, and B's in A's
    assert np.isclose(uneven[0], shares / uneven[3] ** 2) and np.isclose(uneven[0], turned[0])  # 0.571
    assert uneven[0] > base[0] > fatter_joint[0]  # uneven pulls harder; a fatter joint holds them further apart
    among = _forces((1, 1, 1), others=2.0)[0]  # as much energy again elsewhere: each one's share is half
    assert np.isclose(among[0], base[0] / 2) and among[1] == base[1]


def test_the_push_is_the_joint_s_share_beside_its_volumes_and_what_is_given_is_the_unanswered_share():
    calm, twice, uneven = _forces((1, 1, 1), (1, 1, 2), (1.5, 0.5, 1))
    assert calm[1] == 0.5 and twice[1] == 1  # twice the quanta: twice the push
    assert uneven[0] > uneven[1] == 0.5  # squeezed: pull 0.571
    assert np.isclose(uneven[2], GIVE * 0.01 * (uneven[0] - 0.5) / uneven[0])
    assert twice[2] == 0  # the push is the bigger: nothing gives
