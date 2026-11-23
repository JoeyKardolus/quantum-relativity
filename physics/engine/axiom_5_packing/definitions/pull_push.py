"""Pull and push: the two forces on a joint, from the pull at its two volumes and its own quanta.

Quanta are counted in calm volumes' quanta: a calm volume holds 1 and is 1 long.
Apart: an energy volume is round, a ball as wide as its size, and the joint lies between
its two, as thick as its own size (the one size law). The distance between two volumes'
middles is half the one's width, the joint's thickness and half the other's: never less
than their widths allow. The squeeze makes the joint's quanta rise, so it thins, never to 0.

By proportion (owner, 2026-11-23: a joint's energy is decided by the proportion of force on
it from its pulling volumes). Pull across: what its two volumes pull on each other, each one's
share of all the energy over the distance squared, counted in the other's widths. Push back:
the joint's own share, its quanta over its two volumes'. A joint is squeezed while the pull is
the bigger, and gives by `GIVE`: so its energy follows the pull across it and stops there.
"""
import warp as wp

from physics.engine.axiom_3_structure.definitions.store import slot_at

# How fast a joint gives way, chosen before any run: to a wholly unanswered pull, a quarter
# in one turn of a calm swirl.
GIVE = 0.25


@wp.func
def apart_of(left: wp.float64, right: wp.float64, joint: wp.float64) -> wp.float64:
    """How far apart the middles of two volumes stand that hold a joint of `joint` quanta."""
    half = wp.float64(0.5)
    return half / left + wp.float64(1.0) / joint + half / right


@wp.func
def pull_across(left: wp.float64, right: wp.float64, apart: wp.float64, whole: wp.float64) -> wp.float64:
    """The pull across a joint: its volumes hold `left` and `right` of `whole`, their middles `apart`."""
    return (left / (right * right) + right / (left * left)) / (whole * apart * apart)


@wp.func
def push_back(joint: wp.float64, left: wp.float64, right: wp.float64) -> wp.float64:
    """The push of a joint that holds `joint` quanta (counted above 0): its share beside its two volumes."""
    return joint / (left + right)


@wp.func
def given(squeeze: wp.vec4d, a_turn: wp.float64) -> wp.float64:
    """What a joint gives in a step that is `a_turn` of a swirl's turn; 0 when not squeezed.

    `GIVE` times the share of the pull (`squeeze[0]`) that the push (`squeeze[1]`) leaves.
    """
    if squeeze[0] <= squeeze[1]:
        return wp.float64(0.0)
    return wp.float64(GIVE) * a_turn * (squeeze[0] - squeeze[1]) / squeeze[0]


@wp.func
def pressed(box_quanta: wp.array2d(dtype=wp.int32), cell_quanta: wp.array(dtype=wp.int64),
            tile_home: wp.array(dtype=wp.int32), tile_slots: wp.array(dtype=wp.int32),
            ends: wp.vec2i, faces: wp.vec2i) -> wp.float64:
    """How hard the two volumes `ends` press on one row of their joint: 1 is their mean.

    The plus quanta of the two boxes `faces` that face each other across the row, each over
    its volume's mean box.
    """
    press = wp.float64(0.0)
    for end in range(2):
        press += (wp.float64(box_quanta[slot_at(tile_home, tile_slots, ends[end]), faces[end]])
                  / wp.float64(cell_quanta[ends[end]]))
    return wp.float64(0.5 * float(box_quanta.shape[1])) * press
