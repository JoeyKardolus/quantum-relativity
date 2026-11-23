"""Leak share: how much of a whirl leaks in a turn, and toward which of the directions round it.

A volume is a whirl, and the whirl leaks, by proportion (owner, 2026-11-23): in a turn of
its swirl every volume leaks one of its seven parts (itself and its six sides), packed or
thin alike. So the amount follows what it holds: the first volume, holding everything,
sheds a seventh of everything in its first turn. No floor: nothing stops a volume that is
not fed. It leaks alike toward the 26 directions
round it (6 sides, 12 edges, 8 corners). A quantum cannot be shared, so each box's leak
of a step goes one of them: the one the box's own phase points to at that moment
(`pointed`), and the rest of the phase's turn settles the odd quantum. Joints lie only at
a volume's six sides, so toward an edge or a corner where a volume stands already the leak
takes one of the sides that way (`leaned`).
"""
import warp as wp

from physics.engine.axiom_3_structure.definitions.places import beside
from physics.engine.axiom_6_limits.definitions.least_whirl import PARTS

# The share of itself every volume leaks in a turn of its swirl. No new number: one of its parts.
LEAK_SHARE = 1.0 / PARTS


@wp.func
def pointed(part: wp.float64) -> wp.vec2d:
    """Which of the 26 directions a phase `part` of the way round its turn points to, and how
    far it stands through that direction's share of the turn (0 to 1)."""
    pick = wp.floor(part * wp.float64(26.0))
    return wp.vec2d(pick, part * wp.float64(26.0) - pick)


@wp.func
def toward(cell: wp.int32, side: wp.int32, pick: wp.int32) -> wp.int32:
    """The volume's place next to `cell` in direction `pick` of the 26; -1 past the room's end."""
    if pick >= 13:
        pick += 1  # 13 of the 27 is the volume itself
    place = beside(cell, side, 0, 2 * (pick / 9 - 1))
    if place >= 0:
        place = beside(place, side, 1, 2 * (pick / 3 % 3 - 1))
    if place >= 0:
        place = beside(place, side, 2, 2 * (pick % 3 - 1))
    return place


@wp.func
def leaned(pick: wp.int32, part: wp.float64) -> wp.vec2i:
    """Of the sides direction `pick` leans to (1 for a side, 2 an edge, 3 a corner), the one the
    phase stands at `part` of the way through: its axis and its way along it."""
    if pick >= 13:
        pick += 1
    ways = wp.vec3i(pick / 9 - 1, pick / 3 % 3 - 1, pick % 3 - 1)
    wanted = wp.int32(part * wp.float64(wp.abs(ways[0]) + wp.abs(ways[1]) + wp.abs(ways[2])))
    found = wp.vec2i(0, 0)
    for axis in range(3):
        if ways[axis] != 0:
            if wanted == 0:
                found = wp.vec2i(axis, ways[axis])
            wanted -= 1
    return found
