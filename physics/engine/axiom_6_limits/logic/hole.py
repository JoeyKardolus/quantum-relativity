"""Hole: a small grown patch whose middle is packed, to watch whether it gives way.

This start stages what was a collapse under the old limit: a patch grown by its leak, then
the first volume and the six at its sides each packed to hold `times` what a universe's
first volume holds (`FIRST_QUANTA`: no new number). By proportion (owner, 2026-11-23) it no
longer gives way: a packed volume is narrow, so every other volume stands far off counted in
its own widths, the pull's share on the seven is 2e-8 against the leak's seventh, no joint
falls and the region leaks away (11,552 to 9,238 calm volumes in 60 steps). Only a scene's
start stages; no step does.
"""
from physics.engine.axiom_3_structure.definitions.kinds import ACROSS
from physics.engine.axiom_3_structure.definitions.store import Store
from physics.engine.axiom_3_structure.logic.first_volume import FIRST_QUANTA
from physics.engine.axiom_5_packing.logic.ball import ball
from physics.engine.axiom_5_packing.logic.lumps import region
from physics.engine.axiom_5_packing.logic.staging import packed


def hole(across: int = ACROSS, device: str = "cpu", times: float = 1.0) -> Store:
    """The grown ball (`ball.py`), its middle region packed to `times` a first volume's quanta each."""
    store = ball(across, device)
    packed(store, region(store, (0, 0, 0)), int(times * FIRST_QUANTA))
    return store
