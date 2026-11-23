"""(3) The pull against distance through the cells' sizes, and when it arrives: the grown patch held still."""
import numpy as np
import pytest

from physics.engine.axiom_3_structure.definitions.places import steps_of
from physics.engine.axiom_5_packing.logic.between import between, held_of
from physics.engine.axiom_5_packing.logic.lumps import fuller
from physics.engine.axiom_5_packing.logic.pairs import pulls
from physics.engine.axiom_5_packing.logic.staging import copy_of
from physics.engine.axiom_6_limits.definitions.collapse_limit import TOP_SPEED

STEPS = 70  # the furthest volume's pull is 54 steps late


def _pulls(store) -> tuple:
    """The pull on every volume as the engine gives it, and with the proportion taken out: times
    all the energy and the volume's own energy cubed, so only the others over their distances are left."""
    held = held_of(store)
    cells, _share, drawn = pulls(store)
    return cells, drawn, drawn * held.clip(0).sum() * held.ravel()[cells][:, None] ** 3


@pytest.fixture(scope="module")
def felt(grown_patch):
    """One volume made fuller in a patch where nothing else moves: for every other volume, how far off
    it is, how many steps on its pull has risen (half of the rise) as given and with the proportion
    taken out, and how much more it is pulled in the end."""
    plain, staged = copy_of(grown_patch), copy_of(grown_patch)
    held = held_of(staged)
    volumes = np.flatnonzero((held > 0).ravel() & (steps_of(np.arange(held.size), staged.side) % 2 == 0).all(axis=1))
    one = int(volumes[np.abs(steps_of(volumes, staged.side) - staged.side // 2).max(axis=1).argmax()])  # the outermost: no row runs on through it
    seen = []
    for stage in (lambda: None, lambda: fuller(staged, [one])):
        stage()
        for _ in range(STEPS):
            (cells, *before), (_cells, *after) = _pulls(plain), _pulls(staged)
            seen.append([np.linalg.norm(new - old, axis=1) for old, new in zip(before, after)])
            plain.step, staged.step = plain.step + 1, staged.step + 1
    given, more = np.array(seen[STEPS:]).transpose(1, 0, 2)  # each (steps, volumes) since the staging
    apart = np.linalg.norm(between(held_of(staged), steps_of(cells, staged.side)), axis=2)[cells == one][0]
    others = cells != one
    print(f"{others.sum()} volumes, {apart[others].min():.1f} to {apart[others].max():.0f} calm lengths off")
    print(f"felt at once: {(more[0] / more[-1])[others].max():.3f} of the pull at most through the sizes alone, "
          f"{(given[0] / given[-1])[others].max():.2f} as the engine gives it")
    first = [np.argmax(each > 0.5 * each[-1], axis=0)[others] for each in (given, more)]
    return apart[others], first, more[-1][others], staged


def test_the_pull_of_a_volume_fades_as_one_over_the_distance_squared_through_the_cells_sizes(felt):
    apart, _first, more, _store = felt
    assert len(apart) > 60 and apart.max() > 5 * apart.min()  # 117 volumes, 41 to 237 calm lengths off
    power = np.polyfit(np.log(apart), np.log(more), 1)[0]
    print(f"the pull fades as the distance to the power {power:.3f}")
    assert abs(power + 2) < 0.02  # -2.011 in the ball: the fuller volume is smaller, and that reaches the others at once


def test_the_pull_arrives_late_in_step_with_the_distance_at_the_one_top_speed(felt):
    apart, (_given, first), _more, store = felt
    a_step = TOP_SPEED * store.turn_per_step / (2 * np.pi)  # 4.4 calm lengths a step
    print(f"first felt {first.min()} to {first.max()} steps on")
    assert (first == np.ceil(apart / a_step)).all() and first.max() > 4 * first.min()  # 10 to 54 steps


@pytest.mark.xfail(strict=True, reason="all the energy is counted as it is now, not as it was: a volume made fuller "
                   "lowers every other share at once. As the engine gives the pull, the change is felt 0 to 20 steps "
                   "on where the distance says 10 to 54, and in the first step it is 0.28 to 1.56 of the change in the end")
def test_nothing_of_a_fuller_volume_is_felt_before_its_pull_has_had_the_time_to_arrive(felt):
    apart, (given, _first), _more, store = felt
    assert (given == np.ceil(apart / (TOP_SPEED * store.turn_per_step / (2 * np.pi)))).all()
