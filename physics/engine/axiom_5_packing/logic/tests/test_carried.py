"""A line of calm volumes and joints, every rule on: does a fuller volume gather, do two draw each other, does the heavier move less."""
import numpy as np
import pytest

from physics.engine import step
from physics.engine.axiom_5_packing.logic.line import calm_block, calm_line, line_of

CALM = 648_000


def _line(fuller: tuple = (), going: float = 0.0):
    """The line bench and its cells."""
    store = calm_line(fuller=fuller, going=going)
    return store, line_of(store)


def _held(store, cells) -> np.ndarray:  # the volumes' quanta in calm volumes
    return store.cell_quanta.numpy()[cells[::2]] / CALM


def _at(store, cells, where=slice(None)) -> float:
    """Where the energy above calm stands from the middle of all the line's energy, through the cells' sizes."""
    sizes = CALM / np.abs(store.cell_quanta.numpy()[cells])
    middles, held = (np.cumsum(sizes) - sizes / 2)[::2], _held(store, cells)
    more = np.clip(held - 1, 0, None)[where]
    return float((more * middles[where]).sum() / more.sum() - (held * middles).sum() / held.sum())


def _turns(store, turns: int, act=step) -> None:
    for _ in range(25 * turns):
        act(store)


def _moved(fuller: dict, turns: int = 3) -> list:
    """How far each fuller volume of a line goes toward the line's middle, turn by turn."""
    store = calm_block((1, 11, 1), {(0, place, 0): times for place, times in fuller.items()})
    cells, parts, seen = line_of(store), [slice(0, 5) if place < 5 else slice(6, None) for place in fuller], []
    for _ in range(turns + 1):
        seen.append([abs(_at(store, cells, part)) for part in parts])
        _turns(store, 1)
    return (seen[0] - np.array(seen)).T.tolist()


@pytest.mark.xfail(strict=True, reason="a fuller volume in a calm line hardly gains: it holds 4, 3.99, 4.01, 4.04, 4.07, "
                   "4.12, 4.18 calm volumes turn by turn (5.91 at 4 turns before the pull went by proportion) and its "
                   "two neighbours stay at 1.02, they do not thin")
def test_a_fuller_volume_gains_from_its_thinner_neighbours_and_stays_where_it_is():
    store, cells = _line((5,))
    seen = [_held(store, cells)]
    for _ in range(6):
        _turns(store, 1)
        seen.append(_held(store, cells))
    gained = np.array(seen)[:, 5]
    assert (np.diff(gained[:5]) > 0).all() and gained[4] > 5.8
    assert max(seen[4][4], seen[4][6]) < 0.8  # its two neighbours thin: they grow, it shrinks


@pytest.mark.xfail(strict=True, reason="two volumes 4 times fuller, 4 volumes apart in a calm line, do not draw each other: "
                   "each goes 0.00, 0.02 and 0.08 calm lengths AWAY from the other in 1, 2 and 3 turns (1.95 toward it "
                   "before), and a lone one stays within 0.01")
def test_two_fuller_volumes_draw_each_other_faster_as_they_go_and_further_than_a_lone_one_drifts():
    (left, right), (lone,) = _moved({3: 4, 7: 4}), _moved({7: 4})
    assert np.allclose(left, right, atol=0.06)  # each nearly alike: this part holds, 0.003 between them
    assert (np.diff(left, 2) > 0).all()  # faster as they go
    assert left[3] > 1.8 * lone[3] > 0  # further than a lone one drifts


def test_of_two_uneven_volumes_the_heavier_moves_less():
    (heavy, light), (heavy_alone,), (light_alone,) = _moved({3: 8, 7: 2}), _moved({3: 8}), _moved({7: 2})
    by_the_other = heavy[3] - heavy_alone[3], light[3] - light_alone[3]  # 0.003 and 0.255 calm lengths in 3 turns
    assert 0 < 3 * by_the_other[0] < by_the_other[1]  # 8 against 2: the light one goes 73 times as far as the heavy
