"""The same scene runs the same course at 6, 12 and 24 boxes across, counted in turns of a calm swirl: boxes are not space."""
import numpy as np

from physics.engine import line_cells, step, three_cells


def _course(across: int, parts: tuple) -> np.ndarray:
    """A's, the joint's and B's quanta in calm volumes after half a turn and after one turn."""
    store, seen = three_cells(across, parts=parts), []
    a_turn = 2 * np.pi / store.turn_per_step  # steps in one turn of a calm swirl
    for moment in (0.5, 1.0):
        while store.step < round(moment * a_turn):
            step(store)
        seen.append(store.cell_quanta.numpy()[list(line_cells())] / (3000 * across ** 3))
    return np.array(seen)


def test_the_course_is_the_same_at_6_12_and_24_boxes_across():
    # the leak passing; then a full volume and a thin one squeezing their joint (two full ones, the old
    # second case, no longer squeeze theirs: equal volumes pull across less than the joint pushes)
    for parts in ((3, -2, 1), (8, -1, 1)):
        least, more, most = (_course(across, parts) for across in (6, 12, 24))
        print(parts, least[1], np.abs(more - least).max(), np.abs(most - least).max())
        assert least[1, 0] < parts[0] / 2 - 0.008 and least[1, 1] < parts[1] / 2 - 0.02  # things happened: A
        # from 1.5 to 1.491 and from 4 to 3.981; the joint from -1 to -1.029 and from -0.5 to -0.594.
        # Within 0.01 of a calm volume's quanta (measured: 0.0013 the first, 0.0044 the second, in a turn)
        assert np.abs(more - least).max() < 0.01 and np.abs(most - least).max() < 0.01
