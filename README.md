# quantum-relativity

A hobby simulation of one person's theory of how space, matter and forces could come from a single
kind of stuff: energy. The goal is not to replace quantum physics or relativity, but to see whether
these rules, run on a computer, produce things we know from nature: gravity, expansion, black holes,
orbits.

![One energy volume: a swirl of energy](docs/media/whirl.gif)

*One energy volume in the viewer: a swirl of energy.*

## The seven axioms

Everything in the simulation has to follow from these seven sentences, and from nothing else.

1. **Energy**: an always-moving quantum fluid, one whole signed number of quanta per Planck box at each
   moment of local time. The total is not fixed: a squeezed joint makes more minus energy out of itself,
   and when a joint collapses its minus energy flips to plus and joins the volumes beside it. Zero is empty space, which does nothing.
2. **Cells are swirls**: plus only pulls, minus only pushes, both oscillate in whole steps. Energy is how
   fast a swirl turns: more energy, faster turn, smaller cell; plus and minus are the two directions of
   the turn. Swirls turning the same way want to merge, which is the pull, but two turning the same way
   would grind where they touch; so a swirl turning the other way, a joint, lies between them and they
   mesh like gears. The swirl's empty core is a ring closed inside the cell, not a pipe.
3. **Structure**: plus never touches plus; minus wraps every plus and forms one web. The cells are the
   grid, a perfect A B A B pattern. A cell has no geometry of its own, only relations to its neighbours
   and a size set by its energy alone: more energy, smaller, for energy volumes and joints alike. Lumps
   warp the grid by making their cells small. Planck boxes are not space: they sit inside each cell only
   to compute its fluid.
4. **Crossing**: energy diffuses between plus swirls only through minus; that is the only friction, and
   what friction holds back stays as energy in the volume it came from.
5. **Packing**: more packed is smaller, slower and pulls harder; pull spreads at a finite speed, weaker
   with distance; squeezed minus pushes back steeply.
6. **Limits**: a joint's energy rises only while it is squeezed, so a fresh joint is the fattest it will
   ever be and shrinks as it is squeezed; it collapses only past a limit, where the pull across it is so deep that
   nothing moving at the top speed could climb out (a black hole opening): its minus energy flips to plus
   and it merges with the pulling volumes beside it into one, so the collapse can spread; a volume's leaking outside tears off as a layer of new volumes.
7. **Quantum**: each box's fluid also carries a phase, so waves add and cancel. Moving energy can split
   over several routes at once. Every split gets a direct pull between its halves, private to them, and
   its own oscillation. When something reacts with a half, or the energy loses its momentum, it settles
   whole in one cell.

In pictures: an **energy volume** (plus, drawn red) is a round swirl of energy, like the inside of a living
cell; the **joints** (minus, drawn blue) are volumes squeezed between the energy volumes that pull across
them, thin between two and fat where several meet.

The full wording, the open problems and the plan are in the bible chapter
[`physics/quantum-relativity`](docs/bible.md#physicsquantum-relativity); the words used are defined in
[`CONTEXT.md`](CONTEXT.md).

## Status

Early, and started afresh on 2026-11-18: the engine before had grown too big and basic gravity still did
not work. The new one is small, built for a billion cells from the start, and grows in layers, each one
something to look at. Built so far: one energy volume whose fluid turns as one whole swirl with an
open core, every quantum counted exactly; energy crossing from volume to volume through a joint, and
the squeeze; a universe that grows from one energy volume, whose whirl leaks: what leaks tears off as a
layer of new volumes all round it, with joints between, and those shed the next layer; and one pull,
a number a cell that every energy volume feeds and every cell hands on to its neighbours a step at a
time, which squeezes the joints and bends crossing energy toward where it is deeper. Layer 5 (2026-11-19): a
volume's leak never takes more than a seventh of it in a turn, and two joined volumes stand their half
widths and the joint's thickness apart, so they cannot overlap. A cell is three ring whirls, one for
each direction, round an empty core closed inside the cell; it turns in step with its energy, a joint
turns the other way and meshes with its volumes like a gear, and nothing is drawn by chance.

Since 2026-11-19 the leak and the crossing are two separate things. The leak always happens: every
whirl sheds a small share of itself to every side, whatever its neighbours hold. Beyond that, energy
crosses a joint only where something drives it: the pull, toward the deeper side, or the fluid's own
motion. Two volumes that merely hold different amounts no longer even out. Measured: at three layers
113 of 118 volumes are whole whirls (2 of 85 before), at six 779 of 920; the first volume keeps its
energy (1,616 of 1,657 calm volumes at three layers), so the universe grows by its leak alone and far
slower: three layers take 53 turns where they took 6.5. A region made fuller by hand now keeps 98% of
what it was given after half a turn (24% before) and 95% after a turn.

A joint collapses past one limit that is the same everywhere: where the pull at both its volumes is so
deep that nothing at the top speed (one fixed speed, 110 calm lengths a turn, chosen) could climb out.
It flips to plus where it stands and its two volumes and it are one; every cell keeps its place, so the
grid beyond does not move (under 1% two cells out). Out of a volume past the limit nothing leaves, by
the leak or the crossing, so a collapsed region keeps its energy and takes in what reaches it. In a
grown universe nothing is as deep as the first volume, and that is under the limit: no collapse in nine
layers. `--scene hole` stages one: a packed middle gives way in under a turn, six joints, thirteen cells,
and holds its energy for 20 turns (12,425 calm volumes, then 12,429); fed, it grows to 49 cells.

Since later that day energy carries its motion with it when it crosses a joint, and meets the joint's
resistance at each crossing: a volume's fluid has one flow a direction, what crosses takes its share
along and arrives still going, what friction holds back stays where it was, and the pull adds to the
flow toward the deeper side.

The pull was then rebuilt, because a body was being moved by its own pull handed back to it. Now energy
attracts energy pair by pair: every volume is pulled toward every other by the other's energy over the
square of the distance between them, counted through the sizes of the cells between, and it reads the
other as it was the distance over the top speed ago. A volume is in no sum of its own. Measured on
hand-laid benches: the pull fades as distance to the power -2.05 and arrives late in step with the
distance; two fuller volumes four apart in a line draw together, faster as they go (2.20 calm lengths
each in 3 turns, a lone one drifts 1.11), the heavier moving less (`--scene fall`); a dense area
gathers on its middle and its centre of mass stays put (`--scene dense`); a fuller volume gathers from
its neighbours (4.0 to 6.62 calm volumes in 6 turns, `--scene gather`).

Gravity is now shown in a universe the engine grew, never on a hand-laid line. Two faults were mended
first. Two flows that meet in a joint are set against each other: only what the one has over the other
crosses, the rest presses and is handed on through the joint. And what crosses is drawn from the whole
cell, not from one ring. The first volume now holds together: 1,651 calm volumes at 16 turns, 1,648 at
40, 1,640 at 108, losing only its leak, and the ball grows by the leak alone (a second layer from 23
turns, a third at 108). Of its 111 volumes 84 are whole whirls (27 of 91 before).

The engine now runs far forward, with no rule changed. Every part of a step runs on the graphics card
(the tear, the collapse and the pull were done on the host before), and it is the same run to the
quantum: 108 turns of growth give every number alike. Far volumes can be read as groups rather than one
by one (a pull is then off by 1% of itself at most, measured on the run's own universe).
Measured on the card: the grown ball steps 19 to 26 turns a second where it did 10 to 11, and a block of 4,096 volumes takes 19 to 37 ms a step where it took 1.7 s. A cell costs 3.0 kB, so 4.8 million fit in 14.5 GB. `--scene grow --far DIR` runs the universe with no window and keeps its state;
`--from FILE` shows a kept state. One run of 38 minutes went 4,918 turns: 4,609 volumes in
13 layers. What it shows: the first volume does not spread. It loses 0.06 to 0.07 calm volumes a
turn, steadily, and still holds 1,320 of its 1,657 (91.4% of all plus energy); half would be gone
at about 12,500 turns. What it gives does not fill the universe: 63% became joints at
the tears, 25% waits at free places, and 12% is in the volumes round it,
thousandths of a calm volume each. No lump forms, nothing falls, no joint collapses, about a
hundred volumes are whole whirls, and nine in ten hold less than a least whirl.

Everything goes by proportion (owner, 2026-11-23). That run showed the fault: the leak was an amount,
about one calm volume a turn whatever a volume held. Now every law is a share. A volume leaks one
seventh of what it holds a turn. A puller counts as its share of all the energy, and a distance is
counted in the pulled volume's own widths, never on a fixed ruler. A black hole is where the pull's
share passes the leak's seventh. A joint's energy follows what its two volumes pull on each other.
Three settings went with it; no number is set for the leak, the limit or the squeeze. Measured over
40 turns from one volume: the first volume holds 1,437, 1,250, 1,092 and 956 calm volumes after turns
1 to 4, 253 at turn 16 and 53 at turn 40. Its energy stands in five layers round it (639, 625, 229,
46 and 6 calm volumes) in 643 volumes, every one a whole whirl, and the joints hold 40 calm volumes
of minus, 2.5% of the plus.

Not right yet: nothing gathers. The universe spreads, but a fuller volume no longer gains from its
neighbours, two fuller volumes do not draw each other (each goes 0.08 calm lengths away in 3 turns),
and a packed middle leaks away instead of collapsing. The pull is no longer equal and opposite:
counted in the pulled volume's own widths, a thin volume is drawn 27 times as hard as it draws on
the three-cell bench. All the energy is read as it is now, so a change is felt everywhere at once.
Two equal volumes never squeeze their joint. One joint collapses at step 3 of a grown universe, by
a distance that counts less than half a volume's own width, and none later. Nothing goes round
anything. The pull's delay is still in calm lengths.
Progress is tracked on
[issue #1](https://github.com/JoeyKardolus/quantum-relativity/issues/1).
Misses are reported as misses; nothing is tuned to look good.

## Run it

```bash
uv sync --all-packages --all-extras --all-groups
PYTHONPATH=. .venv/bin/python -m physics.view   # one cell; Up Down energy, F sign, 1 2 3 0 rings, Space, R, Esc
PYTHONPATH=. .venv/bin/python -m physics.view --scene crossing   # a volume, a joint, a volume: the leak passes slowly; M sets the first one's fluid going
PYTHONPATH=. .venv/bin/python -m physics.view --scene grow       # one volume leaks and sheds layer after layer of new volumes; X Y Z look along, C whole or flat cut
PYTHONPATH=. .venv/bin/python -m physics.view --scene grow --far DIR --minutes 40   # the same universe run far forward with no window: a log and kept states in DIR
PYTHONPATH=. .venv/bin/python -m physics.view --scene grow --from DIR/last.npz      # watch a kept state of that run and step on from it
PYTHONPATH=. .venv/bin/python -m physics.view --scene hole       # a packed middle (it leaks away; no collapse yet)
PYTHONPATH=. .venv/bin/python -m physics.view --scene fall       # the grown ball, two regions made fuller (grown once, a minute, then kept)
PYTHONPATH=. .venv/bin/python -m physics.view --scene dense      # the grown ball, one region made fuller
PYTHONPATH=. .venv/bin/python -m physics.view --scene coast      # the same region set going
PYTHONPATH=. .venv/bin/pytest -q physics                     # the tests, about two minutes
```

Needs Linux or WSL2, Python 3.12+, [`uv`](https://docs.astral.sh/uv/) . The engine runs on
[NVIDIA Warp](https://github.com/NVIDIA/warp): on an NVIDIA GPU when there is one, else on the CPU. On WSL2 the viewer switches the window's drawing
to the GPU by itself.

| Path | What it is |
|---|---|
| `physics/engine/` | the engine, one directory per axiom (`axiom_1_energy` to `axiom_7_quantum`), each with its definitions, its logic and its tests; the layers so far fill the first six |
| `physics/view/` | the window on one red energy volume with its swirl, on a volume, a blue joint and a volume with energy crossing, or on a ball of cells growing layer by layer from one volume's leak; it can also save pictures |
| `docs/bible.md` | how everything works; the theory is the chapter `physics/quantum-relativity` |

## Built with

Written with Claude Code on [babon-harness](https://github.com/Babon-Innovations-b-v/babon-harness), a
Claude Code setup whose skills, hooks and code index live in `.claude/`. 

## Licence

MIT. See [`LICENSE`](LICENSE).
