"""
Shared services for the extract_*.py data-product scripts -- plot furniture, and (prompt 14 of
prompts/qcd-background-audit) the naming and selection of *runs*.

The run-naming convention lives here rather than in main.py because main.py cannot be imported
(it parses sys.argv, opens a Ray connection and a ShardedPool at module scope: CLAUDE.md), so a
constant declared there could only reach these scripts as a second copy. main.py imports
``run_label_tag`` and ``source_grid_construction_tag`` from this module, which makes the writer
and the seven readers agree on the tag spelling by construction rather than by a test.

**Why the scripts need any of this.** Before prompt 14 all seven passed *zero* tags, against
main.py's eight-plus tagged call sites. That was a reasonable development choice: while a store
held exactly one complete run, a tagless query needed no adjustment whenever the compute
configuration changed. It stops being safe the moment a store holds two generations -- what a
partial regeneration, or an archived store read beside a current one, produces -- because the
scripts cannot tell them apart and will mix silently or pick arbitrarily.

The mechanism here preserves the ergonomic property that made the tagless design pleasant:

  * **select** on the run label, which is the only thing a user should have to type;
  * if no label is given and the store holds exactly one run, use it and *say which*;
  * only an ambiguous store requires the user to choose, and then the refusal names the
    candidates;
  * a store that records no runs at all is refused, saying so: main.py writes a ``Run_`` label
    with everything it computes, so a store holding rows has at least one.

**Verification** -- that everything pulled under one label really is one generation -- is not done
here. It is done by ``ObjectFactories/BackgroundModel.py``'s ``build()``, which is
the first lookup every one of these scripts makes and the only object that carries the grid's
identity as columns rather than as a tag; it refuses, naming every generation it found, rather
than returning a mixture. ``describe_background_generation`` below renders what it found.
"""

import itertools
import random
from math import fabs, isfinite
from typing import Iterable, List, NamedTuple, Optional, Sequence, Tuple

import ray

from ComputeTargets import GkSource, GkSourcePolicyData
from ComputeTargets.GkSourcePolicyData import GkSourceFunctions
from CosmologyConcepts import wavenumber_exit_time, redshift
from CosmologyConcepts.wavenumber import wavenumber_exit_time_array
from datastorekit.store_inventory import read_inventory

# ---------------------------------------------------------------------------------------------
# run identity (prompt 14 of prompts/qcd-background-audit)
# ---------------------------------------------------------------------------------------------

# A run's name reaches the datastore as a store_tag, in the manner of main.py's TkProductionTag /
# GkProductionTag ("TkOneLoopDensity", "GkOneLoopDensity"): a hand-chosen label string, written
# with everything the run produces and filtered on when looking those objects up again. The
# prefix is what lets a reader recover the set of runs a store holds from the store_tag table
# alone, which is the only table a reader can enumerate without a lookup key.
RUN_LABEL_TAG_PREFIX = "Run_"

# ... and the generation of the grid-construction algorithm that produced the run's sample grid,
# CosmologyConcepts.wavenumber.SOURCE_GRID_CONSTRUCTION_VERSION. It is carried as a tag beside the
# grid's content digest because the two answer different questions: the digest says *which exact
# grid*, and cannot be inverted or range-queried; this says *which generation*, and is the only
# thing comparable across grids whose values legitimately differ (two cosmologies in one run have
# different grids and the same construction).
SOURCE_GRID_CONSTRUCTION_TAG_PREFIX = "SourceGridConstruction_"


def run_label_tag(run_label: str) -> str:
    """The store_tag label under which a run of name ``run_label`` records itself."""
    return f"{RUN_LABEL_TAG_PREFIX}{run_label}"


def source_grid_construction_tag(version: int) -> str:
    """The store_tag label recording which grid-construction algorithm built a run's grid."""
    return f"{SOURCE_GRID_CONSTRUCTION_TAG_PREFIX}{version}"


class RunSelection(NamedTuple):
    """
    Which run an extract_*.py script is reading.

    ``label`` is the run's name. ``tags`` is what to hand every ``pool.object_get`` as ``tags=``;
    :func:`choose_run_label` leaves it empty and :func:`resolve_run_selection` fills it.
    ``description`` is one line for the script to print, so that a reader of the output knows what
    was selected and whether the script chose it or the user did.
    """

    label: str
    tags: list
    description: str


def add_run_selection_argument(parser) -> None:
    """Add the one argument a reader should ever have to type."""
    parser.add_argument(
        "--run-label",
        type=str,
        default=None,
        help=(
            "read the run of this name (main.py --run-label). If omitted, and the datastore "
            "holds exactly one run, that run is used and named in the output; a datastore "
            "holding more than one run must be disambiguated"
        ),
    )


def add_models_argument(parser) -> None:
    """
    Add ``--models LABEL [LABEL ...]`` (prompts/a3-v2-readiness, prompt 03), with
    ``RunDrivers/scoped_pipeline_run.py --models``' meaning: read only the models of
    ``config.model_list.build_model_list`` with these labels. Applied by :func:`select_models`.
    """
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=None,
        metavar="LABEL",
        help=(
            "read only the models of config.model_list.build_model_list with these labels "
            "(e.g. --models LambdaCDM). Every label must be one build_model_list returns. If "
            "omitted, every model is read; a model the datastore holds no background for is "
            "skipped, saying so"
        ),
    )


def add_seed_argument(parser) -> None:
    """
    Add ``--seed INT``: the seed of the reader's random subsample of k and z
    (``[10-the-readers-draw-their-work-lists-unseeded]``). Applied by :func:`seeded_sampler`.
    """
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "seed the random subsample of k and redshifts this reader plots, so that a re-run "
            "draws the same sample. If omitted a seed is drawn, and printed so that the run can "
            "be repeated with --seed"
        ),
    )


def seeded_sampler(seed: Optional[int]) -> random.Random:
    """
    The generator a reader draws its subsamples from, seeded by ``--seed``.

    With ``seed`` None a seed is drawn from the operating system and printed, so that every run's
    sample can be drawn again, rather than only the runs where ``--seed`` was given. The sample
    depends on the seed and on the order of the reader's draws (models in
    ``build_model_list``'s order, and within a model k before z), so ``--models`` changes the
    draws of the models after the first it drops.
    """
    if seed is None:
        seed = random.SystemRandom().randrange(2**32)
        print(f"-- sampling seed {seed} (pass --seed {seed} to draw the same sample)")
    else:
        print(f"-- sampling seed {seed} (from --seed)")
    return random.Random(seed)


def select_models(model_list: Sequence[dict], requested: Optional[Sequence[str]]):
    """
    The models of ``model_list`` (``build_model_list``'s result) to read, in its order. Pure.

    ``requested`` is ``--models``: None keeps every model. Otherwise only the models whose label
    is requested are kept, and **every** requested label must be one ``model_list`` holds: an
    unknown label raises ``RuntimeError`` naming the labels it does hold. That is stricter than
    ``scoped_pipeline_run.py``, which raises only when no label matches: a reader must not drop a
    mistyped label silently.
    """
    models = list(model_list)
    if requested is None:
        return models

    known = [m["label"] for m in models]
    unknown = [label for label in requested if label not in known]
    if len(unknown) > 0:
        raise RuntimeError(
            f"extract: --models names {', '.join(unknown)}, which "
            "config.model_list.build_model_list does not return. Models it returns: "
            f"{', '.join(known)}."
        )

    return [m for m in models if m["label"] in requested]


def available_run_labels(pool) -> List[str]:
    """
    The names of the runs this datastore holds, in sorted order.

    They are read from the ``store_tag`` class of the structured inventory,
    ``datastorekit.store_inventory.read_inventory(pool.primary, pool.factories)`` (the registry the
    pool was given), which reads that replicated class from **every** shard and compares the
    copies. This needs no lookup key and no knowledge of what the store contains -- which is the
    property that makes the "exactly one run" case answerable without the user saying anything.
    The answer is every ``Run_`` label in ``store_tag``, including one that no record carries:
    whether a run with no products counts is a question about run identity, not about the
    inventory.

    **A problem in the ``store_tag`` class is a refusal** (``RuntimeError``, naming it): if the
    copies diverge across shards, which runs the store holds is ambiguous. Problems in other
    classes do not affect the run labels.

    **The pool is open when this runs**, which the reader does not assume. The extract scripts call
    it after the ``ShardedPool`` constructor has returned; the constructor waits on every actor, so
    each actor's opening writes have committed, and nothing writes until the script's first
    ``object_get``. The reader opens every file read-only and refuses a store with a journal file
    beside it, which still guards the case where something is writing.
    """
    inventory = read_inventory(pool.primary, pool.factories)
    store_tag = inventory["store_tag"]

    if len(store_tag.problems) > 0:
        raise RuntimeError(
            "extract: cannot tell which runs this datastore holds, because its store_tag class "
            "has problems: " + "; ".join(store_tag.problems)
        )

    return sorted(
        {
            label[len(RUN_LABEL_TAG_PREFIX) :]
            for label in (record.key["label"] for record in store_tag.records)
            if isinstance(label, str) and label.startswith(RUN_LABEL_TAG_PREFIX)
        }
    )


def choose_run_label(
    available: Sequence[str], requested: Optional[str]
) -> RunSelection:
    """
    Decide which run to read, from the names a datastore holds and what the user asked for.

    Pure: it takes the label set rather than the pool, so the cases below can be tested without a
    datastore. It returns a RunSelection whose ``tags`` is empty -- materialising the store_tag
    objects needs the pool and is :func:`resolve_run_selection`'s job. A datastore with no run
    labels is refused: it is not read as an unnamed run.
    """
    available = list(available)

    if requested is not None:
        if requested not in available:
            known = (
                ", ".join(available)
                if len(available) > 0
                else "none (this datastore records no runs)"
            )
            raise RuntimeError(
                f'extract: this datastore holds no run named "{requested}". Runs present: '
                f"{known}."
            )
        return RunSelection(
            label=requested,
            tags=[],
            description=f'reading run "{requested}" (selected with --run-label)',
        )

    if len(available) == 0:
        raise RuntimeError(
            "extract: this datastore records no runs: its store_tag table holds no label "
            f'beginning "{RUN_LABEL_TAG_PREFIX}", which main.py writes with everything it '
            "computes. There is nothing to read."
        )

    if len(available) == 1:
        return RunSelection(
            label=available[0],
            tags=[],
            description=(
                f'reading run "{available[0]}", the only run in this datastore (no --run-label '
                f"given)"
            ),
        )

    raise RuntimeError(
        "extract: this datastore holds more than one run and none was selected. Runs present: "
        f"{', '.join(available)}. Choose one with --run-label."
    )


def resolve_run_selection(pool, requested: Optional[str]) -> RunSelection:
    """
    :func:`choose_run_label` against the runs this datastore actually holds, with the chosen
    run's store_tag materialised so that it can be passed straight to ``pool.object_get``.
    """
    selection = choose_run_label(available_run_labels(pool), requested)

    tag = ray.get(pool.object_get("store_tag", label=run_label_tag(selection.label)))

    return selection._replace(tags=[tag])


def describe_background_generation(model) -> str:
    """
    Which generation of the source grid a BackgroundModel row belongs to, as a printable string.

    ``_source_grid_identity`` is set by ObjectFactories/BackgroundModel.py's
    build() to the (construction version, digest) of the row it found. It is None when build()
    found no row, which is a model the datastore holds no background for: that has no generation
    to report, and is said so rather than defaulted. The extract_*.py scripts call
    :func:`require_background` first, which stops a model in that case, so they never print it.
    """
    identity = getattr(model, "_source_grid_identity", None)
    if identity is None:
        return "no grid generation (the datastore holds no background model for it)"

    construction, digest = identity
    return f"source grid construction version {construction}, digest {digest}"


# ---------------------------------------------------------------------------------------------
# a model the datastore holds no background for (prompts/a3-v2-readiness, prompt 03)
# ---------------------------------------------------------------------------------------------

# Each script's run_pipeline looks its model's BackgroundModel up first and cannot go on without
# it. A store built for some models only (A3 v2's holds LambdaCDM's background and not
# QCD_Cosmology's) is not an error for the models it holds: the model it lacks is skipped, saying
# so, and the script exits non-zero only if it read no model at all.

NO_BACKGROUND_REASON = "the datastore holds no background model for it"


class NoBackgroundModel(Exception):
    """Raised by :func:`require_background` inside a script's ``run_pipeline``, and caught by
    :func:`read_models`, which skips the model. Not a ``RuntimeError``: it is not a failure.
    """

    def __init__(self, model_label: str):
        self.model_label = model_label
        super().__init__(f"{model_label}: {NO_BACKGROUND_REASON}")


def require_background(model, model_label: str) -> None:
    """Called in ``run_pipeline`` just after the ``BackgroundModel`` lookup: if the store holds no
    background for this model, stop this model's pipeline (:func:`read_models` skips it).
    """
    if not model.available:
        raise NoBackgroundModel(model_label)


def read_models(model_list: Sequence[dict], run_pipeline) -> List[str]:
    """
    The scripts' model loop: ``run_pipeline(model_data)`` for every model, in order. A model whose
    ``run_pipeline`` stops at :func:`require_background` is skipped with one line naming it, and
    the loop goes on to the next. Returns the labels read. If no model was read, raises
    ``SystemExit`` with a message naming every model skipped and why, so the script exits 1.
    """
    read = []
    skipped = []
    for model_data in model_list:
        label = model_data["label"]
        try:
            run_pipeline(model_data)
        except NoBackgroundModel as e:
            if e.model_label != label:
                raise
            print(f"\n>> SKIPPING MODEL {label}: {NO_BACKGROUND_REASON}")
            skipped.append(label)
            continue
        read.append(label)

    if len(read) == 0:
        if len(skipped) > 0:
            why = "; ".join(
                f"{label} was skipped: {NO_BACKGROUND_REASON}" for label in skipped
            )
        else:
            why = "the model list is empty"
        raise SystemExit(f"extract: no model was read. {why}.")

    return read


# ---------------------------------------------------------------------------------------------
# the (q, r) pairs a QuadSource reader asks for (prompts/a3-v2-readiness, prompt 07a)
# ---------------------------------------------------------------------------------------------


def quad_source_pairs(
    k_exits: Iterable[wavenumber_exit_time],
) -> List[Tuple[wavenumber_exit_time, wavenumber_exit_time]]:
    """
    The (q, r) pairs of ``k_exits`` a reader may look a ``QuadSource`` up for, q <= r. Pure.

    A store holds ``QuadSource`` rows for q <= r only: main.py's ``--quad-source-queue`` pairs its
    k with ``itertools.combinations_with_replacement`` over a ``wavenumber_exit_time_array``, which
    sorts its members ascending in k and drops duplicates. A reader's lookup is labels-only, so a
    q > r pair matches no row, and the lookup returns an unpopulated object rather than the row for
    (r, q). The pairs are therefore made through ``wavenumber_exit_time_array`` too, so that the
    reader's order and the build's are one order by construction, whatever order ``k_exits`` is in
    (``random.sample`` returns its draw in random order).
    """
    return list(
        itertools.combinations_with_replacement(wavenumber_exit_time_array(k_exits), 2)
    )


def require_quad_source(source) -> None:
    """
    Called by a reader before it reads a ``QuadSource``'s ``values`` or ``functions``: if the
    labels-only lookup matched no stored row, raise ``RuntimeError`` naming the (q, r) asked for.

    The factory's labels-only miss is an unpopulated ``QuadSource``, whose ``values`` would raise
    "values has not yet been populated", naming neither k. A miss is an error, not a skip: a
    reader asks only for pairs of k the store itself holds, so a miss means the store lacks a row
    it should have.
    """
    if source.available:
        return

    q_exit: wavenumber_exit_time = source._q_exit
    r_exit: wavenumber_exit_time = source._r_exit
    raise RuntimeError(
        "extract: no stored QuadSource matched "
        f"q = {q_exit.k.k_inv_Mpc} /Mpc (wavenumber_exit_time store_id {q_exit.store_id}), "
        f"r = {r_exit.k.k_inv_Mpc} /Mpc (wavenumber_exit_time store_id {r_exit.store_id}) "
        "under this run's tags. A store holds QuadSource rows for q <= r only."
    )


TEXT_DISPLACEMENT_MULTIPLIER = 0.85

TOP_ROW = 1.12
MIDDLE_ROW = 1.07
BOTTOM_ROW = 1.02

LEFT_COLUMN = 0.0
MIDDLE_COLUMN = 0.4
RIGHT_COLUMN = 0.85

BOTTOM_MARGIN = 0.0


def safe_fabs(x: Optional[float]) -> Optional[float]:
    if x is None:
        return None

    return fabs(x)


# How far above the function it is compared with a comparison curve is still drawn, in decades.
# This is a plotting choice, not a physical bound: a comparison curve more than three decades above
# the function it is compared with carries no information on a shared log axis, and one far enough
# above it (the constant-w form outside its domain reached 7.57e+243 in A3 v2) breaks the axis
# itself (prompts/handover, [08-the-gkwkb-reader-fails-plotting-…]).
ANALYTIC_PLOT_DECADES = 3


def sensible_log_points(
    points: Iterable[Tuple[float, Optional[float]]],
    reference_values: Iterable[Optional[float]],
    decades: float = ANALYTIC_PLOT_DECADES,
    signed: bool = False,
) -> List[Tuple[float, float]]:
    """
    The points of a comparison curve that are sensible to plot beside the function it is compared
    with (prompts/handover prompt 09 §2).

    A point ``(x, y)`` is kept when ``y`` is not None, is finite, is non-zero, and ``|y|`` is no more
    than ``10**decades`` times the largest finite non-zero ``|value|`` in ``reference_values`` (the
    quantity being compared against, ``|G|`` on the same plot). With an empty or all-None reference,
    every finite non-zero point is kept. The order of ``points`` is kept.

    The kept points are returned as ``(x, |y|)`` for a log axis, or as ``(x, y)`` with their sign
    when ``signed`` is True, for a linear one. The rule deciding which points are kept is the same
    in both forms; the boundary is applied to ``|y|``.
    """
    reference = [
        fabs(value)
        for value in reference_values
        if value is not None and isfinite(value) and value != 0.0
    ]
    ceiling = max(reference) * 10.0 ** decades if len(reference) > 0 else None

    kept = []
    for x, y in points:
        if y is None or not isfinite(y) or y == 0.0:
            continue

        abs_y = fabs(y)
        if ceiling is not None and abs_y > ceiling:
            continue

        kept.append((x, y if signed else abs_y))

    return kept


def safe_div(x: Optional[float], y: float) -> Optional[float]:
    if x is None or y is None:
        return None

    try:
        return x / y
    except ZeroDivisionError:
        pass

    return None


def set_loglinear_axes(ax):
    ax.set_xscale("log")
    ax.set_yscale("linear")
    ax.legend(loc="best")
    ax.grid(True)
    ax.xaxis.set_inverted(True)


def set_loglog_axes(ax):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(loc="best")
    ax.grid(True)
    ax.xaxis.set_inverted(True)


def set_linear_axes(ax):
    ax.set_xscale("linear")
    ax.set_yscale("linear")
    ax.legend(loc="best")
    ax.grid(True)
    ax.xaxis.set_inverted(True)


# Matplotlib line style from https://matplotlib.org/stable/gallery/lines_bars_and_markers/linestyles.html
#      ('loosely dotted',        (0, (1, 10))),
#      ('dotted',                (0, (1, 1))),
#      ('densely dotted',        (0, (1, 1))),
#      ('long dash with offset', (5, (10, 3))),
#      ('loosely dashed',        (0, (5, 10))),
#      ('dashed',                (0, (5, 5))),
#      ('densely dashed',        (0, (5, 1))),
#
#      ('loosely dashdotted',    (0, (3, 10, 1, 10))),
#      ('dashdotted',            (0, (3, 5, 1, 5))),
#      ('densely dashdotted',    (0, (3, 1, 1, 1))),
#
#      ('dashdotdotted',         (0, (3, 5, 1, 5, 1, 5))),
#      ('loosely dashdotdotted', (0, (3, 10, 1, 10, 1, 10))),
#      ('densely dashdotdotted', (0, (3, 1, 1, 1, 1, 1)))]

LOOSE_DASHED = (0, (4, 4))
LOOSE_DOTTED = (0, (1, 2))


def add_zexit_lines(ax, k_exit: wavenumber_exit_time, col1: str = "b", col2: str = "r"):
    ax.axvline(k_exit.z_exit_subh_e3, linestyle=(0, (1, 1)), color=col1)  # dotted
    ax.axvline(k_exit.z_exit_subh_e5, linestyle=(0, (1, 1)), color=col1)  # dotted
    ax.axvline(k_exit.z_exit_suph_e3, linestyle=(0, (1, 1)), color=col1)  # dotted
    ax.axvline(
        k_exit.z_exit, linestyle=(0, (3, 1, 1, 1)), color=col2
    )  # densely dashdotted
    trans = ax.get_xaxis_transform()
    ax.text(
        TEXT_DISPLACEMENT_MULTIPLIER * k_exit.z_exit_suph_e3,
        0.75,
        "$-3$ e-folds",
        transform=trans,
        fontsize="x-small",
        color="b",
    )
    ax.text(
        TEXT_DISPLACEMENT_MULTIPLIER * k_exit.z_exit_subh_e3,
        0.85,
        "$+3$ e-folds",
        transform=trans,
        fontsize="x-small",
        color="b",
    )
    ax.text(
        TEXT_DISPLACEMENT_MULTIPLIER * k_exit.z_exit_subh_e5,
        0.75,
        "$+5$ e-folds",
        transform=trans,
        fontsize="x-small",
        color="b",
    )
    ax.text(
        TEXT_DISPLACEMENT_MULTIPLIER * k_exit.z_exit,
        0.92,
        "re-entry",
        transform=trans,
        fontsize="x-small",
        color="r",
    )


def add_GkSourcePolicyData_lines(ax, GkPolicy):
    trans = ax.get_xaxis_transform()
    if GkPolicy.type == "mixed" and GkPolicy.crossover_z is not None:
        ax.axvline(
            GkPolicy.crossover_z, linestyle=(5, (10, 3)), color="m"
        )  # long dash with offset
        ax.text(
            TEXT_DISPLACEMENT_MULTIPLIER * GkPolicy.crossover_z,
            0.15,
            "crossover_z",
            transform=trans,
            fontsize="x-small",
            color="m",
        )
    if (
        GkPolicy.type == "mixed" or GkPolicy.type == "WKB"
    ) and GkPolicy.Levin_z is not None:
        ax.axvline(
            GkPolicy.Levin_z, linestyle=(0, (5, 10)), color="m"
        )  # loosely dashed
        ax.text(
            TEXT_DISPLACEMENT_MULTIPLIER * GkPolicy.Levin_z,
            0.05,
            "Levin boundary",
            transform=trans,
            fontsize="x-small",
            color="m",
        )


def add_k_labels(
    ax,
    k_exit: Optional[wavenumber_exit_time],
    q_exit: Optional[wavenumber_exit_time],
    r_exit: Optional[wavenumber_exit_time],
):
    if k_exit is not None:
        ax.text(
            LEFT_COLUMN,
            BOTTOM_ROW,
            f"$k$ = {k_exit.k.k_inv_Mpc:.5g} Mpc$^{{-1}}$",
            transform=ax.transAxes,
            fontsize="x-small",
        )

    if q_exit is not None:
        ax.text(
            MIDDLE_COLUMN,
            BOTTOM_ROW,
            f"$q$ =  {q_exit.k.k_inv_Mpc:.5g} Mpc$^{{-1}}$",
            transform=ax.transAxes,
            fontsize="x-small",
        )

    if r_exit is not None:
        ax.text(
            RIGHT_COLUMN,
            BOTTOM_ROW,
            f"$r$ = {r_exit.k.k_inv_Mpc:.5g} Mpc$^{{-1}}$",
            transform=ax.transAxes,
            fontsize="x-small",
        )


def add_simple_plot_labels(
    ax,
    z_source: Optional[redshift] = None,
    z_response: Optional[redshift] = None,
    k_exit: Optional[wavenumber_exit_time] = None,
    q_exit: Optional[wavenumber_exit_time] = None,
    r_exit: Optional[wavenumber_exit_time] = None,
    model_label: str = "LambdaCDM",
):
    add_k_labels(ax, k_exit, q_exit, r_exit)

    if z_source is not None:
        ax.text(
            LEFT_COLUMN,
            MIDDLE_ROW,
            f"z-source: {z_source.z:.5g}",
            transform=ax.transAxes,
            fontsize="x-small",
        )
    elif z_response is not None:
        ax.text(
            LEFT_COLUMN,
            MIDDLE_ROW,
            f"z-response: {z_response.z:.5g}",
            transform=ax.transAxes,
            fontsize="x-small",
        )

    if model_label is not None:
        ax.text(
            RIGHT_COLUMN,
            MIDDLE_ROW,
            f"Model: {model_label}",
            transform=ax.transAxes,
            fontsize="x-small",
        )


def add_GkSource_plot_labels(
    ax, Gk: GkSource, GkPolicy: GkSourcePolicyData, model_label: str = "LambdaCDM"
):
    k_exit: wavenumber_exit_time = Gk._k_exit
    fns: GkSourceFunctions = GkPolicy.functions

    # TOP ROW
    if fns.WKB_region is not None:
        ax.text(
            LEFT_COLUMN,
            TOP_ROW,
            f"WKB region: ({fns.WKB_region[0]:.3g}, {fns.WKB_region[1]:.3g})",
            transform=ax.transAxes,
            fontsize="x-small",
        )

    if fns.numeric_region is not None:
        ax.text(
            MIDDLE_COLUMN,
            TOP_ROW,
            f"Numeric region: ({fns.numeric_region[0]:.3g}, {fns.numeric_region[1]:.3g})",
            transform=ax.transAxes,
            fontsize="x-small",
        )

    ax.text(
        RIGHT_COLUMN,
        TOP_ROW,
        f"Model: {model_label}",
        transform=ax.transAxes,
        fontsize="x-small",
    )

    # MIDDLE ROW
    if fns.type is not None:
        ax.text(
            LEFT_COLUMN,
            MIDDLE_ROW,
            f"Type: {fns.type}",
            transform=ax.transAxes,
            fontsize="x-small",
        )

    if fns.quality is not None:
        ax.text(
            MIDDLE_COLUMN,
            MIDDLE_ROW,
            f"Quality: {fns.quality}",
            transform=ax.transAxes,
            fontsize="x-small",
        )

    if fns.phase is not None:
        ax.text(
            RIGHT_COLUMN,
            MIDDLE_ROW,
            f"Chunks: {fns.phase.num_chunks}",
            transform=ax.transAxes,
            fontsize="x-small",
        )

    # BOTTOM ROW
    ax.text(
        LEFT_COLUMN,
        BOTTOM_ROW,
        f"z-response: {Gk.z_response.z:.5g}",
        transform=ax.transAxes,
        fontsize="x-small",
    )
    ax.text(
        MIDDLE_COLUMN,
        BOTTOM_ROW,
        f"z-exit: {k_exit.z_exit:.5g}",
        transform=ax.transAxes,
        fontsize="x-small",
    )
    ax.text(
        RIGHT_COLUMN,
        BOTTOM_ROW,
        f"$k$ = {k_exit.k.k_inv_Mpc:.5g} Mpc$^{{-1}}$",
        transform=ax.transAxes,
        fontsize="x-small",
    )

    # BOTTOM MARGIN
    ax.text(
        LEFT_COLUMN,
        BOTTOM_MARGIN,
        f"policy: {GkPolicy.policy.label}",
        transform=ax.transAxes,
        fontsize="x-small",
    )


def add_region_labels(
    ax,
    z_min_quad,
    z_max_quad,
    z_min_Levin,
    z_max_Levin,
    model_label: str = "LambdaCDM",
):
    if z_min_quad is not None and z_max_quad is not None:
        ax.text(
            LEFT_COLUMN,
            MIDDLE_ROW,
            f"numeric: [{z_min_quad.z:.5g}, {z_max_quad.z:.5g}]",
            transform=ax.transAxes,
            fontsize="x-small",
        )
    if z_min_Levin is not None and z_max_Levin is not None:
        ax.text(
            RIGHT_COLUMN,
            MIDDLE_ROW,
            f"WKB Levin: [{z_min_Levin.z:.5g}, {z_max_Levin.z:.5g}]",
            transform=ax.transAxes,
            fontsize="x-small",
        )

    ax.text(
        RIGHT_COLUMN,
        TOP_ROW,
        f"Model: {model_label}",
        transform=ax.transAxes,
        fontsize="x-small",
    )
