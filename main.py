import argparse
import itertools
import json
import sys
import time
from datetime import datetime
from math import sqrt
from pathlib import Path
from typing import List, Optional

import numpy as np
import ray
from pandas import DataFrame

from ComputeTargets import (
    TkNumericIntegration,
    GkNumericIntegration,
    GkWKBIntegration,
    QuadSource,
    GkNumericValue,
    GkWKBValue,
    GkSource,
    QuadSourceIntegral,
    ConstantWSourceIntegral,
    GkSourceProxy,
    GkSourcePolicyData,
    ModelProxy,
    BackgroundModel,
    BesselPhaseProxy,
    TkWKBIntegration,
)
from ComputeTargets.BackgroundModel import _cosmology_break_points
from ComputeTargets.GkSource import GkSource_parent_set_of_serials
from ComputeTargets.source_grid_density import (
    phase_residual_integrand,
    residual_node_range,
)
from CosmologyConcepts import (
    wavenumber,
    redshift,
    wavenumber_array,
    wavenumber_exit_time,
    wavenumber_exit_time_array,
    redshift_array,
    redshift_grid_digest,
    build_z_sample,
    SOURCE_GRID_CONSUMER_TARGET_RAD,
    SOURCE_GRID_CROSSING_MASK_U,
    SOURCE_GRID_CUBIC_ERROR_CONST,
    SOURCE_GRID_CURVATURE_FD_STEP_U,
    SOURCE_GRID_CURVATURE_STEP_U,
    SOURCE_GRID_SPLINE_EDGE_FACTOR,
    SOURCE_GRID_SPLINE_EDGE_INTERVALS,
)
from CosmologyConcepts.wavenumber import (
    SOURCE_GRID_CONSTRUCTION_VERSION,
    SOURCE_GRID_MAX_GUARDED_FRACTION,
)
from datastorekit.SQL.ProfileAgent import ProfileAgent
from datastorekit.SQL.ShardedPool import ShardedPool
from LiouvilleGreen.bessel_phase import bessel_phase
from MetadataConcepts import GkSourcePolicy, QuadSourcePolicy
from Quadrature.integration_metadata import IntegrationSolver
from raypoolkit import RayWorkPool
from Units import Mpc_units
from config.defaults import (
    DEFAULT_FLOAT_PRECISION,
    DEFAULT_GK_NUMERIC_ABS_TOLERANCE,
    DEFAULT_GK_NUMERIC_REL_TOLERANCE,
    DEFAULT_HEXIT_ABS_TOLERANCE,
    DEFAULT_HEXIT_REL_TOLERANCE,
    DEFAULT_QUADRATURE_RTOL,
    DEFAULT_QUADRATURE_ATOL,
    DEFAULT_QUADSOURCE_POLICY_1PT5,
    DEFAULT_TK_NUMERIC_ABS_TOLERANCE,
    DEFAULT_TK_NUMERIC_REL_TOLERANCE,
)
from config.datastore import (
    drop_groups,
    factories,
    serial_batch_sizes,
    tables_to_drop,
)
from config.model_list import build_model_list
from config.ray_local import RAY_TEMP_DIR
from config.sharding import (
    replicated_tables,
    sharded_tables,
    shard_key_wavenumber_store_id,
    shard_key_type,
    read_table_config,
)
from extract_common import run_label_tag, source_grid_construction_tag
from datastorekit.store_inventory import read_inventory
from tools.inventory_report import format_inventory_report
from utilities import grouper, format_time, WallclockTimer

DEFAULT_LABEL = "SecondaryGWKit-test"
DEFAULT_TIMEOUT = 60
DEFAULT_SHARDS = 20
DEFAULT_RAY_ADDRESS = "local"
DEFAULT_SOURCE_SAMPLES_PER_LOG10_Z = 100
DEFAULT_RESPONSE_SAMPLES_SPARSENESS = 12
DEFAULT_ZEND = 0.1

# The name of a run, when the user does not supply one (prompt 14 of
# prompts/qcd-background-audit). It is carried as a store_tag by everything the run writes, and it
# is also a *selection criterion*: every tagged lookup below filters on it, in the manner of
# TkProductionTag / GkProductionTag, so that a run's objects are exactly the objects tagged with
# its name.
#
# **It is deliberately a fixed string and not a generated unique one.** Because the label is in
# the lookup key, a label that changed from run to run would make every unlabelled run miss every
# object in the store and recompute a pipeline whose measured cost is 15,020 objects for a
# single-model 5x5-wavenumber run (log 11 section 5). A fixed default instead means that
# unlabelled runs all extend one run, which is the behaviour every run before prompt 14 had;
# naming a run is then something the user opts into, and reusing a name deliberately -- to
# complete or extend a run that was interrupted -- is the same gesture as not naming one at all.
DEFAULT_RUN_LABEL = "default"

MIN_NOTIFY_INTERVAL = 5 * 60

allowed_drop_actions = list(drop_groups)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--database",
    type=str,
    default=None,
    help="read/write work items using the specified database cache",
)
parser.add_argument(
    "--job-name",
    default=DEFAULT_LABEL,
    help="specify a label for this job (used to identify integrations and other numerical products)",
)
parser.add_argument(
    "--run-label",
    type=str,
    default=DEFAULT_RUN_LABEL,
    help=(
        "name this run. The name is carried as a tag by every object the run writes and is part "
        "of every lookup it makes, so a new name starts a new run and computes it from scratch, "
        "while re-using a name extends the run of that name. extract_*.py selects on it with "
        "--run-label"
    ),
)
parser.add_argument(
    "--shards",
    type=int,
    default=DEFAULT_SHARDS,
    help="specify number of shards to be used when creating a new datastore",
)
parser.add_argument(
    "--db-timeout",
    type=int,
    default=DEFAULT_TIMEOUT,
    help="specify connection timeout for database layer",
)
parser.add_argument(
    "--profile-db",
    type=str,
    default=None,
    help="write profiling and performance data to the specified database",
)
parser.add_argument(
    "--source-samples-log10z",
    type=int,
    default=DEFAULT_SOURCE_SAMPLES_PER_LOG10_Z,
    help=(
        "specify the base number of z-sample points per log10(z) for the source term; "
        "the curvature criterion of docs/qcd-background-verification.md §10 may refine "
        "individual intervals above this density, capped so that no interval is ever "
        "coarser than this uniform lattice would have made it "
        "(SOURCE_GRID_MAX_SPACING_FACTOR)"
    ),
)
parser.add_argument(
    "--response-sparseness",
    type=int,
    default=DEFAULT_RESPONSE_SAMPLES_SPARSENESS,
    help="specify sparseness of response z-sample points relative to source sample",
)
parser.add_argument(
    "--Tk-numeric-queue",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="run the TkNumeric transfer function work queue",
)
parser.add_argument(
    "--Tk-WKB-queue",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="run the TkWKB transfer function work queue",
)
parser.add_argument(
    "--quad-source-queue",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="run the Quad?Source work queue",
)
parser.add_argument(
    "--Gk-numeric-queue",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="run the GkNumeric Green's function work queue",
)
parser.add_argument(
    "--Gk-WKB-queue",
    default=True,
    action=argparse.BooleanOptionalAction,
    help="run the GkWKB Green's function work queue",
)
parser.add_argument(
    "--Gk-source-queue",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="run the GkSource builder work queue",
)
parser.add_argument(
    "--quad-source-integral-queue",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="run the QuadSourceIntegral work queue",
)
parser.add_argument(
    "--constant-w-integral-queue",
    action=argparse.BooleanOptionalAction,
    default=False,
    help=(
        "run the ConstantWSourceIntegral work queue: the source integral of a universe of constant "
        "w (radiation), for comparison with each QuadSourceIntegral. It needs nothing from the "
        "other queues but the background, so it can be run later on a finished store"
    ),
)
parser.add_argument(
    "--zend",
    type=float,
    default=DEFAULT_ZEND,
    help="specify final redshift",
)
parser.add_argument(
    "--prune-unvalidated",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="prune unvalidated data from the datastore during startup",
)
parser.add_argument(
    "--drop",
    type=str,
    nargs="+",
    default=[],
    choices=allowed_drop_actions,
    help="drop one or more data categories",
    action="extend",
)
parser.add_argument(
    "--dump-incomplete",
    type=str,
    default=None,
    help="directory to be used to dump details of incomplete GkSource objects for diagnostic purposes (only dumps computed objects, not those deserialized from the datastore)",
)
parser.add_argument(
    "--ray-address",
    default=DEFAULT_RAY_ADDRESS,
    type=str,
    help=(
        "address of the Ray cluster to connect to. The default, 'local', starts a fresh Ray "
        "instance for this run and never attaches to one already running; pass 'auto' or "
        "host:port to attach"
    ),
)
parser.add_argument(
    "--inventory",
    action="store_true",
    default=False,
    help=(
        "report the contents of the closed datastore, grouped by category, and exit without "
        "running any compute. Read-only and needs no Ray: it never creates, prunes or drops "
        "anything, refuses --drop, and ignores --prune-unvalidated, --shards, --db-timeout, "
        "--profile-db and --ray-address"
    ),
)
parser.add_argument(
    "--inventory-verbose",
    action="store_true",
    default=False,
    help=(
        "with --inventory, list every record instead of at most five per tag set, and print "
        "floats in full (repr) instead of to six significant figures"
    ),
)
args = parser.parse_args()

if args.database is None:
    parser.print_help()
    sys.exit()

# --inventory reads the closed store read-only (datastorekit.store_inventory.read_inventory), before
# anything below can start Ray, build a ProfileAgent or open a ShardedPool -- whose open would run
# --drop, create missing tables and, by default, prune unvalidated rows. It never creates a store:
# a path that does not exist is refused by the reader
if args.inventory:
    if len(args.drop) > 0:
        print(
            f"!! --inventory is read-only and does not drop anything; it refuses --drop "
            f"({', '.join(args.drop)}). Run the drop without --inventory",
            file=sys.stderr,
        )
        sys.exit(2)
    try:
        inventory = read_inventory(args.database, factories)
    except RuntimeError as e:
        print(f"!! --inventory: {e}", file=sys.stderr)
        sys.exit(1)
    print(
        format_inventory_report(
            inventory, args.database, verbose=args.inventory_verbose
        )
    )
    sys.exit(0)

# connect to Ray on the supplied address. The default, 'local', starts a fresh instance for this
# process and never attaches to one already running (handover prompt 05); 'auto' or host:port
# attaches. The temp dir (config/ray_local.py), which lets the shared rehearsal lock see this
# instance, is given only with 'local': with 'auto' it would change which cluster Ray finds, and
# with host:port it would split this driver's files from the cluster's
ray.init(
    address=args.ray_address,
    _temp_dir=RAY_TEMP_DIR if args.ray_address == "local" else None,
)

VERSION_LABEL = "2025.1.1"

specified_drop_actions = [x.lower() for x in args.drop]
drop_actions = [x for x in specified_drop_actions if x in allowed_drop_actions]
drop_tables = tables_to_drop(drop_actions)

# instantiate a ProfileAgent to profile database operations; this is passed as an argument to ShardedPool below
profile_agent = None
if args.profile_db is not None:
    if args.job_name is not None:
        label = f'{VERSION_LABEL}-jobname-"{args.job_name}"-primarydb-"{args.database}"-shards-{args.shards}-{datetime.now().replace(microsecond=0).isoformat()}'
    else:
        label = f'{VERSION_LABEL}-primarydb-"{args.database}"-shards-{args.shards}-{datetime.now().replace(microsecond=0).isoformat()}'

    profile_agent = ProfileAgent.options(name="ProfileAgent").remote(
        db_name=args.profile_db,
        timeout=args.db_timeout,
        label=label,
    )


def closes_triangle(
    k: wavenumber_exit_time, q: wavenumber_exit_time, r: wavenumber_exit_time
) -> bool:
    """Return True if the physical wavenumbers (k, q, r) can close a triangle, |q-r| <= k <= q+r,
    the condition for r = |k - q| to have a solution theta in [0, pi] in the source integrand of
    spec 03 Sec 0.3; boundary points are kept using a relative tolerance of DEFAULT_FLOAT_PRECISION.
    """
    k_val = k.k.k
    q_val = q.k.k
    r_val = r.k.k

    tol = DEFAULT_FLOAT_PRECISION * max(k_val, q_val, r_val)
    return (abs(q_val - r_val) - tol) <= k_val <= (q_val + r_val + tol)


def source_integral_work_items(
    z_response_sample, source_k_exit_times, response_k_exit_times, label: str
) -> list:
    """The (z_response, k, q, r) for which there is a source time integral. The QuadSourceIntegral
    and ConstantWSourceIntegral stages both take their work from here, so that the second has a row
    to compare with every row of the first.
    """
    # by placing the shard key last in the product, the idea is to balance out how many shards get used in each
    # batch of work. The intention is to balance the load on the datastore, to help maximize throughput.
    work_items = itertools.product(
        z_response_sample,
        itertools.combinations_with_replacement(source_k_exit_times, 2),
        response_k_exit_times,
    )
    work_items = [(z, k, q, r) for z, (q, r), k in work_items]

    # a (k, q, r) triple has no theta in [0, pi] realizing r = |k - q| unless it closes a
    # triangle (spec 03 Sec 0.3); computing an integral for such a triple is pure waste
    num_before_triangle_filter = len(work_items)
    work_items = [(z, k, q, r) for z, k, q, r in work_items if closes_triangle(k, q, r)]
    num_after_triangle_filter = len(work_items)
    print(
        f"   @@ {label} triangle filter: kept {num_after_triangle_filter} of "
        f"{num_before_triangle_filter} (k,q,r) triples "
        f"({100.0 * num_after_triangle_filter / num_before_triangle_filter:.2f}%)"
    )
    return work_items


def build_QuadSourceIntegral_payload(
    z_response: redshift,
    k: wavenumber_exit_time,
    q: wavenumber_exit_time,
    r: wavenumber_exit_time,
    Gk_cache: dict,
    source_cache: dict,
    Tk_numeric_cache: dict,
    Tk_WKB_cache: dict,
    b_value: float,
    Bessel_0pt5_proxy: BesselPhaseProxy,
    Bessel_2pt5_proxy: BesselPhaseProxy,
) -> dict:
    """Assemble the compute() payload for one QuadSourceIntegral work item (z_response, k, q, r)
    from the per-batch lookup caches.

    The four transfer-function objects are required by
    QuadSourceIntegral.REQUIRED_PAYLOAD_KEYS: since prompt 08 of prompts/source-remediation the
    integrand below the numeric/Liouville-Green hand-over of T_q or T_r is assembled from
    ComputeTargets.TkSourceFunctions rather than read from the QuadSource spline (which now
    carries only the smooth part of the source term), so the numeric and WKB representations of
    both transfer functions have to travel with the work item (audit 2026-09 A2, A4).

    Every cache is keyed by store_id: Gk_cache by (k, z_response), source_cache by (q, r), and
    the two transfer-function caches by the wavenumber_exit_time of the mode. Raises RuntimeError,
    after printing the same "!! MISSING DATA WARNING" lines the rest of this stage uses, if any
    ingredient is not available."""
    GkPolicy: GkSourcePolicyData = Gk_cache[(k.store_id, z_response.store_id)]
    source: QuadSource = source_cache[(q.store_id, r.store_id)]

    Tq_numeric: TkNumericIntegration = Tk_numeric_cache[q.store_id]
    Tr_numeric: TkNumericIntegration = Tk_numeric_cache[r.store_id]
    Tq_WKB: TkWKBIntegration = Tk_WKB_cache[q.store_id]
    Tr_WKB: TkWKBIntegration = Tk_WKB_cache[r.store_id]

    missing_data = False
    if not GkPolicy.available:
        missing_data = True
        print(
            f"!! MISSING DATA WARNING ({datetime.now().replace(microsecond=0).isoformat()}) when building QuadSourceIntegral: GkSource for k={k.k.k_inv_Mpc:.5g}/Mpc, z_response={z_response.z:.5g}"
        )
    if not source.available:
        missing_data = True
        print(
            f"!! MISSING DATA WARNING ({datetime.now().replace(microsecond=0).isoformat()}) when building QuadSourceIntegral: QuadSource for q={q.k.k_inv_Mpc:.5g}/Mpc, r={r.k.k_inv_Mpc:.5g}/Mpc"
        )
    for obj_label, obj, mode_label, mode in [
        ("TkNumericIntegration", Tq_numeric, "q", q),
        ("TkWKBIntegration", Tq_WKB, "q", q),
        ("TkNumericIntegration", Tr_numeric, "r", r),
        ("TkWKBIntegration", Tr_WKB, "r", r),
    ]:
        if not obj.available:
            missing_data = True
            print(
                f"!! MISSING DATA WARNING ({datetime.now().replace(microsecond=0).isoformat()}) when building QuadSourceIntegral: {obj_label} for {mode_label}={mode.k.k_inv_Mpc:.5g}/Mpc"
            )

    if missing_data:
        raise RuntimeError(
            f"QuadSourceIntegral builder: missing or incomplete source data for k={k.k.k_inv_Mpc:.5g}/Mpc, q={q.k.k_inv_Mpc:.5g}/Mpc, r={r.k.k_inv_Mpc:.5g}/Mpc"
        )

    return {
        "GkPolicy": GkPolicy,
        "source": source,
        "b": b_value,
        "Bessel_0pt5": Bessel_0pt5_proxy,
        "Bessel_2pt5": Bessel_2pt5_proxy,
        "Tq_numeric": Tq_numeric,
        "Tq_WKB": Tq_WKB,
        "Tr_numeric": Tr_numeric,
        "Tr_WKB": Tr_WKB,
    }


def Gk_WKB_numeric_parent(
    k_exit: wavenumber_exit_time, z_source: redshift, Gk: GkNumericIntegration
) -> Optional[GkNumericIntegration]:
    """The Gk WKB stage's choice between a row seeded from the numeric integration and a pure-WKB
    row, for one (k_exit, z_source) and the GkNumericIntegration lookup's result `Gk` there.
    Returns `Gk` when the WKB row is to start from its stop point, and None when the row is pure
    WKB (starting at z_source with G = 0, G' = 1).

    Moved unchanged out of `build_Gk_WKB_work` by prompts/datastore-integrity prompt 07: a
    GkWKBIntegration is keyed on its numeric parent, or on the pure-WKB marker, so the choice has
    to be made before the existence query says which row it means. The pure-WKB branch is taken
    when there is no numeric row, and also when there is one but z_source is below the limit.

    Query whether there is a pre-computed GkNumericIntegration for this source redshift.
    Typically, this will be the case provided the source redshift is no more than 4 e-folds inside
    the horizon, because that is where we cut the GkNumericIntegration work queue.

    Notice that, if a GkNumericIntegration object is available, we don't get to decide where the
    initial condition is; we just have to use the initial condition that is available. That might
    be some time later than z_source. Then, we will not get WKB solutions for z_response between
    z_source and the initial condition. The can lead to gaps in the WKB data when we later assemble
    GkSource objects.

    The idea is to switch to a WKB solution fairly soon after 3 e-folds inside the horizon. In
    particular, we shouldn't keep using the GkNumericIntegration boundary condition right up to
    the boundary where we stop computing it, because that risks the first available z_response for
    such very late z_source bouncing around erratically in a region where we depend on having it.
    Instead, we should use the numeric boundary condition for z_source up to some point between the
    3 and 4 e-fold points. After that we should use a purely WKB analysis. Then we should have
    safely overlapping WKB and numeric solutions around the 4-efold point.
    """
    # use numeric initial conditions up to geometric mean of 3- and 4-efold points (inside the horizon)
    z_source_limit = sqrt(k_exit.z_exit_subh_e3 * k_exit.z_exit_subh_e4)

    if z_source.z >= z_source_limit and Gk.available:
        return Gk

    return None


def record_unresolved_osc(summary: dict, obj) -> None:
    """Record one completed numeric-integration object into `summary`, keyed by wavenumber.

    `summary` is a plain dict, created empty before a numeric work queue runs and handed to this
    function by that queue's `post_handler`, which RayWorkPool calls once per completed object in
    the driver process. Nothing is stored and nothing is returned: returning None is what keeps
    this compatible with `store_results=False`, under which the objects themselves are not
    retained and there is no list to sweep afterwards.

    The accumulated flag replaces the per-object warning `numeric_with_phase_cut` used to print
    (README section 7 decision D2, taken by the user 2026-09-11). With the corrected test of
    prompt 11 it fires on essentially every GkNumericIntegration object, so the per-object line
    would be ~1.3e5 lines per model; `format_unresolved_osc_summary` renders this dict as a few
    lines per wavenumber instead.

    Reporting must never be able to kill a run that computed correctly, so every accessor is
    guarded: `has_unresolved_osc` raises RuntimeError until it has been populated, and an object
    that arrives unpopulated is counted separately rather than allowed to propagate.
    """
    if obj is None:
        return

    try:
        k_inv_Mpc = float(obj.k.k_inv_Mpc)
    except (AttributeError, TypeError, ValueError):
        # not an object we know how to key; count it nowhere rather than raising in a
        # reporting path
        return

    record = summary.setdefault(
        k_inv_Mpc,
        {
            "recorded": 0,
            "flagged": 0,
            "unpopulated": 0,
            "efolds_min": None,
            "efolds_max": None,
        },
    )
    record["recorded"] = record["recorded"] + 1

    try:
        flagged = obj.has_unresolved_osc
    except RuntimeError:
        record["unpopulated"] = record["unpopulated"] + 1
        return

    if flagged is None:
        record["unpopulated"] = record["unpopulated"] + 1
        return

    if not flagged:
        return

    record["flagged"] = record["flagged"] + 1

    try:
        efolds = obj.unresolved_efolds_subh
    except RuntimeError:
        efolds = None

    if efolds is None:
        return

    efolds = float(efolds)
    if record["efolds_min"] is None or efolds < record["efolds_min"]:
        record["efolds_min"] = efolds
    if record["efolds_max"] is None or efolds > record["efolds_max"]:
        record["efolds_max"] = efolds


def format_unresolved_osc_summary(summary: dict, sector_label: str) -> List[str]:
    """Render `summary` as the lines to print, one per wavenumber that flagged plus a total.

    Returns [] only when nothing was recorded at all -- the queue did not run. When objects were
    recorded but none flagged, a single all-clear line is returned: a run that prints nothing is
    indistinguishable from a run whose post_handler wiring was dropped, and that silent failure
    is the one this reporting path is most exposed to.

    The per-wavenumber line gives how many objects flagged out of how many were recorded, and the
    range of `unresolved_efolds_subh` over them -- the depth inside the horizon at which the
    sample grid first failed to resolve the mode, which is the quantity the hand-over campaign
    wants (docs/OPEN_ISSUES.md section 1.1).
    """
    if len(summary) == 0:
        return []

    recorded_total = sum(record["recorded"] for record in summary.values())
    flagged_total = sum(record["flagged"] for record in summary.values())
    unpopulated_total = sum(record["unpopulated"] for record in summary.values())
    flagged_k = [k for k in summary if summary[k]["flagged"] > 0]

    lines = [f"-- UNRESOLVED-OSCILLATION SUMMARY | {sector_label}"]

    if len(flagged_k) == 0:
        lines.append(
            f"|  no object reported unresolved oscillations ({recorded_total} objects over {len(summary)} wavenumbers)"
        )
    else:
        for k_inv_Mpc in sorted(flagged_k):
            record = summary[k_inv_Mpc]
            if record["efolds_min"] is None:
                efolds = "e-folds inside horizon unavailable"
            else:
                efolds = f"e-folds inside horizon at first unresolved sample: {record['efolds_min']:.3g} to {record['efolds_max']:.3g}"
            lines.append(
                f"|  k = {k_inv_Mpc:.5g}/Mpc: {record['flagged']} of {record['recorded']} objects flagged | {efolds}"
            )

        lines.append(
            f"|  TOTAL: {flagged_total} of {recorded_total} objects flagged, over {len(flagged_k)} of {len(summary)} wavenumbers"
        )

    if unpopulated_total > 0:
        lines.append(
            f"|  ({unpopulated_total} objects reached the summary without a populated has_unresolved_osc flag)"
        )

    return lines


def cosmology_feature_redshifts(cosmology, z_end: float, z_init: float):
    """
    The redshifts in ``(z_end, z_init)`` that the source grid should be built around, as
    ``(break_z, feature_z)``: the points at which the background loses smoothness, and the points
    that are merely physically distinguished.

    ``break_z`` are the crossings of the equation of state's branch temperatures, taken from
    ``ComputeTargets.BackgroundModel._cosmology_break_points`` -- which is duck-typed, so a
    cosmology that declares no ``integration_break_points`` (every LambdaCDM model,
    RadiationModel, every test stand-in) gets an empty array. They are returned in u = log(1+z)
    and converted to z here; that is the lossy direction (CLAUDE.md), but the recovered value is
    only a sample *location*, never an equality comparison, and the straddling standoff
    ``CosmologyConcepts.wavenumber.SOURCE_GRID_BREAK_STANDOFF`` clears the recovery granularity
    (~ulp(u) = 3.6e-15 relative) by twelve orders of magnitude.

    ``feature_z`` are matter-radiation and matter-Lambda equality, **asked of the cosmology**:
    ``BaseCosmology`` declares ``z_matter_radiation_equality`` and ``z_matter_lambda_equality``
    and each model answers for itself. Nothing is computed here. Base ``LambdaCDM`` answers with
    ``Omega_m/Omega_r - 1``, which for a model with no equation of state is not an approximation
    but the exact root; ``LambdaCDM_GenericEOS`` answers with the bracketed solve its constructor
    already runs against its own rho_r = RadiationConstant G(T(z)) T(z)^4.

    This function used to recompute both from the public ``omega_m`` / ``omega_r`` / ``omega_cc``
    -- a duplicate of the closed form, and a deliberate one, because prompt 11 of
    ``prompts/qcd-background-audit`` could not modify the models. **Omega_r is a present-day
    density parameter**, so that form is exact only while rho_r ~ (1+z)^4 holds from today back
    to equality; on ``QCD_Cosmology`` it does, to 7 ulp, for the single reason that all of that
    equation of state's g_*(T) structure sits at z ~ 1e12, twelve orders above z_eq. A cosmology
    with entropy injection below z_eq, a decaying species or extra relativistic species appearing
    late breaks it silently and by far more than ulps. The accuracy was a property of where the
    QCD transition happens to sit, not of this code, which is why the model is now authoritative
    (``prompts/background-solver-robustness`` README section 7 D2, decided by the user
    2026-09-16; prompt 09).

    The measured agreement between the two routes survives as a statement about the **initial
    guess** the model's solve is seeded with, which is still that closed form: at 921f41c, on
    ``QCD_Cosmology`` at production parameters, the guess sits **-9.3e-16 relative in z** (7 ulp)
    from the solve at matter-radiation equality and is **the same float** at matter-Lambda
    equality, where neither side sees T(z) at all. It is the solve, not the guess, that reaches
    this function. The samples are markers of an epoch, not a claim about where equality is.

    **There is deliberately no fallback.** A cosmology that declares break points but cannot
    supply either redshift raises: silently substituting the closed form would reinstate exactly
    the defect above, on precisely the models least likely to satisfy it.

    **``feature_z`` is empty when ``break_z`` is.** A cosmology that declares no non-smoothness
    takes the unchanged code path entirely and gets the grid it has always had, element for
    element (``prompts/qcd-background-audit/README.md`` section 0.5, section 2 (g): every
    LambdaCDM, RadiationModel and stand-in number bit-identical is a campaign stop condition).
    Adding two equality samples to those grids would cost 2 samples in 1,732 for no measured
    accuracy -- the background is perfectly smooth at either equality -- and would break that
    invariant, so the whole cosmology-aware path is gated on the cosmology declaring something.
    """
    break_u = _cosmology_break_points(cosmology, z_end, z_init)
    break_z = [float(np.expm1(float(u))) for u in break_u]

    if len(break_z) == 0:
        return [], []

    feature_z = []
    for description, attribute in (
        ("matter-radiation equality", "z_matter_radiation_equality"),
        ("matter-Lambda equality", "z_matter_lambda_equality"),
    ):
        try:
            feature_z.append(float(getattr(cosmology, attribute)))
        except AttributeError as exc:
            raise RuntimeError(
                f"cosmology_feature_redshifts: the cosmology "
                f"'{getattr(cosmology, 'name', '<unnamed>')}' "
                f"({type(cosmology).__name__}) declares break points, so the source grid is "
                f"built around the features it declares, but it does not supply "
                f"{description} as '{attribute}'. BaseCosmology declares that obligation and "
                f"every production cosmology answers it. There is no fallback to "
                f"1 + z_eq = Omega_m/Omega_r here on purpose -- see this function's docstring -- "
                f"so a cosmology that declares non-smoothness and cannot say where its own "
                f"equality redshifts are is a broken cosmology, not a grid to build anyway."
            ) from exc

    return break_z, feature_z


def pre_grid_background_proxy(cosmology):
    """
    A stand-in for ``BackgroundModel`` that exposes only the five accessors the Liouville-Green
    phase residual needs, every one of them built from the cosmology *pointwise*.

    ``populate_z_sample`` runs before any ``BackgroundModel`` exists -- a background model is
    built **on** the source grid -- so a criterion that sets the grid's density may use only what
    the cosmology supplies at a point. It supplies enough:
    ``Hubble`` and ``wPerturbations`` are closed form on every production cosmology, and
    ``epsilon = d ln H / du``, ``d_epsilon_dz`` and ``d_wPerturbations_dz`` are taken from the
    cosmology's own closed forms where it has them (``LambdaCDM`` has all of them) and by central
    differences in ``u = log(1+z)`` where it does not (``QCD_Cosmology`` has none of them).

    **The substitution is measured, not assumed.** docs/qcd-background-verification.md section
    10.1: ``epsilon`` from a central difference of the cosmology's pointwise ``Hubble`` agrees
    with ``epsilon`` as a ``BackgroundModel`` supplies it -- a spline over the grid's own samples
    on ``QCD_Cosmology`` -- to max 2.5e-09 (LambdaCDM), 3.9e-09 (QCD), median 8.1e-10, away from a
    declared crossing. Inside a few stencil widths of a crossing it agrees with nothing, because
    ``H`` genuinely steps there and no derivative of it exists; that neighbourhood is masked out
    of the criterion (``SOURCE_GRID_CROSSING_MASK_U``) and is prompt 11's business instead.

    Every accessor is memoised on its argument. The stencils below evaluate the same handful of
    redshifts for every wavenumber and both sectors, so the cosmology is asked once and the
    fifty-wavenumber envelope costs no more than the first case does.

    :param cosmology: any object with ``Hubble(z)`` and ``wPerturbations(z)``
    :return: an object with ``.cosmology`` and ``.functions``, duck-typed for
        ``ComputeTargets.source_grid_density``
    """

    def memoise(f):
        cache = {}

        def wrapper(z):
            value = cache.get(z)
            if value is None:
                value = cache[z] = f(z)
            return value

        return wrapper

    d = SOURCE_GRID_CURVATURE_FD_STEP_U

    Hubble = memoise(cosmology.Hubble)
    wPerturbations = memoise(cosmology.wPerturbations)

    if hasattr(cosmology, "d_lnH_dz"):

        def epsilon(z: float) -> float:
            return (1.0 + z) * cosmology.d_lnH_dz(z)

    else:

        def epsilon(z: float) -> float:
            u = np.log1p(z)
            return (
                np.log(Hubble(float(np.expm1(u + d))))
                - np.log(Hubble(float(np.expm1(u - d))))
            ) / (2.0 * d)

    epsilon = memoise(epsilon)

    if hasattr(cosmology, "d_lnH_dz") and hasattr(cosmology, "d2_lnH_dz2"):

        def d_epsilon_dz(z: float) -> float:
            return cosmology.d_lnH_dz(z) + (1.0 + z) * cosmology.d2_lnH_dz2(z)

    else:

        def d_epsilon_dz(z: float) -> float:
            u = np.log1p(z)
            de_du = (
                epsilon(float(np.expm1(u + d))) - epsilon(float(np.expm1(u - d)))
            ) / (2.0 * d)
            return de_du / (1.0 + z)

    if hasattr(cosmology, "d_wPerturbations_dz"):
        d_wPerturbations_dz = cosmology.d_wPerturbations_dz
    else:

        def d_wPerturbations_dz(z: float) -> float:
            u = np.log1p(z)
            dw_du = (
                wPerturbations(float(np.expm1(u + d)))
                - wPerturbations(float(np.expm1(u - d)))
            ) / (2.0 * d)
            return dw_du / (1.0 + z)

    class _Functions:
        pass

    functions = _Functions()
    functions.Hubble = Hubble
    functions.epsilon = epsilon
    functions.d_epsilon_dz = memoise(d_epsilon_dz)
    functions.wPerturbations = wPerturbations
    functions.d_wPerturbations_dz = memoise(d_wPerturbations_dz)

    class _Proxy:
        pass

    proxy = _Proxy()
    proxy.cosmology = cosmology
    proxy.functions = functions
    return proxy


def source_grid_spacing_profile(
    cosmology, base_z_values, k_values, sectors=("Gk", "Tk"), report=None
):
    """
    The base density of the source grid, as ``(u_profile, h_profile)``: at each sample of
    ``u = log(1+z)``, the largest spacing in ``u`` the consumer's phase spline can tolerate there.

    **The criterion is fourth-derivative equidistribution**, measured and chosen in
    docs/qcd-background-verification.md section 10.3:

        h(u)^4 |phi''''(u)| / 384 <= eps,
        phi'(u) = -(1+z) C(z) / (omega + omega_0),   omega_0^2 = w (k/H)^2

    with ``w = 1`` in the Green's-function sector and ``w = c_s^2`` in the transfer-function
    sector, ``C`` the non-leading part of the Liouville-Green frequency
    (``ComputeTargets.source_grid_density.phase_residual_integrand``, used here unmodified), and
    ``phi''''`` the third derivative of that closed form by the five-point stencil of
    ``SOURCE_GRID_CURVATURE_STEP_U``. In the transfer-function sector this predicts the realised
    interpolation error to +-2 % over 500-odd production intervals, on both production models, at
    all three reference wavenumbers, with the textbook constant and no fitting.

    ``main.py`` builds **one universal source grid**, so the profile is the envelope -- the
    smallest spacing any case asks for -- over every wavenumber the run serves and both sectors.
    Each case constrains only its own Liouville-Green band, found by
    ``residual_node_range`` exactly as the producers find it, and is tuned to its own target
    ``min(1 ulp of the k tau span, 1e-06 rad)``: below the first nothing the consumer stores can
    see it (``[02-consumer-phi-below-the-storage-granularity]``), and the second is prompt 10
    section 5's consumer target. Above the highest band nothing constrains anything and the
    profile is unconstrained, which the cap in ``build_z_sample`` then resolves.

    The ``k tau`` span is taken by the trapezium rule on the profile's own nodes. It sets an
    *ulp*, so a per-cent error in it is invisible; nothing here needs the converged quadrature a
    ``CumulativeTable`` would give, and nothing here could have one, because that is a
    ``BackgroundModel``.

    **The band is established node-wise and the stencil is evaluated off-node**, so a node at
    which the expansion does not exist can lie between two nodes that both pass
    ``residual_node_range``'s margin test: where ``H`` steps, ``omega^2`` can be negative at
    ``u +- delta`` with both neighbouring nodes inside the region. Such a node is marked unusable
    and filled by log-interpolation exactly as a declared crossing's neighbourhood is -- it is a
    node with no fourth derivative to equidistribute, which is what that mask is for -- and the
    guarded nodes are **counted**, because the count measures how far the band overreaches and is
    the evidence ``[01-density-criterion-imposed-outside-the-wkb-region]`` is waiting for. Before
    this guard existed the whole construction raised, and a QCD production run could not build its
    source grid at all (``[01-v2-density-raises-at-the-qcd-production-anchor]``, prompt 02a of
    ``prompts/tolerance-convergence``). The guard is **inert** on both published grids: QCD at
    LambdaCDM's anchor is 1,996 samples / ``4849552b`` and LambdaCDM at its own is 1,778 /
    ``60a3205a``, each with zero nodes guarded, so no figure in the record moves.

    Where this prompt does **not** go: the band stays exactly as ``residual_node_range`` returns
    it, and whether the criterion should run over a horizon-based band of its own instead is item
    T7's to decide, not this function's.

    :param cosmology: any object with ``Hubble(z)`` and ``wPerturbations(z)``
    :param base_z_values: the uniform base grid, descending in z
    :param k_values: the wavenumbers the grid must serve, in the cosmology's units
    :param sectors: the Liouville-Green sectors to envelope over
    :param report: optional dict, filled with the guarded-node census -- ``guarded``, ``band``,
        ``fraction`` and a per-``(k, sector)`` ``detail`` list. The return value is unchanged
        whether or not it is supplied, because every caller passes the result straight to
        ``build_z_sample`` as its ``spacing``.
    :return: ``(u_profile, h_profile)``, ascending in u
    """
    base = np.asarray([float(z) for z in base_z_values], dtype=float)
    u_profile = np.log1p(base[::-1])

    proxy = pre_grid_background_proxy(cosmology)
    breaks_u = np.asarray(
        [
            float(u)
            for u in _cosmology_break_points(
                cosmology, float(base.min()), float(base.max())
            )
        ],
        dtype=float,
    )

    delta = SOURCE_GRID_CURVATURE_STEP_U
    h_envelope = np.full(len(u_profile), np.inf)

    guarded_total = 0
    band_total = 0
    guarded_detail = []

    for k in sorted({float(k) for k in k_values}):
        for sector in sectors:
            try:
                nodes = residual_node_range(proxy, k, base, sector)
            except ValueError:
                # no part of the grid lies inside the Liouville-Green region for this wavenumber
                # in this sector, so it constrains no spacing anywhere
                continue

            u_lo = float(np.log1p(nodes[-1]))
            u_hi = float(np.log1p(nodes[0]))
            inside = (u_profile >= u_lo) & (u_profile <= u_hi)
            if int(inside.sum()) < 4:
                continue

            integrand = phase_residual_integrand(proxy, k, sector)

            def dphi_du(u: float) -> float:
                z = float(np.expm1(u))
                return -(1.0 + z) * integrand(z)

            # the leading primitive's span, and therefore the storage granularity this
            # wavenumber sits on: k tau (Gk) or k tau_s (Tk), by trapezium in u
            u_band = u_profile[inside]
            z_band = np.expm1(u_band)
            leading = (1.0 + z_band) / np.array(
                [proxy.functions.Hubble(float(z)) for z in z_band], dtype=float
            )
            if sector != "Gk":
                leading = leading * np.sqrt(
                    np.array(
                        [proxy.functions.wPerturbations(float(z)) for z in z_band],
                        dtype=float,
                    )
                )
            span = abs(k * float(np.trapezoid(leading, u_band)))
            target = min(float(np.spacing(span)), SOURCE_GRID_CONSUMER_TARGET_RAD)

            # |phi''''| on the band. The stencil is slid inwards at the two ends rather than made
            # one-sided, and the neighbourhood of every declared crossing is dropped and filled in
            # by log-interpolation from either side: H steps there, so no derivative of it means
            # anything, and prompt 11 owns that neighbourhood.
            d4 = np.zeros(len(u_profile))
            usable = np.zeros(len(u_profile), dtype=bool)
            guarded = 0
            for i in np.flatnonzero(inside):
                u = min(
                    max(float(u_profile[i]), u_lo + 2.0 * delta), u_hi - 2.0 * delta
                )
                try:
                    value = abs(
                        (
                            -dphi_du(u - 2.0 * delta)
                            + 2.0 * dphi_du(u - delta)
                            - 2.0 * dphi_du(u + delta)
                            + dphi_du(u + 2.0 * delta)
                        )
                        / (2.0 * delta**3)
                    )
                except ValueError:
                    # the Liouville-Green expansion does not exist at one of the four stencil
                    # arms, so there is no fourth derivative of it to equidistribute here. That
                    # is exactly a node to mark unusable and fill by log-interpolation from
                    # either side, which is what the mask below the loop already does for the
                    # declared crossings -- see the block comment above.
                    #
                    # Only ValueError: that is what phase_residual_integrand raises when
                    # omega^2 <= 0 (ComputeTargets/source_grid_density.py). A TypeError or a
                    # KeyError here is a defect, not a region boundary, and must not be
                    # swallowed.
                    guarded += 1
                    continue
                d4[i] = value
                usable[i] = value > 0.0
            band_size = int(inside.sum())
            guarded_total += guarded
            band_total += band_size
            if guarded > 0:
                guarded_detail.append((k, sector, guarded, band_size))
            if guarded > SOURCE_GRID_MAX_GUARDED_FRACTION * band_size:
                # the guard may fill a boundary effect; it may not absorb a misplaced band. See
                # SOURCE_GRID_MAX_GUARDED_FRACTION, which carries the measurement that fixes it.
                raise ValueError(
                    f"source_grid_spacing_profile[{sector}]: the Liouville-Green expansion does "
                    f"not exist at {guarded} of the {band_size} band node(s) for k = {k:.8g} "
                    f"({guarded / band_size:.3e} of the band), which exceeds "
                    f"SOURCE_GRID_MAX_GUARDED_FRACTION = "
                    f"{SOURCE_GRID_MAX_GUARDED_FRACTION:.3g}; the band this criterion was handed "
                    f"is not one the expansion it differentiates is defined on, and filling that "
                    f"many nodes by log-interpolation would conceal it"
                )
            for u_break in breaks_u:
                usable &= np.abs(u_profile - u_break) > SOURCE_GRID_CROSSING_MASK_U
            if int(usable.sum()) < 2:
                continue
            filled = np.exp(np.interp(u_profile, u_profile[usable], np.log(d4[usable])))

            # the error target, tightened over the outermost intervals of the band, where the
            # interpolating cubic's not-a-knot end condition raises its error constant by the
            # measured factors in SOURCE_GRID_SPLINE_EDGE_FACTOR's comment
            eps = np.full(len(u_profile), target)
            band = np.flatnonzero(inside)
            edge = int(SOURCE_GRID_SPLINE_EDGE_INTERVALS)
            if edge > 0:
                eps[band[:edge]] = target / SOURCE_GRID_SPLINE_EDGE_FACTOR
                eps[band[-edge:]] = target / SOURCE_GRID_SPLINE_EDGE_FACTOR

            h = (
                eps / (SOURCE_GRID_CUBIC_ERROR_CONST * np.maximum(filled, 1.0e-300))
            ) ** 0.25
            h_envelope = np.where(inside, np.minimum(h_envelope, h), h_envelope)

    if report is not None:
        report["guarded"] = guarded_total
        report["band"] = band_total
        report["fraction"] = guarded_total / band_total if band_total > 0 else 0.0
        report["detail"] = list(guarded_detail)

    if guarded_total > 0:
        # Not a warning to be ignored: this count is the direct measure of how far
        # residual_node_range's band overreaches the region where the Liouville-Green expansion
        # exists, and [01-density-criterion-imposed-outside-the-wkb-region] is the decision it
        # feeds. Zero on both published grids, 52 on QCD at QCD's own anchor.
        print(
            f"   @@ the curvature criterion guarded {guarded_total} node(s) of {band_total} "
            f"band-node evaluation(s) ({guarded_total / band_total:.3e}) where the "
            f"Liouville-Green expansion does not exist at a stencil arm, over "
            f"{len(guarded_detail)} (k, sector) case(s); each was filled by log-interpolation "
            f"from either side"
        )

    return u_profile, h_envelope


def build_grid_tag_labels(source_z_values, response_z_values):
    """
    The labels of the two grid tags, as ``(source_label, response_label)``.

    They used to be ``SourceRedshiftGrid_{len}`` and ``ResponseRedshiftGrid_{len}``, which label
    **size only** (audit section 7). That was safe while the grid was a pure function of
    ``(z_init, z_end, samples_per_log10z)`` -- two runs agreeing on the length then agreed on
    every sample -- and it stops being safe the moment the grid also depends on what the
    cosmology declares, because two different grids of equal length then carry the same tag and
    every lookup filtered on it silently serves one for the other. The digest closes that: it is
    taken over the exact bits of the grid's own values, so two grids differing in any sample --
    including in the protected set alone -- get different tags.

    **Changing these labels makes every object carrying the old ones unfindable.** Log 11 of
    prompts/qcd-background-audit quantifies what that invalidates and what regenerating it costs.
    """
    return (
        f"SourceRedshiftGrid_{len(source_z_values)}_{redshift_grid_digest(source_z_values)}",
        f"ResponseRedshiftGrid_{len(response_z_values)}_{redshift_grid_digest(response_z_values)}",
    )


def run_pipeline(
    model_data: dict,
    source_k_sample: wavenumber_array,
    response_k_sample: wavenumber_array,
    solvers: dict[str, IntegrationSolver],
    GkSource_policy_1pt5: GkSourcePolicy,
    GkSource_policy_5pt0: GkSourcePolicy,
    QuadSource_policy_1pt5: QuadSourcePolicy,
    QuadSource_policy_5pt0: QuadSourcePolicy,
):
    model_label = model_data["label"]
    model_cosmology = model_data["cosmology"]

    print(f"\n>> RUNNING PIPELINE FOR MODEL {model_label}")

    ## STEP 0
    ## COMPUTE HORIZON EXIT TIMES FOR THIS MODEL, AND USE THESE TO BUILD A Z-SAMPLE GRID

    def build_k_exit_work(k: wavenumber):
        return pool.object_get(
            "wavenumber_exit_time",
            k=k,
            cosmology=model_cosmology,
            # the root solve's own pair (prompt 05a of prompts/tolerance-convergence); it reaches
            # root_scalar as xtol/rtol and is part of the datastore key
            atol=hexit_atol,
            rtol=hexit_rtol,
        )

    # for each k mode we sample, determine its horizon exit point
    source_k_exit_queue = RayWorkPool(
        pool,
        source_k_sample,
        task_builder=build_k_exit_work,
        title=f"CALCULATE HORIZON EXIT TIMES FOR {model_label} SOURCE K-SAMPLE",
        store_results=True,
        create_batch_size=10,
        notify_batch_size=10,
        max_task_queue=30,
        process_batch_size=10,
        notify_min_time_interval=MIN_NOTIFY_INTERVAL,
    )
    source_k_exit_queue.run()
    source_k_exit_times = wavenumber_exit_time_array(source_k_exit_queue.results)

    response_k_exit_queue = RayWorkPool(
        pool,
        response_k_sample,
        task_builder=build_k_exit_work,
        title=f"CALCULATE HORIZON EXIT TIMES FOR {model_label} RESPONSE K-SAMPLE",
        store_results=True,
        create_batch_size=10,
        notify_batch_size=10,
        max_task_queue=30,
        process_batch_size=10,
        notify_min_time_interval=MIN_NOTIFY_INTERVAL,
    )
    response_k_exit_queue.run()
    response_k_exit_times = wavenumber_exit_time_array(response_k_exit_queue.results)

    ## STEP 2
    ## BUILD A UNIVERSAL GRID OF Z-VALUES AT WHICH TO SAMPLE

    print("\n** BUILDING ARRAY OF Z-VALUES AT WHICH TO SAMPLE")

    full_k_exit_times = source_k_exit_times + response_k_exit_times
    k_exit_earliest: wavenumber_exit_time = full_k_exit_times.max
    print(
        f"   @@ earliest horizon exit/re-entry time is {k_exit_earliest.k.k_inv_Mpc:.5g}/Mpc with z_exit={k_exit_earliest.z_exit:.5g}"
    )

    # build the universal grid of source sample times, around the features this cosmology
    # declares (audit section 7; prompt 11 of prompts/qcd-background-audit) and at the density the
    # consumer's phase spline needs (prompt 15). A cosmology that declares no break points still
    # gets no protected points and no break neighbourhoods; it does get the density, because the
    # density is not a question about the equation of state.
    z_init_grid = k_exit_earliest.z_exit_suph_e5
    break_z, feature_z = cosmology_feature_redshifts(model_cosmology, zend, z_init_grid)

    # the base density is no longer the caller's uniform samples_per_log10z: it is set by the
    # measured curvature criterion of docs/qcd-background-verification.md §10, capped so that no
    # interval is ever wider than the uniform lattice would have put there
    # (SOURCE_GRID_MAX_SPACING_FACTOR). This runs before any BackgroundModel exists and consults
    # nothing but the cosmology's own Hubble and wPerturbations -- see
    # source_grid_spacing_profile.
    base_z_grid = build_z_sample(
        z_init=z_init_grid,
        z_end=zend,
        samples_per_log10z=source_samples_per_log10z,
    ).z_values
    with WallclockTimer() as spacing_timer:
        spacing = source_grid_spacing_profile(
            model_cosmology,
            base_z_grid,
            [float(k_exit.k) for k_exit in full_k_exit_times],
        )

    source_grid = k_exit_earliest.populate_source_grid(
        outside_horizon_efolds=5,
        samples_per_log10z=source_samples_per_log10z,
        z_end=zend,
        break_z=break_z,
        feature_z=feature_z,
        spacing=spacing,
    )
    source_z_grid = source_grid.z_values
    print(
        f"   @@ the curvature criterion took {format_time(spacing_timer.elapsed)} over "
        f"{len(full_k_exit_times)} wavenumbers in 2 sectors; the source grid carries "
        f"{len(source_z_grid)} samples against the {len(base_z_grid)} a uniform "
        f"{source_samples_per_log10z} per decade of z would have given"
    )
    if len(source_grid.protected_z) > 0:
        print(
            f"   @@ cosmology declares {len(source_grid.breaks)} break point(s) and "
            f"{len(source_grid.features)} feature redshift(s) in range; the source grid carries "
            f"{len(source_z_grid)} samples, {len(source_grid.protected_z)} of them protected "
            f"from the response winnow"
        )

    # embed these redshift lists into the database
    z_source_array = ray.get(convert_to_redshifts(source_z_grid, is_source=True))
    z_source_sample = redshift_array(z_array=z_source_array)

    # the protected points have to be recovered as redshift objects, so that winnow can match
    # them on store_id rather than on a float comparison
    z_protected_sample = ray.get(
        convert_to_redshifts(source_grid.protected_z, is_source=True)
    )

    # we need the response sample to be a subset of the source sample, otherwise we won't have
    # source data for the Green's functions right the way down to the response time.
    # We need to re-query the database for these redshifts, so that they get the correct is_response flag
    # set correctly.
    _z_response_sample = z_source_sample.winnow(
        sparseness=response_sparseness, protect=z_protected_sample
    )
    z_response_array = ray.get(
        convert_to_redshifts([z.z for z in _z_response_sample], is_response=True)
    )
    z_response_sample = redshift_array(z_array=z_response_array)

    # the grid tags carry a digest of the grid itself, not merely its length: see
    # build_grid_tag_labels
    source_grid_label, response_grid_label = build_grid_tag_labels(
        z_source_sample.as_float_list(), z_response_sample.as_float_list()
    )

    # build tags and other labels, based on these sample grids
    (
        TkProductionTag,
        GkProductionTag,
        RunLabelTag,  # names this run (--run-label); carried by, and filtered on for, everything the run writes
        SourceGridConstructionTag,  # identifies the algorithm that built the source grid, not the grid itself
        SourceZGridSizeTag,  # identifies the z_source sample grid: its size and a digest of its values
        ResponseZGridSizeTag,  # identifies the z_response sample grid, likewise
        OutsideHorizonEfoldsTag,  # labels number of e-folds outside the horizon at which we begin Tk numeric integrations
        LargestSourceZTag,  # labels largest z in the global grid
        SmallestSourceZTag,  # labels smallest z in the global grid
        ResponseSparsenessZTag,  # labels number of redshifts per log10 interval of 1+z in the response grid
    ) = ray.get(
        [
            pool.object_get("store_tag", label="TkOneLoopDensity"),
            pool.object_get("store_tag", label="GkOneLoopDensity"),
            # the run's name and the grid's generation. Both are read from their single
            # declarations -- the command line and
            # CosmologyConcepts.wavenumber.SOURCE_GRID_CONSTRUCTION_VERSION -- and never written
            # out as literals, so a bump of either follows through to every lookup below.
            pool.object_get("store_tag", label=run_label_tag(run_label)),
            pool.object_get(
                "store_tag",
                label=source_grid_construction_tag(SOURCE_GRID_CONSTRUCTION_VERSION),
            ),
            pool.object_get("store_tag", label=source_grid_label),
            pool.object_get("store_tag", label=response_grid_label),
            pool.object_get("store_tag", label=f"OutsideHorizonEfolds_e3"),
            pool.object_get(
                "store_tag", label=f"LargestSourceRedshift_{z_source_sample.max.z:.5g}"
            ),
            pool.object_get(
                "store_tag", label=f"SmallestSourceRedshift_{z_source_sample.min.z:.5g}"
            ),
            pool.object_get(
                "store_tag",
                label=f"ResponseSparsenessZ_{response_sparseness}",
            ),
        ]
    )

    print(
        f'   @@ this run is named "{run_label}" (--run-label); its source grid was built by '
        f"construction version {SOURCE_GRID_CONSTRUCTION_VERSION} and tagged {source_grid_label}"
    )

    ## STEP 1
    ## BAKE THE BACKGROUND COSMOLOGY INTO A BACKGROUND MODEL OBJECT

    bg_model: BackgroundModel = ray.get(
        pool.object_get(
            "BackgroundModel",
            solver_labels=solvers,
            cosmology=model_cosmology,
            z_sample=z_source_sample,
            tags=[
                RunLabelTag,
                SourceGridConstructionTag,
                LargestSourceZTag,
                SmallestSourceZTag,
            ],
        )
    )
    if not bg_model.available:
        print(f"\n** CALCULATING BACKGROUND {model_label} MODEL")
        with WallclockTimer() as timer:
            data = ray.get(bg_model.compute(label=model_cosmology.name))
            bg_model.store()
            bg_model = ray.get(pool.object_store(bg_model))
            outcome = ray.get(pool.object_validate(bg_model))
        print(
            f"   @@ computed and stored new background solution in time {format_time(timer.elapsed)}"
        )
    else:
        print(
            f'\n** FOUND EXISTING {model_label} BACKGROUND MODEL "{bg_model.label}" (store_id={bg_model.store_id})'
        )

    model_proxy = ModelProxy(bg_model)

    print(f"\n** BUILDING BESSEL FUNCTION SPLINES FOR {model_label}")
    phase_start = time.perf_counter()

    # find largest argument of the Bessel functions J_nu(k c_s \tau), Y_nu(k c_s \tau) that we will need
    largest_source_k = source_k_exit_times.max.k
    mod_f = bg_model.functions

    largest_tau = mod_f.tau(zend)
    largest_x = largest_source_k.k * largest_tau
    largest_x_with_clearance = 1.075 * largest_x

    b_value = 0.0

    print(
        f"   @@ largest source k = {largest_source_k.k_inv_Mpc:.5g}/Mpc, latest tau = {largest_tau:.5g} (for z={zend:.5g}), largest x={largest_x:.5g}, largest x +7.5% clearance={largest_x_with_clearance:.5g}"
    )

    # we ask for an absolute phase accuracy of 1e-12 rad and a relative amplitude accuracy of
    # 1e-12, an order tighter than the 1e-11 the transfer-remedial campaign accepts at these
    # orders. The declared phase error is then 5.0e-13 rad for nu = 5/2 (8.9e-16 for nu = 1/2,
    # where the representation is exact) and the declared relative amplitude error 3.0e-13, the
    # latter limited by the scaled-Hankel sampling floor rather than by the request -- so asking
    # for another order buys almost nothing and widens the sampled region.
    # The construction is two-region -- a sampled, branch-tracked near region below
    # x_star ~ 10-60 nu, and a closed-form asymptotic tail above it -- so its cost depends on the
    # order alone and *not* on largest_x_with_clearance: nothing evaluates a Bessel routine in the
    # tail, which is also why arguments above x ~ 2.5e15 are now reachable at all.
    Bessel_0pt5 = bessel_phase(
        0.5 + b_value,
        largest_x_with_clearance,
        phase_atol=1e-12,
        amplitude_rtol=1e-12,
    )
    Bessel_0pt5_proxy = BesselPhaseProxy(Bessel_0pt5)

    Bessel_2pt5 = bessel_phase(
        2.5 + b_value,
        largest_x_with_clearance,
        phase_atol=1e-12,
        amplitude_rtol=1e-12,
    )
    Bessel_2pt5_proxy = BesselPhaseProxy(Bessel_2pt5)

    phase_end = time.perf_counter()
    print(f"   @@ constructed splines in time {format_time(phase_end - phase_start)}")

    ## STEP 2
    ## COMPUTE MATTER TRANSFER FUNCTIONS NUMERICALLY FOR SOURCE TIMES NOT TOO FAR INSIDE THE HORIZON
    def build_Tk_numeric_work(batch: List[wavenumber_exit_time]):
        # grouper may fill with None values, so we need to strip those out
        batch = [x for x in batch if x is not None]

        # query all sampled redshifts for the range of k modes we have been given
        query_batch = [
            {
                "solver_labels": [],
                "model": model_proxy,
                "k": k_exit,
                "z_sample": None,
                "z_init": None,
                # TkNumericIntegration's own pair (prompt 12 of prompts/GkTk-remedial and
                # prompt 05a of prompts/tolerance-convergence); it is part of the datastore key,
                # so the work item and every lookup have to agree on it
                "atol": Tk_numeric_atol,
                "rtol": Tk_numeric_rtol,
                "tags": [
                    TkProductionTag,
                    RunLabelTag,
                    SourceGridConstructionTag,
                    SourceZGridSizeTag,
                    OutsideHorizonEfoldsTag,
                    LargestSourceZTag,
                    SmallestSourceZTag,
                ],
                "_do_not_populate": True,
            }
            for k_exit in batch
        ]

        query_queue = RayWorkPool(
            pool,
            query_batch,
            task_builder=lambda x: pool.object_get("TkNumericIntegration", **x),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,
            process_batch_size=20,
        )
        query_queue.run()

        # which k-modes are missing?
        missing = [
            k_exit
            for obj, k_exit in zip(query_queue.results, batch)
            if not obj.available
        ]

        if len(missing) == 0:
            return []

        work_refs = []

        for k_exit in missing:
            # cut down zs at which we sample the transfer function, to those that are
            # (1) later than the initial time, taken to be 5 e-folds outside the horizon,
            # and (2) earlier than the 6-efolds-inside-the-horizon cut point used in "stop"
            # mode (with a 15% tolerance).
            #
            # The 15% tolerance is not what it appears. In "stop" mode the ODE terminates on an
            # event at z_e6, and numeric_with_phase_cut skips its expected_values check in that
            # mode, so the samples requested between z_e6 and 0.85*z_e6 are never produced: the
            # returned sample list is silently shorter than source_zs. Consumers cope with the
            # short list. The constant is left alone here because changing it is a hand-over
            # decision (review §10.2).
            source_zs = z_source_sample.truncate(
                k_exit.z_exit_suph_e5, keep="lower"
            ).truncate(0.85 * k_exit.z_exit_subh_e6, keep="higher-include")

            work_refs.append(
                pool.object_get(
                    "TkNumericIntegration",
                    solver_labels=solvers,
                    model=model_proxy,
                    k=k_exit,
                    z_sample=source_zs,
                    z_init=source_zs.max,
                    # TkNumericIntegration's own pair (prompt 12 of prompts/GkTk-remedial and
                    # prompt 05a of prompts/tolerance-convergence); it is part of the datastore
                    # key, so the work item and every lookup have to agree on it
                    atol=Tk_numeric_atol,
                    rtol=Tk_numeric_rtol,
                    tags=[
                        TkProductionTag,
                        RunLabelTag,
                        SourceGridConstructionTag,
                        SourceZGridSizeTag,
                        OutsideHorizonEfoldsTag,
                        LargestSourceZTag,
                        SmallestSourceZTag,
                    ],
                    mode="stop",
                    _do_not_populate=True,  # ignored if object does not already exist in database, so does not spoil work scheduling
                )
            )

        return work_refs

    def build_Tk_numeric_work_label(Tk: TkNumericIntegration):
        return f"{args.job_name}-TkNumeric-k{Tk.k.k_inv_Mpc:.3g}-{datetime.now().replace(microsecond=0).isoformat()}"

    def compute_Tk_numeric_work(Tk: TkNumericIntegration, label: Optional[str] = None):
        return Tk.compute(label=label)

    def validate_Tk_numeric_work(Tk: TkNumericIntegration):
        if not Tk.available:
            raise RuntimeError(
                "TkNumericIntegration object passed for validation, but is not yet available"
            )

        return pool.object_validate(Tk)

    if args.Tk_numeric_queue:
        # group work by k mode
        # (then we have to compute the transfer function for all source redshifts, given this k mode)
        Tk_numeric_work_batches = list(
            grouper(source_k_exit_times, n=50, incomplete="fill")
        )

        # the integrators no longer print a per-object unresolved-oscillation warning; the flag
        # is accumulated here instead and reported once per wavenumber after the queue drains
        # (README section 7 decision D2). store_results=False means the objects are not retained,
        # so post_handler -- called once per completed task, in the driver -- is the only seam.
        Tk_unresolved_osc = {}

        Tk_numeric_queue = RayWorkPool(
            pool,
            Tk_numeric_work_batches,
            task_builder=build_Tk_numeric_work,
            compute_handler=compute_Tk_numeric_work,
            validation_handler=validate_Tk_numeric_work,
            label_builder=build_Tk_numeric_work_label,
            post_handler=lambda obj: record_unresolved_osc(Tk_unresolved_osc, obj),
            title="CALCULATE NUMERICAL PART OF MATTER TRANSFER FUNCTIONS",
            store_results=False,
            create_batch_size=2,
            notify_batch_size=500,
            max_task_queue=100,
            process_batch_size=50,
            notify_min_time_interval=MIN_NOTIFY_INTERVAL,
        )
        Tk_numeric_queue.run()

        for line in format_unresolved_osc_summary(
            Tk_unresolved_osc, "matter transfer functions, numerical part"
        ):
            print(line)

    ## STEP 3
    ## COMPUTE MATTER TRANSFER FUNCTIONS USING THE WKB APPROXIMATION FOR SOURCE TIMES INSIDE THE HORIZON
    def build_Tk_WKB_work(batch: List[wavenumber_exit_time]):
        # grouper may fill with None values, so we need to strip these out
        batch = [x for x in batch if x is not None]

        # build TkWKBIntegration work items for a batch of wavenumbers

        # query for a TkNumericIntegration instance for each k mode. One should always exist.
        # We use it to set initial conditions for the WKB part of the evolution, and a
        # TkWKBIntegration is keyed on the numeric row it starts from (prompts/datastore-integrity,
        # prompt 07), so this lookup comes first, over the whole batch: the existence query below
        # has to say which numeric row it means. Serial-only: the stop values are row columns, and
        # are returned without the sample values
        payload_batch = [
            {
                "solver_labels": [],
                "model": model_proxy,
                "k": k_exit,
                "z_sample": None,
                "z_init": None,
                # TkNumericIntegration's own pair (prompt 12 of prompts/GkTk-remedial and
                # prompt 05a of prompts/tolerance-convergence); it is part of the datastore key,
                # so the work item and every lookup have to agree on it
                "atol": Tk_numeric_atol,
                "rtol": Tk_numeric_rtol,
                "tags": [
                    TkProductionTag,
                    RunLabelTag,
                    SourceGridConstructionTag,
                    SourceZGridSizeTag,
                    OutsideHorizonEfoldsTag,
                    LargestSourceZTag,
                    SmallestSourceZTag,
                ],
                "_do_not_populate": True,
            }
            for k_exit in batch
        ]

        lookup_queue = RayWorkPool(
            pool,
            # payload_batch, not query_batch: query_batch is the TkWKBIntegration query, whereas
            # this queue looks up the TkNumericIntegration initial condition. Since prompt 12 the
            # two also carry different absolute tolerances, so dispatching query_batch here would
            # query TkNumericIntegration under the Green's-function tolerance and find nothing
            payload_batch,
            task_builder=lambda x: pool.object_get("TkNumericIntegration", **x),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,
            process_batch_size=20,
        )
        lookup_queue.run()

        # a k-mode without a numeric row has no parent, so no TkWKBIntegration row can be keyed
        # for it, whether or not one is stored (prompt 07: this used to be checked only for the
        # k-modes whose WKB row was missing)
        numeric_parents = {}
        for k_exit, Tk in zip(batch, lookup_queue.results):
            k_exit: wavenumber_exit_time
            Tk: TkNumericIntegration
            assert Tk._k_exit.store_id == k_exit.store_id

            if not Tk.available:
                print(
                    f"!! ERROR: attempt to compute WKB solution for k={k_exit.k.k_inv_Mpc:.5g}/Mpc without a pre-computed initial condition"
                )
                print(
                    f"|    For this k-mode, horizon entry occurs at z_entry={k_exit.z_exit:.5g}"
                )
                raise RuntimeError(
                    f"No initial condition for the WKB evolution is available"
                )

            numeric_parents[k_exit.store_id] = Tk

        # query for existing objects in the datastore matching these k modes, each keyed on the
        # numeric row it would start from. If they are present and validated, we assume them to
        # be complete. We don't attempt to recompute any objects already held in the store
        query_batch = [
            {
                "solver_labels": [],
                "model": model_proxy,
                "k": k_exit,
                "numeric_serial": numeric_parents[k_exit.store_id].store_id,
                "z_sample": None,
                "tags": [
                    TkProductionTag,
                    RunLabelTag,
                    SourceGridConstructionTag,
                    SourceZGridSizeTag,
                    OutsideHorizonEfoldsTag,
                    LargestSourceZTag,
                    SmallestSourceZTag,
                ],
                "_do_not_populate": True,
            }
            for k_exit in batch
        ]

        query_queue = RayWorkPool(
            pool,
            query_batch,
            task_builder=lambda x: pool.object_get("TkWKBIntegration", **x),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,
            process_batch_size=20,
        )
        query_queue.run()

        # which k-modes are missing?
        missing = [
            k_exit
            for obj, k_exit in zip(query_queue.results, batch)
            if not obj.available
        ]

        if len(missing) == 0:
            return []

        work_refs = []

        for k_exit in missing:
            k_exit: wavenumber_exit_time
            Tk: TkNumericIntegration = numeric_parents[k_exit.store_id]

            T_init = Tk.stop_T
            Tprime_init = Tk.stop_Tprime
            z_init = k_exit.z_exit - Tk.stop_deltaz_subh

            max_source = min(k_exit.z_exit_subh_e3, z_init)
            source_sample = z_source_sample.truncate(max_source, keep="lower")
            work_refs.append(
                pool.object_get(
                    "TkWKBIntegration",
                    solver_labels=solvers,
                    model=model_proxy,
                    k=k_exit,
                    numeric_serial=Tk.store_id,
                    z_init=z_init,
                    T_init=T_init,
                    Tprime_init=Tprime_init,
                    z_sample=source_sample,
                    tags=[
                        TkProductionTag,
                        RunLabelTag,
                        SourceGridConstructionTag,
                        SourceZGridSizeTag,
                        OutsideHorizonEfoldsTag,
                        LargestSourceZTag,
                        SmallestSourceZTag,
                    ],
                    _do_not_populate=True,
                )
            )

        return work_refs

    def build_Tk_WKB_work_label(Tk: TkWKBIntegration):
        return f"{args.job_name}-TkWKB-k{Tk.k.k_inv_Mpc:.3g}-{datetime.now().replace(microsecond=0).isoformat()}"

    def compute_Tk_numeric_work(Tk: TkWKBIntegration, label: Optional[str] = None):
        return Tk.compute(label=label)

    def validate_Tk_numeric_work(Tk: TkWKBIntegration):
        if not Tk.available:
            raise RuntimeError(
                "TkWKBIntegration object passed for validation, but is not yet available"
            )

        return pool.object_validate(Tk)

    if args.Tk_WKB_queue:
        Tk_WKB_work_batches = list(
            grouper(source_k_exit_times, n=50, incomplete="fill")
        )

        Tk_WKB_queue = RayWorkPool(
            pool,
            Tk_WKB_work_batches,
            task_builder=build_Tk_WKB_work,
            compute_handler=compute_Tk_numeric_work,
            validation_handler=validate_Tk_numeric_work,
            label_builder=build_Tk_numeric_work_label,
            title="CALCULATE WKB PART OF MATTER TRANSFER FUNCTIONS",
            store_results=False,
            create_batch_size=2,
            notify_batch_size=500,
            max_task_queue=100,
            process_batch_size=50,
            notify_min_time_interval=MIN_NOTIFY_INTERVAL,
        )
        Tk_WKB_queue.run()

    ## STEP 4
    ## BUILD QUADRATIC SOURCE FUNCTIONS FOR THE TENSOR MODES
    def build_tensor_source_work(batch):
        # grouper may fill with None values, so we need to strip those out
        batch = [x for x in batch if x is not None]

        binned_batch = {}
        for q, r in batch:
            if q not in binned_batch:
                binned_batch[q] = []
            binned_batch[q].append(r)

        # freeze q labels in a defined order, so we are guaranteed to know what order they come back in
        q_keys = list(binned_batch.keys())

        # a QuadSource is keyed on the two TkNumericIntegrations it is computed from
        # (prompts/datastore-integrity, prompt 09a), so their serials are resolved before the
        # existence query, for every (q, r) of the batch. Serial-only: the sample values are read
        # below, for the missing items only
        parent_k = {}
        for q, r in batch:
            parent_k[q.store_id] = q
            parent_k[r.store_id] = r
        parent_k_list = list(parent_k.values())

        Tk_serial_batch = [
            {
                "model": model_proxy,
                "z_sample": None,
                "k": k,
                "z_init": None,
                # TkNumericIntegration's own pair (prompt 12 of prompts/GkTk-remedial and
                # prompt 05a of prompts/tolerance-convergence); it is part of the datastore key,
                # so the work item and every lookup have to agree on it
                "atol": Tk_numeric_atol,
                "rtol": Tk_numeric_rtol,
                "tags": [
                    TkProductionTag,
                    RunLabelTag,
                    SourceGridConstructionTag,
                    SourceZGridSizeTag,
                    OutsideHorizonEfoldsTag,
                    LargestSourceZTag,
                    SmallestSourceZTag,
                ],
                "_do_not_populate": True,
            }
            for k in parent_k_list
        ]

        Tk_serial_queue = RayWorkPool(
            pool,
            Tk_serial_batch,
            task_builder=lambda x: pool.object_get("TkNumericIntegration", **x),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,
            process_batch_size=20,
        )
        Tk_serial_queue.run()

        Tk_serials = {}
        Tk_serial_missing = []
        for k, obj in zip(parent_k_list, Tk_serial_queue.results):
            if obj.available:
                Tk_serials[k.store_id] = obj.store_id
            else:
                Tk_serial_missing.append(k)

        if len(Tk_serial_missing) > 0:
            for k in Tk_serial_missing:
                print(
                    f"!! MISSING DATA WARNING ({datetime.now().replace(microsecond=0).isoformat()}) TkNumericIntegration for k={k.k.k_inv_Mpc}/Mpc, so no QuadSource can be looked up for it"
                )
            raise RuntimeError(
                f"QuadSource builder: {len(Tk_serial_missing)} transfer-function mode(s) have no TkNumericIntegration, so their QuadSource cannot be looked up"
            )

        query_batch = [
            {
                "shard_key": {"q": q},
                "payload": [
                    {
                        "model": model_proxy,
                        "r": r,
                        "Tq_serial": Tk_serials[q.store_id],
                        "Tr_serial": Tk_serials[r.store_id],
                        "z_sample": None,
                        # QuadSource has no tolerance: it names neither atol nor rtol in
                        # ComputeTargets/QuadSource.py or in its factory, and has no tolerance
                        # column. The pair this query used to carry was dead payload and was
                        # removed by prompt 05a of prompts/tolerance-convergence; the other two
                        # QuadSource lookups never carried it.
                        "tags": [
                            TkProductionTag,
                            RunLabelTag,
                            SourceGridConstructionTag,
                            SourceZGridSizeTag,
                            OutsideHorizonEfoldsTag,
                            LargestSourceZTag,
                            SmallestSourceZTag,
                        ],
                        "_do_not_populate": True,
                    }
                    for r in binned_batch[q]
                ],
            }
            for q in q_keys
        ]

        query_queue = RayWorkPool(
            pool,
            query_batch,
            task_builder=lambda x: pool.object_get_vectorized(
                "QuadSource", x["shard_key"], payload_data=x["payload"]
            ),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,
            process_batch_size=20,
        )
        query_queue.run()

        missing_labels = [
            (q, r)
            for q, query_outcomes in zip(q_keys, query_queue.results)
            for r, obj in zip(binned_batch[q], query_outcomes)
            if not obj.available
        ]

        if len(missing_labels) == 0:
            return []

        missing_set = set(q for q, r in missing_labels)
        missing_set.update(r for q, r in missing_labels)
        missing_Tk = list(missing_set)

        Tk_lookup_batch = [
            {
                "model": model_proxy,
                "z_sample": None,
                "k": k,
                "z_init": None,
                # TkNumericIntegration's own pair (prompt 12 of prompts/GkTk-remedial and
                # prompt 05a of prompts/tolerance-convergence); it is part of the datastore key,
                # so the work item and every lookup have to agree on it
                "atol": Tk_numeric_atol,
                "rtol": Tk_numeric_rtol,
                "tags": [
                    TkProductionTag,
                    RunLabelTag,
                    SourceGridConstructionTag,
                    SourceZGridSizeTag,
                    OutsideHorizonEfoldsTag,
                    LargestSourceZTag,
                    SmallestSourceZTag,
                ],
            }
            for k in missing_Tk
        ]

        Tk_lookup_queue = RayWorkPool(
            pool,
            Tk_lookup_batch,
            task_builder=lambda x: pool.object_get("TkNumericIntegration", **x),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,
            process_batch_size=20,
        )
        Tk_lookup_queue.run()

        Tk_cache = {
            k.store_id: obj for k, obj in zip(missing_Tk, Tk_lookup_queue.results)
        }

        work_refs = []

        for q, r in missing_labels:
            q: wavenumber_exit_time
            r: wavenumber_exit_time

            # ensure that q, r are ordered respecting the triangular condition
            assert q.k <= r.k

            Tq: TkNumericIntegration = Tk_cache[q.store_id]
            Tr: TkNumericIntegration = Tk_cache[r.store_id]

            missing_data = False
            if not Tq.available:
                missing_data = True
                print(
                    f"!! MISSING DATA WARNING ({datetime.now().replace(microsecond=0).isoformat()}) TkNumericIntegration for q={q.k.k_inv_Mpc}/Mpc"
                )

            if not Tr.available:
                missing_data = True
                print(
                    f"!! MISSING DATA WARNING ({datetime.now().replace(microsecond=0).isoformat()}) TkNumericIntegration for r={r.k.k_inv_Mpc}/Mpc"
                )

            if missing_data:
                raise RuntimeError(
                    f"QuadSource builder: missing or incomplete source data for q={q.k.k_inv_Mpc}/Mpc, r={r.k.k_inv_Mpc}/Mpc"
                )

            # pass the full source grid: QuadSource truncates it internally to the region
            # where *both* Tq and Tr are still described by their numeric representation
            # (plus the exactly-known super-horizon region above it). Since prompts/handover
            # prompt 12 the values it stores end HANDOVER_OVERLAP_NODES grid nodes below the
            # switch node of the factor that hands over earlier (the largest grid node below
            # the larger of the two Tk z_init); a consumer evaluates the spline only down to
            # that switch node. Below it at least one transfer function is oscillatory and the
            # source term cannot be represented by a spline through sampled values; that
            # region is handled from the Liouville-Green representation instead.
            work_refs.append(
                {
                    "ref": pool.object_get(
                        "QuadSource",
                        model=model_proxy,
                        z_sample=z_source_sample,
                        q=q,
                        r=r,
                        Tq_serial=Tq.store_id,
                        Tr_serial=Tr.store_id,
                        tags=[
                            TkProductionTag,
                            RunLabelTag,
                            SourceGridConstructionTag,
                            SourceZGridSizeTag,
                            OutsideHorizonEfoldsTag,
                            LargestSourceZTag,
                            SmallestSourceZTag,
                        ],
                    ),
                    "compute_payload": {"Tq": Tq, "Tr": Tr},
                }
            )

        return work_refs

    def compute_tensor_source_work(
        calc: QuadSource, payload, label: Optional[str] = None
    ):
        return calc.compute(payload=payload, label=label)

    def validate_tensor_source_work(calc: QuadSource):
        if not calc.available:
            raise RuntimeError(
                "QuadSource object passed for validation, but is not yet available"
            )

        return pool.object_validate(calc)

    def build_tensor_source_work_label(calc: QuadSource):
        q = calc.q
        r = calc.r
        return f"{args.job_name}-tensor-src-q{q.k_inv_Mpc:.3g}-r{r.k_inv_Mpc:.3g}-{datetime.now().replace(microsecond=0).isoformat()}"

        # the source term is obviously symmetric, so we do not need to compute QuadSource on
        # a square q x r grid; it will suffice to do so on an upper or lower triangle where q <= r.
        # Then we can obtain the other values by reflection.

    if args.quad_source_queue:
        # The ordering of pairs should be stable, because source_k_exit_times is ordered.
        tensor_source_grid = list(
            grouper(
                itertools.combinations_with_replacement(source_k_exit_times, 2),
                n=50,
                incomplete="fill",
            )
        )

        QuadSource_queue = RayWorkPool(
            pool,
            tensor_source_grid,
            task_builder=build_tensor_source_work,
            validation_handler=validate_tensor_source_work,
            label_builder=build_tensor_source_work_label,
            title="CALCULATE QUADRATIC SOURCE TERMS",
            store_results=False,
            create_batch_size=1,
            max_task_queue=300,
            process_batch_size=20,
            notify_min_time_interval=MIN_NOTIFY_INTERVAL,
        )
        QuadSource_queue.run()

    ## STEP 5
    ## COMPUTE TENSOR GREEN'S FUNCTIONS NUMERICALLY FOR RESPONSE TIMES NOT TOO FAR INSIDE THE HORIZON
    def build_Gk_numeric_work(batch: List[redshift]):
        # grouper may fill with None values, so we need to strip those out
        batch = [x for x in batch if x is not None]

        # query all k-modes for the range of source redshifts we have been given
        query_batch = [
            {
                "shard_key": {"k": k_exit},
                "payload": [
                    {
                        "solver_labels": [],
                        "model": model_proxy,
                        "z_source": z_source,
                        "z_sample": None,
                        # GkNumericIntegration's own pair (prompt 05a of
                        # prompts/tolerance-convergence); part of the datastore key
                        "atol": Gk_numeric_atol,
                        "rtol": Gk_numeric_rtol,
                        "tags": [
                            GkProductionTag,
                            RunLabelTag,
                            SourceGridConstructionTag,
                            SourceZGridSizeTag,  # restrict query to integrations with the correct source grid size
                            ResponseZGridSizeTag,  # restrict query to integrations with the correct response grid size
                            LargestSourceZTag,
                            SmallestSourceZTag,
                            ResponseSparsenessZTag,
                        ],
                        "_do_not_populate": True,
                    }
                    for z_source in batch
                ],
            }
            for k_exit in response_k_exit_times
        ]

        query_queue = RayWorkPool(
            pool,
            query_batch,
            task_builder=lambda x: pool.object_get_vectorized(
                "GkNumericIntegration", x["shard_key"], payload_data=x["payload"]
            ),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,  # may need to tweak relative to number of shards
            process_batch_size=20,
        )
        query_queue.run()

        # which combinations of k-mode and source redshift are missing?
        missing = {
            k_exit.store_id: [
                z_source
                for obj, z_source in zip(query_outcomes, batch)
                if not obj.available
            ]
            for query_outcomes, k_exit in zip(
                query_queue.results, response_k_exit_times
            )
        }

        work_refs = []

        for k_exit in response_k_exit_times:
            k_exit: wavenumber_exit_time

            # we don't calculate numeric Green's functions when the response redshift
            # is too far inside the horizon, later than this, because the oscillations become rapid,
            # and we are better switching to a WKB approximation.
            # Typically, we cannot continue the numeric integration more than about 6 or 7 e-folds
            # inside the horizon.
            # However, we do need a bit of leeway. We sometimes cannot get WKB values for
            # z_source/z_response combinations that are both close to the 3-efold crossover point.
            # This is because we don't find a boundary conditions for the WKB evolution until
            # some time after z_source.
            # The upshot is that we don't find enough overlap between the numeric and WKB regions
            # to allow a smooth handover. To deal with this, we allow z_source to go as far as
            # 6 e-folds inside the horizon.
            for z_source in missing[k_exit.store_id]:
                z_source: redshift

                if z_source.z > k_exit.z_exit_subh_e4 - DEFAULT_FLOAT_PRECISION:
                    # cut down response zs, at which we sample the Green's function, to those that are
                    # (1) later than the source, and (2) earlier than the 6-efolds-inside-the-horizon
                    # point (with a 15% tolerance).
                    #
                    # As for the transfer function above, the 15% tolerance is not what it
                    # appears: in "stop" mode the ODE terminates on an event at z_e6 and
                    # numeric_with_phase_cut skips its expected_values check, so the samples
                    # requested between z_e6 and 0.85*z_e6 are never produced. The returned
                    # sample list is silently shorter than response_zs; consumers cope. The
                    # constant is left alone because changing it is a hand-over decision
                    # (review §10.2).
                    response_zs = z_response_sample.truncate(
                        z_source, keep="lower"
                    ).truncate(0.85 * k_exit.z_exit_subh_e6, keep="higher-include")

                    if len(response_zs) > 0:
                        work_refs.append(
                            pool.object_get(
                                "GkNumericIntegration",
                                solver_labels=solvers,
                                model=model_proxy,
                                k=k_exit,
                                z_source=z_source,
                                z_sample=response_zs,
                                # GkNumericIntegration's own pair (prompt 05a of
                                # prompts/tolerance-convergence); part of the datastore key
                                atol=Gk_numeric_atol,
                                rtol=Gk_numeric_rtol,
                                tags=[
                                    GkProductionTag,
                                    RunLabelTag,
                                    SourceGridConstructionTag,
                                    SourceZGridSizeTag,
                                    ResponseZGridSizeTag,
                                    LargestSourceZTag,
                                    SmallestSourceZTag,
                                    ResponseSparsenessZTag,
                                ],
                                mode="stop",
                                _do_not_populate=True,  # ignored if object does not already exist in database, so does not spoil work scheduling
                            )
                        )

        return work_refs

    def build_Gk_numeric_work_label(Gk: GkNumericIntegration):
        return f"{args.job_name}-GkNumeric-k{Gk.k.k_inv_Mpc:.3g}-sourcez{Gk.z_source.z:.5g}-{datetime.now().replace(microsecond=0).isoformat()}"

    def compute_Gk_numeric_work(Gk: GkNumericIntegration, label: Optional[str] = None):
        return Gk.compute(label=label)

    def validate_Gk_numeric_work(Gk: GkNumericIntegration):
        if not Gk.available:
            raise RuntimeError(
                "GkNumericIntegration object passed for validation, but is not yet available"
            )

        return pool.object_validate(Gk)

    if args.Gk_numeric_queue:
        # group work by source redshift
        # (then we have to compute Green's functions for all k modes and response redshifts, given this source)
        Gk_numeric_work_batches = list(
            grouper(z_source_sample, n=50, incomplete="fill")
        )

        # see the transfer-function queue above: the per-object warning is replaced by one
        # accumulator per sector and a summary printed when the queue drains
        Gk_unresolved_osc = {}

        Gk_numeric_queue = RayWorkPool(
            pool,
            Gk_numeric_work_batches,
            task_builder=build_Gk_numeric_work,
            compute_handler=compute_Gk_numeric_work,
            validation_handler=validate_Gk_numeric_work,
            label_builder=build_Gk_numeric_work_label,
            post_handler=lambda obj: record_unresolved_osc(Gk_unresolved_osc, obj),
            title="CALCULATE NUMERICAL PART OF TENSOR GREEN FUNCTIONS",
            store_results=False,
            create_batch_size=2,
            notify_batch_size=2000,
            max_task_queue=100,
            process_batch_size=50,
            notify_min_time_interval=MIN_NOTIFY_INTERVAL,
        )
        Gk_numeric_queue.run()

        for line in format_unresolved_osc_summary(
            Gk_unresolved_osc, "tensor Green's functions, numerical part"
        ):
            print(line)

    ## STEP 6
    ## COMPUTE TENSOR GREEN'S FUNCTIONS USING THE WKB APPROXIMATION FOR RESPONSE TIMES INSIDE THE HORIZON
    def build_Gk_WKB_work(batch: List[redshift]):
        # grouper may fill with None values, so we need to strip those out
        batch = [x for x in batch if x is not None]

        # build GKWKBIntegration work items for a batch of z_source times

        # Query for a GkNumericIntegration instance for each combination of model, k_exit, and z_source.
        # If one exists, it will be used to set initial conditions for the WKB part of the evolution.
        # We want to do this in a vectorized way, pulling an entire batch of GkNumericIntegration instances
        # for a range of z-source values from the same shard. This is more efficient than paying the Ray and database
        # overhead for multiple lookups.
        # A GkWKBIntegration is keyed on the numeric row it starts from, or on the pure-WKB marker
        # (prompts/datastore-integrity, prompt 07), so this lookup comes first, over the whole
        # batch: the existence query below has to say which row it means. Serial-only: only the
        # serial and the stop_* columns are used, and they are returned without the sample values
        payload_batch = [
            {
                # note we don't specify the k mode as part of the main payload
                # instead we specify it separately to object_get_vectorized()
                "shard_key": {"k": k_exit},
                "payload": [
                    {
                        "solver_labels": [],
                        "model": model_proxy,
                        "z_source": z_source,
                        "z_sample": None,
                        # GkNumericIntegration's own pair (prompt 05a of
                        # prompts/tolerance-convergence); part of the datastore key
                        "atol": Gk_numeric_atol,
                        "rtol": Gk_numeric_rtol,
                        "tags": [
                            GkProductionTag,
                            RunLabelTag,
                            SourceGridConstructionTag,
                            SourceZGridSizeTag,
                            ResponseZGridSizeTag,
                            LargestSourceZTag,
                            SmallestSourceZTag,
                            ResponseSparsenessZTag,
                        ],
                        "_do_not_populate": True,
                    }
                    for z_source in batch
                ],
            }
            for k_exit in response_k_exit_times
        ]

        lookup_queue = RayWorkPool(
            pool,
            payload_batch,
            task_builder=lambda x: pool.object_get_vectorized(
                "GkNumericIntegration", x["shard_key"], payload_data=x["payload"]
            ),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,  # may need to tweak relative to number of shards
            process_batch_size=20,
        )
        lookup_queue.run()

        # the seeded-or-pure choice for every (k, z_source), made before the existence query:
        # the numeric parent, or None for a pure-WKB row (Gk_WKB_numeric_parent)
        numeric_parents = {}
        for k_exit, Gk_data in zip(response_k_exit_times, lookup_queue.results):
            k_exit: wavenumber_exit_time
            Gk_data: List[GkNumericIntegration]

            for z_source, Gk in zip(batch, Gk_data):
                # be defensive about ensuring provenance for our data products
                Gk: GkNumericIntegration
                assert Gk._k_exit.store_id == k_exit.store_id
                assert Gk._z_source.store_id == z_source.store_id

                numeric_parents[(k_exit.store_id, z_source.store_id)] = (
                    Gk_WKB_numeric_parent(k_exit, z_source, Gk)
                )

        # the key each existence query and construction passes: the parent's serial, or the
        # explicit pure-WKB marker
        numeric_keys = {
            key: (parent.store_id if parent is not None else GkWKBIntegration.PURE_WKB)
            for key, parent in numeric_parents.items()
        }

        # query for existing objects in the datastore matching these z_source times, each keyed on
        # the numeric row it would start from, or as pure WKB.
        # if they are present (and validated) we assume them to be complete.
        # We don't attempt to recompute objects that are already in the store.
        query_batch = [
            {
                "shard_key": {"k": k_exit},
                "payload": [
                    {
                        "solver_labels": [],
                        "model": model_proxy,
                        "z_source": z_source,
                        "numeric_serial": numeric_keys[
                            (k_exit.store_id, z_source.store_id)
                        ],
                        "z_sample": None,
                        "tags": [
                            GkProductionTag,
                            RunLabelTag,
                            SourceGridConstructionTag,
                            SourceZGridSizeTag,  # restrict query to integrations with the correct source grid size
                            ResponseZGridSizeTag,  # restrict query to integrations with the correct response grid size
                            LargestSourceZTag,
                            SmallestSourceZTag,
                            ResponseSparsenessZTag,
                        ],
                        "_do_not_populate": True,
                    }
                    for z_source in batch
                ],
            }
            for k_exit in response_k_exit_times
        ]

        query_queue = RayWorkPool(
            pool,
            query_batch,
            task_builder=lambda x: pool.object_get_vectorized(
                "GkWKBIntegration", x["shard_key"], payload_data=x["payload"]
            ),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,  # may need to tweak relative to number of shards
            process_batch_size=20,
        )
        query_queue.run()

        # determine which objects are missing
        missing = {
            k_exit.store_id: [
                z_source
                for obj, z_source in zip(query_outcomes, batch)
                if not obj.available
            ]
            for query_outcomes, k_exit in zip(
                query_queue.results, response_k_exit_times
            )
        }

        work_refs = []

        response_pools = {
            z_source.store_id: z_response_sample.truncate(z_source, keep="lower")
            for z_source in batch
        }

        for k_exit in response_k_exit_times:
            k_exit: wavenumber_exit_time

            for z_source in missing[k_exit.store_id]:
                # the numeric parent chosen above, or None for pure WKB
                Gk: Optional[GkNumericIntegration] = numeric_parents[
                    (k_exit.store_id, z_source.store_id)
                ]

                response_sample = response_pools[z_source.store_id]

                if len(response_sample) == 0:
                    continue

                # the seeded-or-pure choice is Gk_WKB_numeric_parent's; see its docstring
                if Gk is not None:
                    # obtain initial data and initial time from the GkNumericIntegration object
                    G_init = Gk.stop_G
                    Gprime_init = Gk.stop_Gprime
                    z_init = k_exit.z_exit - Gk.stop_deltaz_subh

                    # Cut the response times so that we only extract responses later than 3-efolds inside the horizon,
                    # or after z_init, whichever is later
                    #
                    # Note that this means there may be z_source/z_response combinations that we do not get WKB values for.
                    # These can cause incompleteness when building GkSource objects (see below), if we are not
                    # careful to allow sufficient overlap with the purely numeric results.
                    max_response = min(k_exit.z_exit_subh_e3, z_init)
                    response_sample = response_sample.truncate(
                        max_response, keep="lower"
                    )

                    if len(response_sample) > 0:
                        work_refs.append(
                            pool.object_get(
                                "GkWKBIntegration",
                                solver_labels=solvers,
                                model=model_proxy,
                                k=k_exit,
                                z_source=z_source,
                                numeric_serial=Gk.store_id,
                                z_init=z_init,
                                G_init=G_init,
                                Gprime_init=Gprime_init,
                                z_sample=response_sample,
                                tags=[
                                    GkProductionTag,
                                    RunLabelTag,
                                    SourceGridConstructionTag,
                                    SourceZGridSizeTag,
                                    ResponseZGridSizeTag,
                                    LargestSourceZTag,
                                    SmallestSourceZTag,
                                    ResponseSparsenessZTag,
                                ],
                                _do_not_populate=True,
                                # can specify this, but we know every object we query will not exist in the datastore, so redundant really
                            )
                        )
                else:
                    # no pre-computed initial condition available.
                    # This is OK and expected if the z_source is sufficiently far after horizon re-entry,
                    # but we should warn if we expect an initial condition to be available
                    if z_source.z > k_exit.z_exit_subh_e3 - DEFAULT_FLOAT_PRECISION:
                        print(
                            f"!! WARNING: no numerically-computed initial condition is available for k={k_exit.k.k_inv_Mpc:.5g}/Mpc, z_source={z_source.z:.5g}"
                        )
                        print(
                            f"|    This may indicate that GkNumericIntegration records for all necessary initial conditions are not present in the datastore."
                        )

                    if z_source.z >= k_exit.z_exit:
                        print(
                            f"!! ERROR: attempt to compute WKB solution for k={k_exit.k.k_inv_Mpc:.5g}/Mpc, z_source={z_source.z:.5g} without a pre-computed initial condition"
                        )
                        print(
                            f"|    For this k-mode, horizon entry occurs at z_entry={k_exit.z_exit:.5g}"
                        )
                        raise RuntimeError(
                            f"No initial condition for the WKB evolution is available"
                        )

                    work_refs.append(
                        pool.object_get(
                            "GkWKBIntegration",
                            solver_labels=solvers,
                            model=model_proxy,
                            k=k_exit,
                            z_source=z_source,
                            numeric_serial=GkWKBIntegration.PURE_WKB,
                            G_init=0.0,
                            Gprime_init=1.0,
                            z_sample=response_sample,
                            tags=[
                                GkProductionTag,
                                RunLabelTag,
                                SourceGridConstructionTag,
                                SourceZGridSizeTag,
                                ResponseZGridSizeTag,
                                LargestSourceZTag,
                                SmallestSourceZTag,
                                ResponseSparsenessZTag,
                            ],
                        )
                    )

        return work_refs

    def build_Gk_WKB_work_label(Gk: GkWKBIntegration):
        return f"{args.job_name}-GkWKB-k{Gk.k.k_inv_Mpc:.3g}-sourcez{Gk.z_source.z:.5g}-zinit{Gk.z_init:.5g}-{datetime.now().replace(microsecond=0).isoformat()}"

    def compute_Gk_WKB_work(Gk: GkWKBIntegration, label: Optional[str] = None):
        return Gk.compute(label=label)

    def validate_Gk_WKB_work(Gk: GkWKBIntegration):
        if not Gk.available:
            raise RuntimeError(
                "GkWKBIntegration object passed for validation, but is not yet available"
            )

        return pool.object_validate(Gk)

    if args.Gk_WKB_queue:
        Gk_WKB_work_batches = list(grouper(z_source_sample, n=50, incomplete="fill"))

        Gk_WKB_queue = RayWorkPool(
            pool,
            Gk_WKB_work_batches,
            task_builder=build_Gk_WKB_work,
            compute_handler=compute_Gk_WKB_work,
            validation_handler=validate_Gk_WKB_work,
            label_builder=build_Gk_WKB_work_label,
            title="CALCULATE WKB PART OF TENSOR GREEN FUNCTIONS",
            store_results=False,
            create_batch_size=2,
            notify_batch_size=2000,
            max_task_queue=100,
            process_batch_size=50,
            notify_min_time_interval=MIN_NOTIFY_INTERVAL,
        )
        Gk_WKB_queue.run()

    # STEP 7
    # REBUILD TENSOR GREEN'S FUNCTIONS AS FUNCTIONS OF THE SOURCE REDSHIFT, RATHER THAN THE RESPONSE REDSHIFT
    # (In theory we could construct G_k as functions of the source redshift z' on-the-fly when we need them.
    # Storing the rebuilt tensor Green's functions in the datastore is, in this sense, redundant. But it is likely much faster
    # to pre-build and cache, because we need to perform complicated table lookups with joins in order to extract the relevant
    # solution points from GkNumericValue and GkWKValue rows. Also, there is the reproducibility angle of keeping a record of what
    # rebuilt data products we used.)
    def resolve_GkSource_parents(wanted):
        """
        The parent set of every GkSource that ``wanted`` names, as the GkSource stage assembles it
        (prompts/datastore-integrity, prompt 09b). ``wanted`` is a list of
        ``(k_exit, [z_response, ...])``. The result maps ``(k_exit.store_id, z_response.store_id)``
        to the canonical parent set: for each z_source of the grid the GkSource stage assembles
        over, ``z_source_sample.truncate(z_response, keep="higher")``, the GkNumericIntegration and
        GkWKBIntegration serials whose values at z_response it is assembled from.

        The two value reads are made serial-only (``parents_only``), with the payload
        build_missing_GkSource reads the values with. The GkSource stage, the GkSourcePolicyData
        stage and the QuadSourceIntegral stage all key their GkSource lookups on what this
        returns, so none can compute a different set (the user's decision, 2026-09-30).
        """
        items = [
            (k_exit, z_response)
            for k_exit, z_responses in wanted
            for z_response in z_responses
        ]
        if len(items) == 0:
            return {}

        payload_batch = [
            {
                "shard_key": {"k": k_exit},
                "object": cls_name,
                "payload": {
                    "model": model_proxy,
                    "z": z_response,
                    "parents_only": True,
                    **(
                        {"atol": Gk_numeric_atol, "rtol": Gk_numeric_rtol}
                        if cls_name == "GkNumericValue"
                        else {}
                    ),
                    "tags": [
                        GkProductionTag,
                        RunLabelTag,
                        SourceGridConstructionTag,
                        SourceZGridSizeTag,
                        ResponseZGridSizeTag,
                        LargestSourceZTag,
                        SmallestSourceZTag,
                        ResponseSparsenessZTag,
                    ],
                },
            }
            for k_exit, z_response in items
            for cls_name in ["GkNumericValue", "GkWKBValue"]
        ]
        lookup_queue = RayWorkPool(
            pool,
            payload_batch,
            task_builder=lambda x: pool.object_read_batch(
                x["object"], x["shard_key"], **x["payload"]
            ),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=5,  # may need to tweak relative to number of shards
            process_batch_size=10,
        )
        lookup_queue.run()

        parents = {}
        for i, (k_exit, z_response) in enumerate(items):
            parents[(k_exit.store_id, z_response.store_id)] = (
                GkSource_parent_set_of_serials(
                    z_source_sample.truncate(z_response, keep="higher"),
                    dict(lookup_queue.results[2 * i]),
                    dict(lookup_queue.results[2 * i + 1]),
                )
            )
        return parents

    def build_GkSource_batch(batch: List[redshift]):
        # grouper may fill with None values, so we need to strip those out
        batch = [x for x in batch if x is not None]

        # try to do parallel lookup of the GkNumericIntegration/GkWKBIntegration records needed
        # to process this batch
        z_source_pool = {
            z_response.store_id: z_source_sample.truncate(z_response, keep="higher")
            for z_response in batch
        }

        # a GkSource is keyed on the Gk rows it is assembled from, so the parent set of every
        # (k, z_response) in the batch is read, serial-only, before the existence query
        # (prompts/datastore-integrity, prompt 09b)
        GkSource_parents = resolve_GkSource_parents(
            [(k_exit, batch) for k_exit in response_k_exit_times]
        )

        # first, determine which GkSource objects are missing from the datastore. We do not rebuild (or even re-query) any that are already
        # present (although we do not attempt to validate them either). Even querying has an impact: scheduling a remote database lookup,
        # serialization/deserialization of the output product, etc.
        query_batch = [
            {
                "shard_key": {"k": k_exit},
                "payload": [
                    {
                        "model": model_proxy,
                        "z_response": z_response,
                        "z_sample": None,
                        "parents": GkSource_parents[
                            (k_exit.store_id, z_response.store_id)
                        ],
                        "tags": [
                            GkProductionTag,
                            RunLabelTag,
                            SourceGridConstructionTag,
                            SourceZGridSizeTag,
                            ResponseZGridSizeTag,
                            LargestSourceZTag,
                            SmallestSourceZTag,
                            ResponseSparsenessZTag,
                        ],
                        "_do_not_populate": True,
                    }
                    for z_response in batch
                ],
            }
            for k_exit in response_k_exit_times
        ]

        # we use object_get_vectorized() to query a whole batch of GkSource objects on the same shard. This helps amortize the overheads
        # of the remote database lookup.
        query_queue = RayWorkPool(
            pool,
            query_batch,
            task_builder=lambda x: pool.object_get_vectorized(
                "GkSource", x["shard_key"], payload_data=x["payload"]
            ),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,  # may need to tweak relative to number of shards
            process_batch_size=20,
        )
        query_queue.run()

        # determine which z_response values are missing for each k_exit value
        missing = {
            k_exit.store_id: [
                z_response
                for obj, z_response in zip(query_outcomes, batch)
                if not obj.available
            ]
            for query_outcomes, k_exit in zip(
                query_queue.results, response_k_exit_times
            )
        }

        work_refs = build_missing_GkSource(missing, z_source_pool, GkSource_parents)

        return work_refs

    def build_missing_GkSource(missing, z_source_pool, GkSource_parents):
        # all the z-source values for a single k-mode will be held on the same database shard.
        # It's critical that we look these up efficiently. We use the object_read_batch() API
        # so that we can collect an entire set of z_source values for a given z_response value,
        # in a single database query
        payload_batch = [
            {
                # note we don't specify the k mode as part of the main payload
                # instead we specify it separately to object_read_batch()
                "shard_key": {"k": k_exit},
                "object": cls_name,
                "payload": {
                    "model": model_proxy,
                    "z": z_response,  # no specification of z_source; means we read all available z_source values
                    # GkNumericIntegration keeps its tolerance pair -- it reaches a DOP853 solver
                    # -- while GkWKBIntegration lost it in prompt 05 of prompts/tolerance-convergence,
                    # and its accuracy key (the exact phase's settings since handover prompt 23) is
                    # not the caller's to supply.
                    # One payload serves both classes, so the pair is added only for the one that
                    # still has it.
                    **(
                        {"atol": Gk_numeric_atol, "rtol": Gk_numeric_rtol}
                        if cls_name == "GkNumericValue"
                        else {}
                    ),
                    "tags": [
                        GkProductionTag,
                        RunLabelTag,
                        SourceGridConstructionTag,
                        SourceZGridSizeTag,
                        ResponseZGridSizeTag,
                        LargestSourceZTag,
                        SmallestSourceZTag,
                        ResponseSparsenessZTag,
                    ],
                },
            }
            for k_exit in response_k_exit_times
            for z_response in missing[k_exit.store_id]
            for cls_name in ["GkNumericValue", "GkWKBValue"]
        ]
        lookup_queue = RayWorkPool(
            pool,
            payload_batch,
            task_builder=lambda x: pool.object_read_batch(
                x["object"], x["shard_key"], **x["payload"]
            ),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=5,  # may need to tweak relative to number of shards
            process_batch_size=10,
        )
        lookup_queue.run()

        work_refs = []

        i = 0
        for k_exit in response_k_exit_times:
            k_exit: wavenumber_exit_time

            for z_response in missing[k_exit.store_id]:
                z_response: redshift
                GkNs = lookup_queue.results[i]
                GkWs = lookup_queue.results[i + 1]

                i += 2

                numeric_data = {}
                WKB_data = {}

                for GkN in GkNs:
                    GkN: GkNumericValue
                    assert isinstance(GkN, GkNumericValue)

                    # the _k_exit and _z_source fields are not part of the public API for these
                    # objects, but they are set by the data store after deserialization
                    assert GkN._k_exit.store_id == k_exit.store_id
                    assert GkN.z.store_id == z_response.store_id

                    numeric_data[GkN._z_source.store_id] = GkN

                for GkW in GkWs:
                    GkW: GkWKBValue
                    assert isinstance(GkW, GkWKBValue)

                    assert GkW._k_exit.store_id == k_exit.store_id
                    assert GkW.z.store_id == z_response.store_id

                    WKB_data[GkW._z_source.store_id] = GkW

                # ensure there is at least one numeric or WKB data point for every source redshift we need
                missing_sources = [
                    z_source
                    for z_source in z_source_pool[z_response.store_id]
                    if z_source.store_id not in numeric_data
                    and z_source.store_id not in WKB_data
                ]
                if len(missing_sources) > 0:
                    print(
                        f"!! MISSING DATA WARNING ({datetime.now().replace(microsecond=0).isoformat()}) when building GkSource for k={k_exit.k.k_inv_Mpc:.5g}/Mpc, z_response={z_response.z:.5g} (store_id={z_response.store_id})"
                    )
                    for missing_zsource in missing_sources[:20]:
                        print(
                            f"|  -- z_source={missing_zsource.z:.5g} (store_id={missing_zsource.store_id})"
                        )
                    expected = len(z_source_pool[z_response.store_id])
                    missing = len(missing_sources)
                    if missing > 15:
                        print("|  ... (more missing redshifts skipped)")
                    print(
                        f"|     total missing = {missing} out of {expected} = {missing / expected:.2%}"
                    )
                    raise RuntimeError(
                        f"GkSource builder: missing or incomplete source data for k={k_exit.k.k_inv_Mpc:.5g}/Mpc, z_response={z_response.z:.5g}"
                    )

                # note that the payload for each GkSource workload can be quite large, so we do not want to overload the queue
                # with pending compute/store/validate tasks. These all involve passing around the (possibly large) resulting object.
                work_refs.append(
                    {
                        "ref": pool.object_get(
                            "GkSource",
                            model=model_proxy,
                            k=k_exit,
                            z_response=z_response,
                            z_sample=z_source_pool[z_response.store_id],
                            # the set the existence query was keyed on; compute() asserts that
                            # the values it is handed are read from exactly these rows
                            parents=GkSource_parents[
                                (k_exit.store_id, z_response.store_id)
                            ],
                            tags=[
                                GkProductionTag,
                                RunLabelTag,
                                SourceGridConstructionTag,
                                SourceZGridSizeTag,
                                ResponseZGridSizeTag,
                                LargestSourceZTag,
                                SmallestSourceZTag,
                                ResponseSparsenessZTag,
                            ],
                        ),
                        "compute_payload": {
                            "numeric": numeric_data,
                            "WKB": WKB_data,
                        },
                    }
                )

        return work_refs

    def build_GkSource_work_label(Gk: GkSource):
        return f"{args.job_name}-GkSource-k{Gk.k.k_inv_Mpc:.3g}-responsez{Gk.z_response.z:.5g}-{datetime.now().replace(microsecond=0).isoformat()}"

    def compute_GkSource_work(Gk: GkSource, payload, label: Optional[str] = None):
        return Gk.compute(payload=payload, label=label)

    def validate_GkSource_work(Gk: GkSource):
        if not Gk.available:
            raise RuntimeError(
                "GkSource object passed for validation, but is not yet available"
            )

        return pool.object_validate(Gk)

    dump_incomplete = args.dump_incomplete is not None
    dump_incomplete_path = (
        Path(args.dump_incomplete).resolve() if dump_incomplete else None
    )
    if dump_incomplete:
        print(
            f'\n** INCOMPLETE GkSourcePolicyData OBJECTS WILL BE DUMPED TO "{dump_incomplete_path}"'
        )

    @ray.remote
    def dump_incomplete_GkSourcePolicy(obj: GkSourcePolicyData):
        output_folder = (
            dump_incomplete_path
            / f"store_id={obj.store_id}_k={obj.k.k_inv_Mpc:.5g}_zresponse={obj.z_response.z:.5g}"
        )
        output_folder.mkdir(parents=True, exist_ok=True)

        source = obj._source_proxy.get()

        data = {
            "policy_store_id": obj.store_id,
            "type": obj.type,
            "quality": obj.quality,
            "crossover_z": obj.crossover_z,
            "metadata": obj.metadata,
            "source_store_id": source.store_id,
            "model_store_id": source.model_proxy.store_id,
            "k_inv_Mpc": source.k.k_inv_Mpc,
            "k_store_id": source.k.store_id,
            "k_exit_store_id": source._k_exit.store_id,
            "z_exit": source._k_exit.z_exit,
            "z_exit_subh_e3": source._k_exit.z_exit_subh_e3,
            "z_exit_subh_e4": source._k_exit.z_exit_subh_e4,
            "z_exit_subh_e5": source._k_exit.z_exit_subh_e5,
            "z_exit_subh_e6": source._k_exit.z_exit_subh_e6,
            "z_response": source.z_response.z,
            "z_response_store_id": source.z_response.store_id,
            "z_response_efolds_subh": bg_model.efolds_subh(source.k, source.z_response),
            "numeric_z_source_limit": sqrt(
                source._k_exit.z_exit_subh_e3 * source._k_exit.z_exit_subh_e4
            ),
            "numeric_z_source_limit_efolds": bg_model.efolds_subh(
                source.k,
                sqrt(source._k_exit.z_exit_subh_e3 * source._k_exit.z_exit_subh_e4),
            ),
            "z_sample": [z.z for z in source.z_sample],
            "z_sample_size": len(source.z_sample),
            "values_size": len(source.values) if source.values is not None else None,
            "numeric_smallest_z": (
                source.numeric_smallest_z.z
                if source.numeric_smallest_z is not None
                else None
            ),
            "numeric_smallest_z_store_id": (
                source.numeric_smallest_z.store_id
                if source.numeric_smallest_z is not None
                else None
            ),
            "primary_WKB_largest_z": (
                source.primary_WKB_largest_z.z
                if source.primary_WKB_largest_z is not None
                else None
            ),
            "primary_WKB_largest_z_store_id": (
                source.primary_WKB_largest_z.store_id
                if source.primary_WKB_largest_z is not None
                else None
            ),
            "label": source.label,
            "tags": [tag.label for tag in source.tags],
        }

        data_file = output_folder / "data.json"
        with open(data_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)

        df: DataFrame = source.values_as_DataFrame()
        csv_file = output_folder / "values.csv"
        df.to_csv(csv_file, header=True, index=False)

    GkSourcePolicy_statistics = {}

    def postprocess_GkSourcePolicy(obj: GkSourcePolicyData):
        global GkSourcePolicy_total

        policy: GkSourcePolicy = obj.policy
        policy_label = policy.label
        key = policy_label if policy_label is not None else policy.store_id

        if key not in GkSourcePolicy_statistics:
            GkSourcePolicy_statistics[key] = {"total": 0, "statistics": {}}
        policy_statistics = GkSourcePolicy_statistics[key]

        type: str = obj.type
        quality: str = obj.quality

        statistics = policy_statistics["statistics"]
        if type not in statistics:
            statistics[type] = {}
        type_stats = statistics[type]

        if quality not in type_stats:
            type_stats[quality] = 0
        type_stats[quality] += 1

        policy_statistics["total"] = policy_statistics["total"] + 1

    def build_incomplete_GkSourcePolicy(incomplete, GkSource_parents):
        GkSource_lookup = [
            {
                "shard_key": {"k": k_exit},
                "payload": [
                    {
                        "model": model_proxy,
                        "z_response": z_response,
                        "z_sample": None,
                        # keyed on its parent set, as the GkSource stage keys it (prompt 09b)
                        "parents": GkSource_parents[
                            (k_exit.store_id, z_response.store_id)
                        ],
                        "tags": [
                            GkProductionTag,
                            RunLabelTag,
                            SourceGridConstructionTag,
                            SourceZGridSizeTag,
                            ResponseZGridSizeTag,
                            LargestSourceZTag,
                            SmallestSourceZTag,
                            ResponseSparsenessZTag,
                        ],
                    }
                    for z_response in incomplete[k_exit.store_id]
                ],
            }
            for k_exit in response_k_exit_times
        ]

        GkSource_lookup_queue = RayWorkPool(
            pool,
            GkSource_lookup,
            task_builder=lambda x: pool.object_get_vectorized(
                "GkSource", x["shard_key"], payload_data=x["payload"]
            ),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,  # may need to tweak relative to number of shards
            process_batch_size=20,
        )
        GkSource_lookup_queue.run()
        GkSource_proxies = [
            [GkSourceProxy(obj) for obj in lookup_data]
            for k_exit, lookup_data in zip(
                response_k_exit_times, GkSource_lookup_queue.results
            )
        ]

        query_batch = [
            {
                # note we don't specify the k mode as part of the main payload
                # instead we specify it separately to object_read_batch()
                "shard_key": {"k": k_exit},
                "payload": [
                    {
                        "source": source_proxy,
                        "policy": GkSource_policy_1pt5,
                        "k": k_exit,
                    }
                    for z_response, source_proxy in zip(
                        incomplete[k_exit.store_id], proxy_data
                    )
                ],
            }
            for k_exit, proxy_data in zip(response_k_exit_times, GkSource_proxies)
        ]

        def dump_Gk_handler(missing_Gk: List[GkSource]):
            for Gk in missing_Gk:
                dump_incomplete_GkSourcePolicy.remote(Gk)

        query_queue = RayWorkPool(
            pool,
            query_batch,
            task_builder=lambda x: pool.object_get_vectorized(
                "GkSourcePolicyData", x["shard_key"], payload_data=x["payload"]
            ),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            post_handler=dump_Gk_handler,
            label_builder=None,
            title=None,
            store_results=False,
            create_batch_size=20,
            process_batch_size=20,
        )
        query_queue.run()

    def build_GkSourcePolicy_batch(batch: List[redshift]):
        # grouper may fill with None values, so we need to strip those out
        batch = [x for x in batch if x is not None]

        # a GkSource is found by the Gk rows it is assembled from, resolved as the GkSource stage
        # resolves them (prompts/datastore-integrity, prompt 09b; the user's decision,
        # 2026-09-30). Read once here, for this lookup and the two below
        GkSource_parents = resolve_GkSource_parents(
            [(k_exit, batch) for k_exit in response_k_exit_times]
        )

        GkSource_lookup = [
            {
                "shard_key": {"k": k_exit},
                "payload": [
                    {
                        "model": model_proxy,
                        "z_response": z_response,
                        "z_sample": None,
                        "parents": GkSource_parents[
                            (k_exit.store_id, z_response.store_id)
                        ],
                        "tags": [
                            GkProductionTag,
                            RunLabelTag,
                            SourceGridConstructionTag,
                            SourceZGridSizeTag,
                            ResponseZGridSizeTag,
                            LargestSourceZTag,
                            SmallestSourceZTag,
                            ResponseSparsenessZTag,
                        ],
                        "_do_not_populate": True,
                    }
                    for z_response in batch
                ],
            }
            for k_exit in response_k_exit_times
        ]

        GkSource_lookup_queue = RayWorkPool(
            pool,
            GkSource_lookup,
            task_builder=lambda x: pool.object_get_vectorized(
                "GkSource", x["shard_key"], payload_data=x["payload"]
            ),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,  # may need to tweak relative to number of shards
            process_batch_size=20,
        )
        GkSource_lookup_queue.run()
        GkSource_proxies = [
            [GkSourceProxy(obj) for obj in lookup_data]
            for k_exit, lookup_data in zip(
                response_k_exit_times, GkSource_lookup_queue.results
            )
        ]

        query_batch = [
            {
                "shard_key": {"k": k_exit},
                "payload": [
                    {
                        "source": source_proxy,
                        "policy": GkSource_policy_1pt5,
                        "k": k_exit,
                    }
                    for z_response, source_proxy in zip(batch, proxy_data)
                ],
            }
            for k_exit, proxy_data in zip(response_k_exit_times, GkSource_proxies)
        ]

        query_queue = RayWorkPool(
            pool,
            query_batch,
            task_builder=lambda x: pool.object_get_vectorized(
                "GkSourcePolicyData", x["shard_key"], payload_data=x["payload"]
            ),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,  # may need to tweak relative to number of shards
            process_batch_size=20,
        )
        query_queue.run()

        # apply the postprocess handler to any available objects, so that we can include them in our summary statistics
        # the work queue never sees these objects (they are never returned as ObjectRef instances from the task builder),
        # so this is our only chance to count them
        available = [
            obj
            for query_outcomes in query_queue.results
            for obj in query_outcomes
            if obj.available
        ]
        for obj in available:
            postprocess_GkSourcePolicy(obj)

        missing = {
            k_exit.store_id: [
                z_response
                for z_response, obj in zip(batch, query_outcomes)
                if not obj.available
            ]
            for k_exit, query_outcomes in zip(
                response_k_exit_times, query_queue.results
            )
        }

        incomplete = {
            k_exit.store_id: [
                z_response
                for obj, z_response in zip(query_outcomes, batch)
                if obj.available and obj.quality == "incomplete"
            ]
            for k_exit, query_outcomes in zip(
                response_k_exit_times, query_queue.results
            )
        }

        work_refs = build_missing_GkSourcePolicy(missing, GkSource_parents)
        if dump_incomplete:
            build_incomplete_GkSourcePolicy(incomplete, GkSource_parents)

        return work_refs

    def build_missing_GkSourcePolicy(missing, GkSource_parents):
        GkSource_lookup = [
            {
                "shard_key": {"k": k_exit},
                "payload": [
                    {
                        "model": model_proxy,
                        "z_response": z_response,
                        "z_sample": None,
                        # keyed on its parent set, as the GkSource stage keys it (prompt 09b)
                        "parents": GkSource_parents[
                            (k_exit.store_id, z_response.store_id)
                        ],
                        "tags": [
                            GkProductionTag,
                            RunLabelTag,
                            SourceGridConstructionTag,
                            SourceZGridSizeTag,
                            ResponseZGridSizeTag,
                            LargestSourceZTag,
                            SmallestSourceZTag,
                            ResponseSparsenessZTag,
                        ],
                    }
                    for z_response in missing[k_exit.store_id]
                ],
            }
            for k_exit in response_k_exit_times
        ]

        GkSource_lookup_queue = RayWorkPool(
            pool,
            GkSource_lookup,
            task_builder=lambda x: pool.object_get_vectorized(
                "GkSource", x["shard_key"], payload_data=x["payload"]
            ),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,  # may need to tweak relative to number of shards
            process_batch_size=20,
        )
        GkSource_lookup_queue.run()
        GkSource_proxies = [
            [GkSourceProxy(obj) for obj in lookup_data]
            for k_exit, lookup_data in zip(
                response_k_exit_times, GkSource_lookup_queue.results
            )
        ]

        work_refs = []

        for k_exit, proxy_data in zip(response_k_exit_times, GkSource_proxies):
            for z_response, source_proxy in zip(missing[k_exit.store_id], proxy_data):
                work_refs.append(
                    pool.object_get(
                        "GkSourcePolicyData",
                        source=source_proxy,
                        policy=GkSource_policy_1pt5,
                        k=k_exit,
                    )
                )

        return work_refs

    def compute_GkSourcePolicy_work(obj: GkSourcePolicyData):
        return obj.compute()

    def validate_GkSourcePolicy_work(obj: GkSourcePolicyData):
        if not obj.available:
            raise RuntimeError(
                "GkSourcePolicyData object passed for validation, but is not yet available"
            )

        if obj.quality == "incomplete":
            dump_incomplete_GkSourcePolicy.remote(obj)

    if args.Gk_source_queue:
        # For each wavenumber in the k-sample (here k_exit_times), and each value of z_response,
        # we need to build the Green's function for all possible values of z_source.
        # Even with 10 wavenumbers and 2,000 z-samples points, that is 20,000 items.
        # With 500 wavenumbers and 2,000 z-samples, it is 1 million items.
        # To process these efficiently, we break the queue up into batches, and try to
        # run a sub-queue that queries that needed data in parallel.

        GkSource_work_batches = list(
            grouper(z_response_sample, n=20, incomplete="fill")
        )

        # need to prune compute/store/validate tasks from the system very rapidly in order to prevent memory-consuming payloads
        # for a number of compute workloads from piling up.
        GkSource_queue = RayWorkPool(
            pool,
            GkSource_work_batches,
            task_builder=build_GkSource_batch,
            compute_handler=compute_GkSource_work,
            validation_handler=validate_GkSource_work,
            post_handler=None,
            label_builder=build_GkSource_work_label,
            title="CALCULATE GREENS FUNCTIONS FOR SOURCE REDSHIFT",
            store_results=False,
            create_batch_size=1,  # we have batched the work queue into chunks ourselves, so don't process too many of these chunks at once
            notify_batch_size=2000,
            max_task_queue=100,
            process_batch_size=50,
            notify_min_time_interval=MIN_NOTIFY_INTERVAL,
        )
        GkSource_queue.run()

        GkSourcePolicy_queue = RayWorkPool(
            pool,
            GkSource_work_batches,
            task_builder=build_GkSourcePolicy_batch,
            compute_handler=compute_GkSourcePolicy_work,
            validation_handler=None,
            post_handler=postprocess_GkSourcePolicy,
            label_builder=None,
            title="APPLY GKSOURCE POLICIES",
            store_results=False,
            create_batch_size=1,
            notify_batch_size=2000,
            max_task_queue=100,
            process_batch_size=50,
            notify_min_time_interval=MIN_NOTIFY_INTERVAL,
        )
        GkSourcePolicy_queue.run()

        print("\n** GkSourcePolicyData SUMMARY STATISTICS")
        for policy_id, policy_data in GkSourcePolicy_statistics.items():
            policy_total = policy_data["total"]
            print(f"\n     * Policy: {policy_id}")
            print(f"        Total instances: {policy_data['total']}")
            for Gk_type, type_stats in policy_data["statistics"].items():
                type_total = sum(type_stats.values())
                print(
                    f"\n        >> {Gk_type}: {type_total} instances = {type_total / policy_total:.2%}"
                )
                for quality, quality_total in type_stats.items():
                    print(
                        f"           {quality}: {quality_total} instances = {quality_total / type_total:.2%} of this type, {quality_total / policy_total:.2%} of total"
                    )
    # STEP 8
    # PERFORM CALCULATION OF SOURCE INTEGRALS
    # strip off a number of z-sample values so that we do not need to begin the source integration right at the upper limit, where we cannot construct a spline
    if len(z_source_sample) < 11:
        raise RuntimeError(
            "z_source_sample is too small. At least O(10) sample points (but most likely very many more) are required to effectively construct the source integral."
        )
    z_source_integral_max_z = z_source_sample[10]
    z_source_integral_response_sample = z_response_sample.truncate(
        z_source_integral_max_z, keep="lower-strict"
    )

    def resolve_QuadSourceIntegral_parents(batch, GkSource_parents):
        """
        The six stored rows each QuadSourceIntegral work item of ``batch`` would be computed from,
        by serial (prompts/datastore-integrity, prompt 09c): its QuadSource, its
        GkSourcePolicyData, and the TkNumericIntegration and TkWKBIntegration rows for q and r.
        ``batch`` is a list of ``(z_response, k, q, r)``; ``GkSource_parents`` is what
        resolve_GkSource_parents returned for every ``(k, z_response)`` of it.

        The result maps ``(z_response.store_id, k.store_id, q.store_id, r.store_id)`` to the six
        serials, named as QuadSourceIntegral's build() payload names them, or to None when any of
        the six is not in the store. Nothing can then be stored keyed on them, so the item is
        missing without an existence query, and the stage's own lookups of its parents report the
        absent row as they always have.

        Every lookup is serial-only (``_do_not_populate``), and each upstream row is found by its
        own parents, as the stage's full lookup of the same row is (the user's decision,
        2026-09-30): each mode's TkNumericIntegration by its tolerances and tags; its
        TkWKBIntegration by that numeric row (prompt 07); the QuadSource by the two numeric rows
        (prompt 09a); the GkSource by its parent set (prompt 09b); and the GkSourcePolicyData by
        that GkSource.
        """
        if len(batch) == 0:
            return {}

        # the modes, the (q, r) pairs and the (k, z_response) pairs of the batch, each once, in
        # the order they first appear, binned by the shard key of the class looked up
        modes = {}
        sources = {}
        responses = {}
        for z_response, k, q, r in batch:
            modes.setdefault(q.store_id, q)
            modes.setdefault(r.store_id, r)
            sources.setdefault(q.store_id, {}).setdefault(r.store_id, (q, r))
            responses.setdefault(k.store_id, {}).setdefault(
                z_response.store_id, (k, z_response)
            )
        modes = list(modes.values())

        Tk_numeric_serial_batch = [
            {
                "model": model_proxy,
                "z_sample": None,
                "k": k_exit,
                "z_init": None,
                "atol": Tk_numeric_atol,
                "rtol": Tk_numeric_rtol,
                "tags": [
                    TkProductionTag,
                    RunLabelTag,
                    SourceGridConstructionTag,
                    SourceZGridSizeTag,
                    OutsideHorizonEfoldsTag,
                    LargestSourceZTag,
                    SmallestSourceZTag,
                ],
                "_do_not_populate": True,
            }
            for k_exit in modes
        ]
        Tk_numeric_serial_queue = RayWorkPool(
            pool,
            Tk_numeric_serial_batch,
            task_builder=lambda x: pool.object_get("TkNumericIntegration", **x),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,
            process_batch_size=20,
        )
        Tk_numeric_serial_queue.run()
        Tk_numeric_serials = {
            k_exit.store_id: obj.store_id if obj.available else None
            for k_exit, obj in zip(modes, Tk_numeric_serial_queue.results)
        }

        # a TkWKBIntegration is keyed on the TkNumericIntegration it starts from (prompt 07), so
        # a mode with no numeric row has none that can be found
        WKB_modes = [
            k_exit
            for k_exit in modes
            if Tk_numeric_serials[k_exit.store_id] is not None
        ]
        Tk_WKB_serial_batch = [
            {
                "solver_labels": [],
                "model": model_proxy,
                "z_sample": None,
                "k": k_exit,
                "numeric_serial": Tk_numeric_serials[k_exit.store_id],
                "tags": [
                    TkProductionTag,
                    RunLabelTag,
                    SourceGridConstructionTag,
                    SourceZGridSizeTag,
                    OutsideHorizonEfoldsTag,
                    LargestSourceZTag,
                    SmallestSourceZTag,
                ],
                "_do_not_populate": True,
            }
            for k_exit in WKB_modes
        ]
        Tk_WKB_serial_queue = RayWorkPool(
            pool,
            Tk_WKB_serial_batch,
            task_builder=lambda x: pool.object_get("TkWKBIntegration", **x),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,
            process_batch_size=20,
        )
        Tk_WKB_serial_queue.run()
        Tk_WKB_serials = {k_exit.store_id: None for k_exit in modes}
        Tk_WKB_serials.update(
            {
                k_exit.store_id: obj.store_id if obj.available else None
                for k_exit, obj in zip(WKB_modes, Tk_WKB_serial_queue.results)
            }
        )

        # a QuadSource is keyed on its two TkNumericIntegrations (prompt 09a), so a pair with a
        # mode that has none has no source that can be found
        source_pairs = [
            [
                (q, r)
                for q, r in by_r.values()
                if Tk_numeric_serials[q.store_id] is not None
                and Tk_numeric_serials[r.store_id] is not None
            ]
            for by_r in sources.values()
        ]
        source_pairs = [pairs for pairs in source_pairs if len(pairs) > 0]
        QuadSource_serial_batch = [
            {
                "shard_key": {"q": pairs[0][0]},
                "payload": [
                    {
                        "model": model_proxy,
                        "z_sample": None,
                        "r": r,
                        "Tq_serial": Tk_numeric_serials[q.store_id],
                        "Tr_serial": Tk_numeric_serials[r.store_id],
                        "tags": [
                            TkProductionTag,
                            RunLabelTag,
                            SourceGridConstructionTag,
                            SourceZGridSizeTag,
                            OutsideHorizonEfoldsTag,
                            LargestSourceZTag,
                            SmallestSourceZTag,
                        ],
                        "_do_not_populate": True,
                    }
                    for q, r in pairs
                ],
            }
            for pairs in source_pairs
        ]
        QuadSource_serial_queue = RayWorkPool(
            pool,
            QuadSource_serial_batch,
            task_builder=lambda x: pool.object_get_vectorized(
                "QuadSource", x["shard_key"], payload_data=x["payload"]
            ),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,
            process_batch_size=20,
        )
        QuadSource_serial_queue.run()
        QuadSource_serials = {
            (q.store_id, r.store_id): obj.store_id if obj.available else None
            for pairs, outcomes in zip(source_pairs, QuadSource_serial_queue.results)
            for (q, r), obj in zip(pairs, outcomes)
        }

        # the GkSource, found by the parent set the caller resolved (prompt 09b), and then its
        # GkSourcePolicyData, which is keyed on that GkSource
        Gk_items = [list(by_z.values()) for by_z in responses.values()]
        GkSource_serial_batch = [
            {
                "shard_key": {"k": items[0][0]},
                "payload": [
                    {
                        "model": model_proxy,
                        "z_response": z_response,
                        "z_sample": None,
                        "parents": GkSource_parents[
                            (k_exit.store_id, z_response.store_id)
                        ],
                        "tags": [
                            GkProductionTag,
                            RunLabelTag,
                            SourceGridConstructionTag,
                            SourceZGridSizeTag,
                            ResponseZGridSizeTag,
                            LargestSourceZTag,
                            SmallestSourceZTag,
                            ResponseSparsenessZTag,
                        ],
                        "_do_not_populate": True,
                    }
                    for k_exit, z_response in items
                ],
            }
            for items in Gk_items
        ]
        GkSource_serial_queue = RayWorkPool(
            pool,
            GkSource_serial_batch,
            task_builder=lambda x: pool.object_get_vectorized(
                "GkSource", x["shard_key"], payload_data=x["payload"]
            ),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,
            process_batch_size=20,
        )
        GkSource_serial_queue.run()

        policy_items = [
            [
                ((k_exit, z_response), GkSourceProxy(obj))
                for (k_exit, z_response), obj in zip(items, outcomes)
                if obj.available
            ]
            for items, outcomes in zip(Gk_items, GkSource_serial_queue.results)
        ]
        policy_items = [items for items in policy_items if len(items) > 0]
        GkSourcePolicy_serial_batch = [
            {
                "shard_key": {"k": items[0][0][0]},
                "payload": [
                    {
                        "source": source_proxy,
                        "policy": GkSource_policy_1pt5,
                        "k": k_exit,
                    }
                    for (k_exit, z_response), source_proxy in items
                ],
            }
            for items in policy_items
        ]
        GkSourcePolicy_serial_queue = RayWorkPool(
            pool,
            GkSourcePolicy_serial_batch,
            task_builder=lambda x: pool.object_get_vectorized(
                "GkSourcePolicyData", x["shard_key"], payload_data=x["payload"]
            ),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,
            process_batch_size=20,
        )
        GkSourcePolicy_serial_queue.run()
        GkSourcePolicy_serials = {
            (k_exit.store_id, z_response.store_id): (
                obj.store_id if obj.available else None
            )
            for items, outcomes in zip(
                policy_items, GkSourcePolicy_serial_queue.results
            )
            for ((k_exit, z_response), _), obj in zip(items, outcomes)
        }

        parents = {}
        for z_response, k, q, r in batch:
            serials = {
                "source_serial": QuadSource_serials.get((q.store_id, r.store_id)),
                "data_serial": GkSourcePolicy_serials.get(
                    (k.store_id, z_response.store_id)
                ),
                "Tq_numeric_serial": Tk_numeric_serials[q.store_id],
                "Tq_WKB_serial": Tk_WKB_serials[q.store_id],
                "Tr_numeric_serial": Tk_numeric_serials[r.store_id],
                "Tr_WKB_serial": Tk_WKB_serials[r.store_id],
            }
            parents[(z_response.store_id, k.store_id, q.store_id, r.store_id)] = (
                serials
                if all(serial is not None for serial in serials.values())
                else None
            )
        return parents

    def build_QuadSourceIntegral_batch(batch):
        # grouper may fill with None values, so we need to strip those out
        batch = [x for x in batch if x is not None]

        # batch is a list of (z_response, k, q, r) pairs to be queried, and work scheduled to produce them if they are missing

        # to allow vectorized object_gets to the datastore, we need to bin these labels by shards. Then we can pull all (z, q, r)
        # combinations together from the same shard
        binned_batch = {}
        for z_response, k, q, r in batch:
            if k not in binned_batch:
                binned_batch[k] = []
            binned_batch[k].append((z_response, q, r))

        # freeze k labels in a defined order, so we are guaranteed to know what order they come back in
        k_keys = list(binned_batch.keys())

        # a QuadSourceIntegral is keyed on the six stored rows it is computed from
        # (prompts/datastore-integrity, prompt 09c), so they are resolved, serial-only, for every
        # work item before the existence query asks for the integral by them. The GkSource is
        # found by the Gk rows it is assembled from, resolved as the GkSource stage resolves them
        # (prompt 09b; the user's decision, 2026-09-30): the set is resolved once here, for every
        # (k, z_response) of the batch, and the full GkSource lookup below uses it too
        GkSource_parents = resolve_GkSource_parents(
            [
                (k, list(set(z_response for z_response, q, r in binned_batch[k])))
                for k in k_keys
            ]
        )
        QuadSourceIntegral_parents = resolve_QuadSourceIntegral_parents(
            batch, GkSource_parents
        )

        # find which instances are missing from the datastore. An item whose six parents are not
        # all in the store has no row keyed on them, so it is missing without a query
        queried = {
            k: [
                (z_response, q, r)
                for z_response, q, r in binned_batch[k]
                if QuadSourceIntegral_parents[
                    (z_response.store_id, k.store_id, q.store_id, r.store_id)
                ]
                is not None
            ]
            for k in k_keys
        }

        query_batch = [
            {
                "shard_key": {"k": k},
                "payload": [
                    {
                        "model": model_proxy,
                        "policy": GkSource_policy_1pt5,
                        "quad_policy": QuadSource_policy_1pt5,
                        "q": q,
                        "r": r,
                        "z_response": z_response,
                        "z_source_max": z_source_integral_max_z,
                        "atol": quad_atol,
                        "rtol": quad_rtol,
                        **QuadSourceIntegral_parents[
                            (z_response.store_id, k.store_id, q.store_id, r.store_id)
                        ],
                        "tags": [
                            GkProductionTag,
                            TkProductionTag,
                            RunLabelTag,
                            SourceGridConstructionTag,
                            SourceZGridSizeTag,
                            ResponseZGridSizeTag,
                            LargestSourceZTag,
                            SmallestSourceZTag,
                            ResponseSparsenessZTag,
                        ],
                    }
                    for z_response, q, r in queried[k]
                ],
            }
            for k in k_keys
        ]

        query_queue = RayWorkPool(
            pool,
            query_batch,
            task_builder=lambda x: pool.object_get_vectorized(
                "QuadSourceIntegral", x["shard_key"], payload_data=x["payload"]
            ),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,
            process_batch_size=20,
        )
        query_queue.run()

        # for each (z_response, k, q, r) combination, we need to pull the associated Gk and QuadSource instances.
        # These are needed to assemble the quadratic source integral.

        # we try to do this in a vectorized way, based on the existing binning.
        # however, some of the GkSource and QuadSource instances will be duplicates.
        # There is no point repeatedly pulling multiple copies of them.
        # Instead we should pull just one copy, which we place in the object store.

        # Note we have to covert everything we will iterate over into a list, so that it has
        # a stable iteration order. An item is missing if its existence query found nothing, or if
        # it had none because its parents are not all in the store
        found_labels = {
            (z_response.store_id, k.store_id, q.store_id, r.store_id)
            for k, query_outcomes in zip(k_keys, query_queue.results)
            for obj, (z_response, q, r) in zip(query_outcomes, queried[k])
            if obj.available
        }
        missing_labels = [
            (z_response, k, q, r)
            for k in k_keys
            for z_response, q, r in binned_batch[k]
            if (z_response.store_id, k.store_id, q.store_id, r.store_id)
            not in found_labels
        ]

        # if no work to do, bail out now
        if len(missing_labels) == 0:
            return []

        missing_Gk = {
            k: list(
                set(
                    z_response
                    for z_response, missing_k, q, r in missing_labels
                    if missing_k == k
                )
            )
            for k in k_keys
        }
        missing_source_a = [(q, r) for z_response, k, q, r in missing_labels]
        missing_source_b = {}
        for q, r in missing_source_a:
            if q not in missing_source_b:
                missing_source_b[q] = set()
            missing_source_b[q].add(r)
        missing_source = {q: list(data) for q, data in missing_source_b.items()}
        q_keys = list(missing_source.keys())

        # the GkSource is found by the Gk rows it is assembled from (prompts/datastore-integrity,
        # prompt 09b; the user's decision, 2026-09-30): the set resolved above, for every item of
        # the batch, before the existence query

        GkSource_lookup_batch = [
            {
                "shard_key": {"k": k},
                "payload": [
                    {
                        "model": model_proxy,
                        "z_response": z_response,
                        "z_sample": None,  # need to specify, but not queried against; we pick up whatever z_source sample is stored
                        "parents": GkSource_parents[(k.store_id, z_response.store_id)],
                        "tags": [
                            GkProductionTag,
                            RunLabelTag,
                            SourceGridConstructionTag,
                            SourceZGridSizeTag,
                            ResponseZGridSizeTag,
                            LargestSourceZTag,
                            SmallestSourceZTag,
                            ResponseSparsenessZTag,
                        ],
                    }
                    for z_response in missing_Gk[k]
                ],
            }
            for k in k_keys
        ]

        GkSource_lookup_queue = RayWorkPool(
            pool,
            GkSource_lookup_batch,
            task_builder=lambda x: pool.object_get_vectorized(
                "GkSource", x["shard_key"], payload_data=x["payload"]
            ),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            # post_handler=lambda objlist: [
            #     ray.put(obj) for obj in objlist
            # ],  # replace list with Ray ObjectRefs to object store version
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,
            process_batch_size=20,
        )
        GkSource_lookup_queue.run()
        GkSource_proxies = [
            [GkSourceProxy(obj) for obj in lookup_data]
            for k_exit, lookup_data in zip(k_keys, GkSource_lookup_queue.results)
        ]

        GkSourcePolicy_lookup_batch = [
            {
                "shard_key": {"k": k_exit},
                "payload": [
                    {
                        "source": source_proxy,
                        "policy": GkSource_policy_1pt5,
                        "k": k_exit,
                    }
                    for z_response, source_proxy in zip(missing_Gk[k_exit], proxy_data)
                ],
            }
            for k_exit, proxy_data in zip(k_keys, GkSource_proxies)
        ]

        GkSourcePolicy_lookup_queue = RayWorkPool(
            pool,
            GkSourcePolicy_lookup_batch,
            task_builder=lambda x: pool.object_get_vectorized(
                "GkSourcePolicyData", x["shard_key"], payload_data=x["payload"]
            ),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,
            process_batch_size=20,
        )
        GkSourcePolicy_lookup_queue.run()

        # the source integral also needs the numeric and Liouville-Green (WKB) representations of
        # the transfer functions for q and r. Since prompt 08 of prompts/source-remediation the
        # part of the integration range below a transfer function's hand-over is assembled from
        # ComputeTargets.TkSourceFunctions, because the QuadSource spline now covers only the
        # region where both T_q and T_r are still numeric (audit 2026-09 A2, A4).
        #
        # The set of distinct wavenumbers involved is at most the 50-element source k-grid, so we
        # look each one up once here and share it between all the work items that need it.
        # (as elsewhere in this function, the set is frozen into a list so that we know the order
        # the lookup results come back in)
        missing_Tk_set = set(q for z_response, k, q, r in missing_labels)
        missing_Tk_set.update(r for z_response, k, q, r in missing_labels)
        missing_Tk = list(missing_Tk_set)

        # note these lookups deliberately do *not* set "_do_not_populate": TkSourceFunctions reads
        # the stored sample values of both objects (T, dT/dz for the numeric region;
        # theta_div_2pi, theta_mod_2pi, friction for the WKB region), and the .values property
        # raises if the object was deserialized without them
        # (TkNumericIntegration.py:290-298, TkWKBIntegration.py:317-325).
        Tk_numeric_lookup_batch = [
            {
                "model": model_proxy,
                "z_sample": None,
                "k": k_exit,
                "z_init": None,
                # TkNumericIntegration's own pair (prompt 12 of prompts/GkTk-remedial and
                # prompt 05a of prompts/tolerance-convergence); it is part of the datastore key,
                # so the work item and every lookup have to agree on it
                "atol": Tk_numeric_atol,
                "rtol": Tk_numeric_rtol,
                "tags": [
                    TkProductionTag,
                    RunLabelTag,
                    SourceGridConstructionTag,
                    SourceZGridSizeTag,
                    OutsideHorizonEfoldsTag,
                    LargestSourceZTag,
                    SmallestSourceZTag,
                ],
            }
            for k_exit in missing_Tk
        ]

        Tk_numeric_lookup_queue = RayWorkPool(
            pool,
            Tk_numeric_lookup_batch,
            task_builder=lambda x: pool.object_get("TkNumericIntegration", **x),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,
            process_batch_size=20,
        )
        Tk_numeric_lookup_queue.run()

        # a TkWKBIntegration is keyed on the TkNumericIntegration it starts from
        # (prompts/datastore-integrity, prompt 07), so the WKB lookup below names the numeric row
        # just looked up -- the one build_QuadSourceIntegral_payload consumes beside it. A mode
        # without a numeric row has no WKB row that can be keyed, so the stage stops here rather
        # than later, in build_QuadSourceIntegral_payload. The QuadSource lookup that follows is
        # keyed on the same rows (prompt 09a), and so needs them before it
        Tk_numeric_unavailable = [
            k_exit
            for k_exit, obj in zip(missing_Tk, Tk_numeric_lookup_queue.results)
            if not obj.available
        ]
        if len(Tk_numeric_unavailable) > 0:
            for k_exit in Tk_numeric_unavailable:
                print(
                    f"!! MISSING DATA WARNING ({datetime.now().replace(microsecond=0).isoformat()}) when building QuadSourceIntegral: TkNumericIntegration for k={k_exit.k.k_inv_Mpc:.5g}/Mpc, so no TkWKBIntegration can be looked up for it"
                )
            raise RuntimeError(
                f"QuadSourceIntegral builder: {len(Tk_numeric_unavailable)} transfer-function mode(s) have no TkNumericIntegration, so their TkWKBIntegration cannot be looked up"
            )

        # a QuadSource is keyed on the TkNumericIntegrations for q and r it is computed from
        # (prompts/datastore-integrity, prompt 09a), and this stage finds it by them, not by its
        # physical labels alone (the user's decision of 2026-09-30): a resume after a change
        # upstream, under the same tags, then finds no source rather than the stale one
        Tk_numeric_serials = {
            k_exit.store_id: obj.store_id
            for k_exit, obj in zip(missing_Tk, Tk_numeric_lookup_queue.results)
        }

        QuadSource_lookup_batch = [
            {
                "shard_key": {"q": q},
                "payload": [
                    {
                        "model": model_proxy,
                        "z_sample": None,
                        "r": r,
                        "Tq_serial": Tk_numeric_serials[q.store_id],
                        "Tr_serial": Tk_numeric_serials[r.store_id],
                        "tags": [
                            TkProductionTag,
                            RunLabelTag,
                            SourceGridConstructionTag,
                            SourceZGridSizeTag,
                            OutsideHorizonEfoldsTag,
                            LargestSourceZTag,
                            SmallestSourceZTag,
                        ],
                    }
                    for r in missing_source_b[q]
                ],
            }
            for q in q_keys
        ]

        QuadSource_lookup_queue = RayWorkPool(
            pool,
            QuadSource_lookup_batch,
            task_builder=lambda x: pool.object_get_vectorized(
                "QuadSource", x["shard_key"], payload_data=x["payload"]
            ),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,
            process_batch_size=20,
        )
        QuadSource_lookup_queue.run()

        Tk_WKB_lookup_batch = [
            {
                "solver_labels": [],
                "model": model_proxy,
                "z_sample": None,
                "k": k_exit,
                "numeric_serial": Tk_numeric.store_id,
                "tags": [
                    TkProductionTag,
                    RunLabelTag,
                    SourceGridConstructionTag,
                    SourceZGridSizeTag,
                    OutsideHorizonEfoldsTag,
                    LargestSourceZTag,
                    SmallestSourceZTag,
                ],
            }
            for k_exit, Tk_numeric in zip(missing_Tk, Tk_numeric_lookup_queue.results)
        ]

        Tk_WKB_lookup_queue = RayWorkPool(
            pool,
            Tk_WKB_lookup_batch,
            task_builder=lambda x: pool.object_get("TkWKBIntegration", **x),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,
            process_batch_size=20,
        )
        Tk_WKB_lookup_queue.run()

        # process these retrieved items into simple look-up tables
        Gk_cache = {
            (k.store_id, z_response.store_id): obj
            for k, query_outcomes in zip(k_keys, GkSourcePolicy_lookup_queue.results)
            for z_response, obj in zip(missing_Gk[k], query_outcomes)
        }
        source_cache = {
            (q.store_id, r.store_id): obj
            for q, query_outcomes in zip(q_keys, QuadSource_lookup_queue.results)
            for r, obj in zip(missing_source[q], query_outcomes)
        }
        Tk_numeric_cache = {
            k_exit.store_id: obj
            for k_exit, obj in zip(missing_Tk, Tk_numeric_lookup_queue.results)
        }
        Tk_WKB_cache = {
            k_exit.store_id: obj
            for k_exit, obj in zip(missing_Tk, Tk_WKB_lookup_queue.results)
        }

        work_refs = []

        for z_response, k, q, r in missing_labels:
            z_response: redshift
            k: wavenumber_exit_time
            q: wavenumber_exit_time
            r: wavenumber_exit_time

            # TODO: would be preferable to pack Gk and source into the object store and pass around an ObjectRef for them.
            #  Then we would not have to repeatedly seralize them when shipping out payloads for computation.
            #  However, the QuadSourceIntegral object has to inspect each Gk and source, so this isn't completely trivial.
            #  Maybe we need to retain a double cache.
            #  (The four transfer-function objects now in the payload are shared between many more
            #  work items than Gk or the source are, so they would benefit most from this.)
            compute_payload = build_QuadSourceIntegral_payload(
                z_response,
                k,
                q,
                r,
                Gk_cache,
                source_cache,
                Tk_numeric_cache,
                Tk_WKB_cache,
                b_value,
                Bessel_0pt5_proxy,
                Bessel_2pt5_proxy,
            )

            # the object to be computed is keyed on the six parents its existence query named
            # (prompt 09c); compute() asserts that the rows in compute_payload are these. An item
            # with a parent missing has already stopped the stage, in the call above
            parents = QuadSourceIntegral_parents[
                (z_response.store_id, k.store_id, q.store_id, r.store_id)
            ]
            if parents is None:
                raise RuntimeError(
                    f"QuadSourceIntegral builder: the parents of the work item k={k.k.k_inv_Mpc:.5g}/Mpc, q={q.k.k_inv_Mpc:.5g}/Mpc, r={r.k.k_inv_Mpc:.5g}/Mpc, z_response={z_response.z:.5g} were not all found before its existence query, but were found after it"
                )

            work_refs.append(
                {
                    "ref": pool.object_get(
                        "QuadSourceIntegral",
                        model=model_proxy,
                        policy=GkSource_policy_1pt5,
                        quad_policy=QuadSource_policy_1pt5,
                        k=k,
                        q=q,
                        r=r,
                        z_response=z_response,
                        z_source_max=z_source_integral_max_z,
                        atol=quad_atol,
                        rtol=quad_rtol,
                        tags=[
                            TkProductionTag,
                            GkProductionTag,
                            RunLabelTag,
                            SourceGridConstructionTag,
                            SourceZGridSizeTag,
                            ResponseZGridSizeTag,
                            LargestSourceZTag,
                            SmallestSourceZTag,
                            ResponseSparsenessZTag,
                        ],
                        **parents,
                    ),
                    "compute_payload": compute_payload,
                }
            )

        return work_refs

    def build_QuadSourceIntegral_label(qsi: QuadSourceIntegral):
        return f"{args.job_name}-QuadSourceIntegral-k{qsi.k.k_inv_Mpc:.3g}-q{qsi.q.k_inv_Mpc:.3g}-r{qsi.r.k_inv_Mpc:.3g}-zresponse{qsi.z_response.z:.5g}-{datetime.now().replace(microsecond=0).isoformat()}"

    def compute_QuadSourceIntegral_work(
        qsi: QuadSourceIntegral, payload, label: Optional[str] = None
    ):
        return qsi.compute(payload=payload, label=label)

    if args.quad_source_integral_queue:
        qsi_work_items = source_integral_work_items(
            z_source_integral_response_sample,
            source_k_exit_times,
            response_k_exit_times,
            label="QuadSourceIntegral",
        )

        # chunk size may need tuning for the cluster in use.
        # GkSource objects with about 2k z-sample points occupy about 1 Mb.
        # If we end up submitting N jobs based on a work batch, this will require about (1 + 1) N Mb ~ 2 N Mb in storage,
        # assuming the QuadSource object needed is also about 1 Mb.
        # So we with 250 items we could lock up about 500 Mb or probably just a bit more to account for overheads.
        # On a small machine, this might need to be reduced.
        # On a larger machine, there could be efficiencies in making the chunk size bigger.
        qsi_work_batches = list(grouper(qsi_work_items, n=750, incomplete="fill"))

        QuadSourceIntegral_queue = RayWorkPool(
            pool,
            qsi_work_batches,
            task_builder=build_QuadSourceIntegral_batch,
            validation_handler=None,
            label_builder=build_QuadSourceIntegral_label,
            title="CALCULATE QUADRATIC SOURCE INTEGRALS",
            store_results=False,
            create_batch_size=1,  # we have batched the work queue into chunks ourselves, so don't process too many of these chunks at once!
            notify_batch_size=2000,
            notify_min_time_interval=MIN_NOTIFY_INTERVAL,
            max_task_queue=1000,  # don't allow too many tasks to build up, because the payload storage requirements could max out the object store
            process_batch_size=100,
        )
        QuadSourceIntegral_queue.run()

    # STEP 9
    # OPTIONALLY, CALCULATE THE SAME SOURCE INTEGRALS IN A UNIVERSE OF CONSTANT w, FOR COMPARISON
    # (ComputeTargets/ConstantWSourceIntegral.py). Nothing from the T, G or source stages is used
    def build_ConstantWSourceIntegral_batch(batch):
        # grouper may fill with None values, so we need to strip those out
        batch = [x for x in batch if x is not None]

        # bin by k, which is the shard key, so that each existence query goes to one shard. The
        # object is keyed on wavenumbers, not on exit times
        binned_batch = {}
        for z_response, k, q, r in batch:
            binned_batch.setdefault(k.k, []).append((z_response, q.k, r.k))

        # freeze k labels in a defined order, so we are guaranteed to know what order they come back in
        k_keys = list(binned_batch.keys())

        query_batch = [
            {
                "shard_key": {"k": k},
                "payload": [
                    {
                        "model": model_proxy,
                        "b": b_value,
                        "q": q,
                        "r": r,
                        "z_response": z_response,
                        "z_source_max": z_source_integral_max_z,
                        "atol": quad_atol,
                        "rtol": quad_rtol,
                        "tags": [RunLabelTag],
                    }
                    for z_response, q, r in binned_batch[k]
                ],
            }
            for k in k_keys
        ]

        query_queue = RayWorkPool(
            pool,
            query_batch,
            task_builder=lambda x: pool.object_get_vectorized(
                "ConstantWSourceIntegral", x["shard_key"], payload_data=x["payload"]
            ),
            available_handler=None,
            compute_handler=None,
            store_handler=None,
            persist_handler=None,
            validation_handler=None,
            label_builder=None,
            title=None,
            store_results=True,
            create_batch_size=20,
            process_batch_size=20,
        )
        query_queue.run()

        return [
            {
                "ref": pool.object_get(
                    "ConstantWSourceIntegral",
                    model=model_proxy,
                    b=b_value,
                    k=k,
                    q=q,
                    r=r,
                    z_response=z_response,
                    z_source_max=z_source_integral_max_z,
                    atol=quad_atol,
                    rtol=quad_rtol,
                    tags=[RunLabelTag],
                ),
                "compute_payload": {
                    "b": b_value,
                    "Bessel_0pt5": Bessel_0pt5_proxy,
                    "Bessel_2pt5": Bessel_2pt5_proxy,
                },
            }
            for k, query_outcomes in zip(k_keys, query_queue.results)
            for obj, (z_response, q, r) in zip(query_outcomes, binned_batch[k])
            if not obj.available
        ]

    def build_ConstantWSourceIntegral_label(cwi: ConstantWSourceIntegral):
        return f"{args.job_name}-ConstantWSourceIntegral-b{cwi.b:.3g}-k{cwi.k.k_inv_Mpc:.3g}-q{cwi.q.k_inv_Mpc:.3g}-r{cwi.r.k_inv_Mpc:.3g}-zresponse{cwi.z_response.z:.5g}-{datetime.now().replace(microsecond=0).isoformat()}"

    if args.constant_w_integral_queue:
        cwi_work_items = source_integral_work_items(
            z_source_integral_response_sample,
            source_k_exit_times,
            response_k_exit_times,
            label="ConstantWSourceIntegral",
        )
        cwi_work_batches = list(grouper(cwi_work_items, n=750, incomplete="fill"))

        ConstantWSourceIntegral_queue = RayWorkPool(
            pool,
            cwi_work_batches,
            task_builder=build_ConstantWSourceIntegral_batch,
            validation_handler=None,
            label_builder=build_ConstantWSourceIntegral_label,
            title="CALCULATE CONSTANT-w SOURCE INTEGRALS",
            store_results=False,
            create_batch_size=1,  # the work queue is already batched into chunks
            notify_batch_size=2000,
            notify_min_time_interval=MIN_NOTIFY_INTERVAL,
            max_task_queue=1000,
            process_batch_size=100,
        )
        ConstantWSourceIntegral_queue.run()


# construct a ShardedPool to orchestrate database access
with ShardedPool(
    version_label=VERSION_LABEL,
    db_name=args.database,
    ShardKeyType=shard_key_type,
    ShardKeyStoreIdGetter=shard_key_wavenumber_store_id,
    replicated_tables=replicated_tables,
    sharded_tables=sharded_tables,
    timeout=args.db_timeout,
    shards=args.shards,
    profile_agent=profile_agent,
    job_name=args.job_name,
    prune_unvalidated=args.prune_unvalidated,
    drop_tables=drop_tables,
    read_table_config=read_table_config,
    factories=factories,
    serial_batch_sizes=serial_batch_sizes,
) as pool:

    # set up LambdaCDM object representing a basic Planck2018 cosmology in Mpc units

    zend = args.zend
    source_samples_per_log10z = args.source_samples_log10z
    response_sparseness = args.response_sparseness
    run_label = args.run_label

    units = Mpc_units()

    ## UTILITY FUNCTIONS

    def convert_to_wavenumbers(
        k_sample_set: List[float], is_source: bool = False, is_response: bool = False
    ):
        return pool.object_get(
            "wavenumber",
            payload_data=[
                {
                    "k_inv_Mpc": k,
                    "units": units,
                    "is_source": is_source,
                    "is_response": is_response,
                }
                for k in k_sample_set
            ],
        )

    def convert_to_redshifts(
        z_sample_set, is_source: bool = False, is_response: bool = False
    ):
        return pool.object_get(
            "redshift",
            payload_data=[
                {"z": z, "is_source": is_source, "is_response": is_response}
                for z in z_sample_set
            ],
        )

    ## DATASTORE OBJECTS

    # build absolute and relative tolerances.
    #
    # There is no longer a shared pair. Prompt 05 of prompts/tolerance-convergence removed the
    # tolerance from the four object types that never used one -- BackgroundModel, both WKB
    # sectors and GkSource, whose knob is an integer Gauss order -- and prompt 05a gave each of
    # the four that do reach a solver a constant of its own, measured on its own terms
    # (config/defaults.py carries the measurement beside each value). One constant cannot be right
    # for a Green's function whose |G| ~ 1e10, a transfer function whose |T| ~ 1e-5 and a root
    # solve in u = log(1+z).
    #
    # Every tolerance here is part of its target's datastore key, so the work item and *every*
    # lookup of that target have to agree on it; a site left on another target's constant does not
    # raise, it simply fails to find the row and recomputes it at full cost. That is what
    # ComputeTargets/tests/test_main_plumbing.py guards.
    (
        hexit_atol,
        hexit_rtol,
        Gk_numeric_atol,
        Gk_numeric_rtol,
        Tk_numeric_atol,
        Tk_numeric_rtol,
        quad_atol,
        quad_rtol,
    ) = ray.get(
        [
            pool.object_get("tolerance", tol=DEFAULT_HEXIT_ABS_TOLERANCE),
            pool.object_get("tolerance", tol=DEFAULT_HEXIT_REL_TOLERANCE),
            pool.object_get("tolerance", tol=DEFAULT_GK_NUMERIC_ABS_TOLERANCE),
            pool.object_get("tolerance", tol=DEFAULT_GK_NUMERIC_REL_TOLERANCE),
            pool.object_get("tolerance", tol=DEFAULT_TK_NUMERIC_ABS_TOLERANCE),
            pool.object_get("tolerance", tol=DEFAULT_TK_NUMERIC_REL_TOLERANCE),
            pool.object_get("tolerance", tol=DEFAULT_QUADRATURE_ATOL),
            pool.object_get("tolerance", tol=DEFAULT_QUADRATURE_RTOL),
        ]
    )

    # build stepper labels; we have to query these up-front from the pool in order to be
    # certain that they get the same serial number in each database shard.
    # So we can no longer construct these on-the-fly in the integration classes, as used to be done
    (
        solve_ivp_RK45,
        solve_ivp_DOP852,
        solve_ivp_Radau,
        solve_ivp_BDF,
        solve_icp_LSODA,
        cumulative_GL_tau,
        exact_phase_solver,
    ) = ray.get(
        [
            pool.object_get("IntegrationSolver", label="solve_ivp+RK45", stepping=0),
            pool.object_get("IntegrationSolver", label="solve_ivp+DOP853", stepping=0),
            pool.object_get("IntegrationSolver", label="solve_ivp+Radau", stepping=0),
            pool.object_get("IntegrationSolver", label="solve_ivp+BDF", stepping=0),
            pool.object_get("IntegrationSolver", label="solve_ivp+LSODA", stepping=0),
            # the Gauss-Legendre cumulative table that BackgroundModel builds for the conformal
            # time (prompts/GkTk-remedial, prompt 03); "stepping" carries the Gauss order
            pool.object_get(
                "IntegrationSolver",
                label=BackgroundModel.TAU_SOLVER_LABEL_BASE,
                stepping=BackgroundModel.TAU_GAUSS_ORDER,
            ),
            # the exact non-oscillatory phase (ComputeTargets/exact_phase.py), since handover
            # prompt 23 in place of the residual table's label: GkWKBIntegration and
            # TkWKBIntegration record their phase (and T its friction) under it. "stepping" is
            # 0: the adapter's settings are each WKB object's key, not an integer
            # (ComputeTargets/exact_phase_solver.py)
            pool.object_get(
                "IntegrationSolver",
                label=GkWKBIntegration.PHASE_SOLVER_LABEL_BASE,
                stepping=GkWKBIntegration.PHASE_SOLVER_STEPPING,
            ),
        ]
    )
    solvers = {
        "solve_ivp+RK45-stepping0": solve_ivp_RK45,
        "solve_ivp+DOP853-stepping0": solve_ivp_DOP852,
        "solve_ivp+Radau-stepping0": solve_ivp_Radau,
        "solve_ivp+BDF-stepping0": solve_ivp_BDF,
        "solve_ivp+LSODA-stepping0": solve_icp_LSODA,
        BackgroundModel.TAU_SOLVER_LABEL: cumulative_GL_tau,
        GkWKBIntegration.PHASE_SOLVER_LABEL: exact_phase_solver,
    }

    # create GkSource policies that we will apply later
    GkSource_policy_1pt5, GkSource_policy_5pt0 = ray.get(
        [
            pool.object_get(
                "GkSourcePolicy",
                label='policy="maximize-WKB"-Levin-threshold="1.5"',
                Levin_threshold=1.5,
                numeric_policy="maximize-WKB",
            ),
            pool.object_get(
                "GkSourcePolicy",
                label='policy="maximize-WKB"-Levin-threshold="5.0"',
                Levin_threshold=5.0,
                numeric_policy="maximize-WKB",
            ),
        ]
    )

    # create QuadSource policies that we will apply later
    QuadSource_policy_1pt5, QuadSource_policy_5pt0 = ray.get(
        [
            # the parameters are config.defaults' constant, so that the extraction script names
            # the same row by the same values (prompts/datastore-integrity, prompt 08)
            pool.object_get("QuadSourcePolicy", **DEFAULT_QUADSOURCE_POLICY_1PT5),
            pool.object_get(
                "QuadSourcePolicy",
                label='policy="maximize-WKB"-Levin-threshold="5.0"',
                Levin_threshold=5.0,
                numeric_policy="maximize-WKB",
            ),
        ]
    )

    ## STEP 1
    ## BUILD SAMPLE OF K-WAVENUMBERS AND OBTAIN THEIR CORRESPONDING HORIZON EXIT TIMES

    print("\n** BUILD ARRAY OF WAVENUMBERS TO SAMPLE")

    # Build array of k-sample points covering the region of the primordial power spectrum that we want to include
    # in the one-loop integral. We will eventually evaluate the one-loop integral on a square grid
    # of source_k_array x source_k_array

    # For a spike of power to produce a solar-mass PBH, we want the peak to be around k = 1E6/Mpc.
    # For asteroid-mass PBHs that could be the dark matter, the peak should be even higher.
    # We choose a mesh of k-values around this point (with a longer tail to the IR)
    NUMBER_SOURCE_K_VALUES = 50
    source_k_array = ray.get(
        convert_to_wavenumbers(
            np.logspace(np.log10(1e5), np.log10(3e8), NUMBER_SOURCE_K_VALUES),
            is_source=True,
            # np.logspace(np.log10(1e3), np.log10(5e7), 10), is_source=True
        )
    )
    source_k_sample = wavenumber_array(k_array=source_k_array)

    # build array of k-sample points covering the region of the target power spectrum where we want to evaluate
    # the one-loop integral
    NUMBER_RESPONSE_K_VALUES = NUMBER_SOURCE_K_VALUES
    response_k_array = ray.get(
        convert_to_wavenumbers(
            np.logspace(np.log10(1e5), np.log10(3e8), NUMBER_RESPONSE_K_VALUES),
            is_response=True,
        )
    )
    response_k_sample = wavenumber_array(k_array=response_k_array)

    model_list = build_model_list(pool, units)
    for model_data in model_list:
        run_pipeline(
            model_data,
            source_k_sample,
            response_k_sample,
            solvers,
            GkSource_policy_1pt5,
            GkSource_policy_5pt0,
            QuadSource_policy_1pt5,
            QuadSource_policy_5pt0,
        )
