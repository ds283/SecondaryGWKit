import argparse
import sys
from datetime import datetime
from itertools import product
from math import fabs
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import pandas as pd
import ray
import seaborn as sns

from ComputeTargets import (
    GkWKBIntegration,
    BackgroundModel,
    GkNumericIntegration,
    GkNumericValue,
    GkWKBValue,
)
from ComputeTargets.BackgroundModel import ModelProxy
from CosmologyConcepts import (
    wavenumber,
    wavenumber_exit_time,
    redshift_array,
    redshift,
)
from CosmologyConcepts.wavenumber import (
    wavenumber_exit_time_array,
)
from datastorekit.SQL.ProfileAgent import ProfileAgent
from datastorekit.SQL.ShardedPool import ShardedPool
from MetadataConcepts import tolerance
from raypoolkit import RayWorkPool
from Units import Mpc_units
from config.defaults import (
    DEFAULT_GK_NUMERIC_ABS_TOLERANCE,
    DEFAULT_GK_NUMERIC_REL_TOLERANCE,
    DEFAULT_HEXIT_ABS_TOLERANCE,
    DEFAULT_HEXIT_REL_TOLERANCE,
)
from config.datastore import factories
from config.model_list import build_model_list
from config.ray_local import RAY_TEMP_DIR
from config.sharding import (
    replicated_tables,
    sharded_tables,
    shard_key_wavenumber_store_id,
    shard_key_type,
    read_table_config,
)
from extract_common import (
    add_models_argument,
    add_seed_argument,
    seeded_sampler,
    read_models,
    require_background,
    select_models,
    add_run_selection_argument,
    describe_background_generation,
    resolve_run_selection,
    add_zexit_lines,
    set_loglog_axes,
    add_simple_plot_labels,
    safe_fabs,
    sensible_log_points,
    LOOSE_DASHED,
)

DEFAULT_TIMEOUT = 60

parser = argparse.ArgumentParser()
parser.add_argument(
    "--database",
    default=None,
    help="read work items from the specified database cache, opened read-only",
)
parser.add_argument(
    "--db-timeout",
    default=DEFAULT_TIMEOUT,
    type=int,
    help="specify connection timeout for database layer",
)
parser.add_argument(
    "--profile-db",
    type=str,
    default=None,
    help="write profiling and performance data to the specified database",
)
parser.add_argument(
    "--ray-address",
    default="local",
    type=str,
    help=(
        "address of the Ray cluster to connect to. The default, 'local', starts a fresh Ray "
        "instance for this run and never attaches to one already running; pass 'auto' or "
        "host:port to attach"
    ),
)
parser.add_argument(
    "--output", default="GkWKB-out", type=str, help="specify folder for output files"
)
add_run_selection_argument(parser)
add_models_argument(parser)
add_seed_argument(parser)
args = parser.parse_args()

# every subsample this reader draws comes from one generator seeded by --seed
# (`[10-the-readers-draw-their-work-lists-unseeded]`)
sample = seeded_sampler(args.seed).sample

if args.database is None:
    parser.print_help()
    sys.exit()

# connect to Ray on the supplied address. The default, 'local', starts a fresh instance for this
# process and never attaches to one already running (handover prompt 05); 'auto' or host:port
# attaches
ray.init(
    address=args.ray_address,
    _temp_dir=RAY_TEMP_DIR if args.ray_address == "local" else None,
)

VERSION_LABEL = "2025.1.1"

# instantiate a Datastore actor: this runs on its own node, and acts as a broker between
# ourselves and the database.
# For performance reasons, we want all database activity to run on this node.
# For one thing, this lets us use transactions efficiently.

profile_agent = None
if args.profile_db is not None:
    label = f'{VERSION_LABEL}-jobname-extract_GkWKB_data-primarydb-"{args.database}"-shards-{args.shards}-{datetime.now().replace(microsecond=0).isoformat()}'

    profile_agent = ProfileAgent.options(name="ProfileAgent").remote(
        db_name=args.profile_db,
        timeout=args.db_timeout,
        label=label,
    )


@ray.remote
def plot_Gk(
    model_label: str, Gk_numeric: GkNumericIntegration, Gk_WKB: GkWKBIntegration
):
    k_exit = Gk_numeric._k_exit
    z_source = Gk_numeric.z_source

    sns.set_theme()
    fig = plt.figure()
    ax = plt.gca()

    z_column = []
    G_column = []
    abs_G_column = []
    analytic_G_rad_column = []
    abs_analytic_G_rad_column = []
    analytic_G_w_column = []
    abs_analytic_G_w_column = []
    theta_column = []
    H_ratio_column = []
    omega_WKB_sq_column = []
    WKB_criterion_column = []
    # the exact phase's readings on a WKB row (handover prompt 23): the amplitude
    # B_j sqrt(H_a/H) omega^-1/2, the exact omega and the piece; None on a numeric row
    amplitude_column = []
    omega_column = []
    piece_index_column = []
    type_column = []

    analytic_rad_points = []
    # analytic_G_w as stored, from both branches; filtered against this plot's |G| below
    analytic_w_raw_points = []

    if not Gk_numeric.available and not Gk_WKB.available:
        print(
            f"[FATAL]: Neither numeric or WKB data available for k={k_exit.k.k_inv_Mpc:.5g} (k-serial={k_exit.store_id}, z-exit={k_exit.z_exit:.5g}), z_source={z_source.z:.5g} (z-serial={z_source.store_id}). No plots will be generated for this k-mode."
        )
        return

    if Gk_numeric.available:
        values: List[GkNumericValue] = Gk_numeric.values

        numeric_points = [(value.z.z, fabs(value.G)) for value in values]
        analytic_rad_points.extend(
            [(value.z.z, safe_fabs(value.analytic_G_rad)) for value in values]
        )
        analytic_w_raw_points.extend(
            [(value.z.z, value.analytic_G_w) for value in values]
        )

        numeric_x, numeric_y = zip(*numeric_points)

        if len(numeric_x) > 0 and (any(y is not None and y > 0 for y in numeric_y)):
            ax.plot(
                numeric_x,
                numeric_y,
                label="Numeric $G_k$",
                color="r",
                linestyle="solid",
            )

        z_column.extend(value.z.z for value in values)
        G_column.extend(value.G for value in values)
        abs_G_column.extend(fabs(value.G) for value in values)
        analytic_G_rad_column.extend(value.analytic_G_rad for value in values)
        abs_analytic_G_rad_column.extend(
            safe_fabs(value.analytic_G_rad) for value in values
        )
        analytic_G_w_column.extend(value.analytic_G_w for value in values)
        abs_analytic_G_w_column.extend(
            safe_fabs(value.analytic_G_w) for value in values
        )
        theta_column.extend(None for _ in range(len(values)))
        H_ratio_column.extend(None for _ in range(len(values)))
        omega_WKB_sq_column.extend(value.omega_WKB_sq for value in values)
        WKB_criterion_column.extend(value.WKB_criterion for value in values)
        amplitude_column.extend(None for _ in range(len(values)))
        omega_column.extend(None for _ in range(len(values)))
        piece_index_column.extend(None for _ in range(len(values)))
        type_column.extend(0 for _ in range(len(values)))

    theta_x = None
    theta_y = None
    if Gk_WKB.available:
        values: List[GkWKBValue] = Gk_WKB.values

        numeric_points = [(value.z.z, fabs(value.G_WKB)) for value in values]
        analytic_rad_points.extend(
            [(value.z.z, safe_fabs(value.analytic_G_rad)) for value in values]
        )
        analytic_w_raw_points.extend(
            [(value.z.z, value.analytic_G_w) for value in values]
        )
        theta_points = [(value.z.z, fabs(value.theta)) for value in values]

        numeric_x, numeric_y = zip(*numeric_points)
        theta_x, theta_y = zip(*theta_points)

        if len(numeric_x) > 0 and (any(y is not None and y > 0 for y in numeric_y)):
            ax.plot(
                numeric_x,
                numeric_y,
                label="WKB $G_k$",
                color="b",
                linestyle="solid",
            )

        z_column.extend(value.z.z for value in values)
        G_column.extend(value.G_WKB for value in values)
        abs_G_column.extend(fabs(value.G_WKB) for value in values)
        analytic_G_rad_column.extend(value.analytic_G_rad for value in values)
        abs_analytic_G_rad_column.extend(
            safe_fabs(value.analytic_G_rad) for value in values
        )
        analytic_G_w_column.extend(value.analytic_G_w for value in values)
        abs_analytic_G_w_column.extend(
            safe_fabs(value.analytic_G_w) for value in values
        )
        theta_column.extend(value.theta for value in values)
        H_ratio_column.extend(value.H_ratio for value in values)
        omega_WKB_sq_column.extend(value.omega_WKB_sq for value in values)
        WKB_criterion_column.extend(value.WKB_criterion for value in values)
        amplitude_column.extend(value.amplitude for value in values)
        omega_column.extend(value.omega for value in values)
        piece_index_column.extend(value.piece_index for value in values)
        type_column.extend(1 for _ in range(len(values)))

    if len(analytic_rad_points) > 0:
        analytic_rad_points.sort(key=lambda x: x[0])
        analytic_rad_x, analytic_rad_y = zip(*analytic_rad_points)

        if len(analytic_rad_x) > 0 and (
            any(y is not None and y > 0 for y in analytic_rad_y)
        ):
            ax.plot(
                analytic_rad_x,
                analytic_rad_y,
                label="Analytic $G_k$ [radiation]]",
                color="y",
                linestyle=LOOSE_DASHED,
            )

    # the constant-w form only where it is finite and within ANALYTIC_PLOT_DECADES of |G|: outside
    # 1 + 3w > 0 it is astronomically large and breaks the log axis (prompts/handover prompt 09)
    analytic_w_points = sensible_log_points(analytic_w_raw_points, abs_G_column)

    if len(analytic_w_points) > 0:
        analytic_w_points.sort(key=lambda x: x[0])
        analytic_w_x, analytic_w_y = zip(*analytic_w_points)

        if len(analytic_w_x) > 0 and (
            any(y is not None and y > 0 for y in analytic_w_y)
        ):
            ax.plot(
                analytic_w_x,
                analytic_w_y,
                label="Analytic $G_k$ [$w=w(z)$]",
                color="g",
                linestyle=LOOSE_DASHED,
            )

    add_zexit_lines(ax, k_exit)
    add_simple_plot_labels(
        ax, z_source=z_source, k_exit=k_exit, model_label=model_label
    )

    ax.set_xlabel("response redshift $z$")
    ax.set_ylabel("$G_k(z_{\\text{source}}, z_{\\text{response}})$")

    set_loglog_axes(ax)

    base_path = Path(args.output).resolve()
    base_path = base_path / f"{model_label}"

    fig_path = (
        base_path
        / f"plots/full-range/k={k_exit.k.k_inv_Mpc:.5g}-k-serial={k_exit.store_id}/zsource={z_source.z:.5g}-z-serial={z_source.store_id}.pdf"
    )
    fig_path.parents[0].mkdir(exist_ok=True, parents=True)
    fig.savefig(fig_path)
    fig.savefig(fig_path.with_suffix(".png"))

    ax.set_xlim(
        int(round(k_exit.z_exit_suph_e3 + 0.5, 0)),
        int(round(0.85 * k_exit.z_exit_subh_e5 + 0.5, 0)),
    )
    fig_path = (
        base_path
        / f"plots/zoom-matching/k={k_exit.k.k_inv_Mpc:.5g}-k-serial={k_exit.store_id}/zsource={z_source.z:.5g}-z-serial={z_source.store_id}.pdf"
    )
    fig_path.parents[0].mkdir(exist_ok=True, parents=True)
    fig.savefig(fig_path)
    fig.savefig(fig_path.with_suffix(".png"))

    plt.close()

    if theta_x is not None and theta_y is not None:
        fig = plt.figure()
        ax = plt.gca()

        ax.plot(theta_x, theta_y, label="WKB phase $\\theta$")

        add_zexit_lines(ax, k_exit)
        add_simple_plot_labels(
            ax, z_source=z_source, k_exit=k_exit, model_label=model_label
        )

        ax.set_xlabel("response redshift $z$")
        ax.set_ylabel("WKB phase $\\theta$")

        set_loglog_axes(ax)

        fig_path = (
            base_path
            / f"plots/theta/k={k_exit.k.k_inv_Mpc:.5g}-k-serial={k_exit.store_id}/zsource={z_source.z:.5g}-z-serial={z_source.store_id}.pdf"
        )
        fig_path.parents[0].mkdir(exist_ok=True, parents=True)
        fig.savefig(fig_path)
        fig.savefig(fig_path.with_suffix(".png"))

        plt.close()

    csv_path = (
        base_path
        / f"csv/k={k_exit.k.k_inv_Mpc:.5g}-k-serial={k_exit.store_id}/zsource={z_source.z:.5g}-z-serial={z_source.store_id}.csv"
    )
    csv_path.parents[0].mkdir(exist_ok=True, parents=True)
    df = pd.DataFrame.from_dict(
        {
            "redshift": z_column,
            "G": G_column,
            "abs_G": abs_G_column,
            "analytic_G_rad": analytic_G_rad_column,
            "abs_analytic_G_rad": abs_analytic_G_rad_column,
            "analytic_G_w": analytic_G_w_column,
            "abs_analytic_G_w": abs_analytic_G_w_column,
            "theta": theta_column,
            "H_ratio": H_ratio_column,
            "omega_WKB_sq": omega_WKB_sq_column,
            "WKB_criterion": WKB_criterion_column,
            "amplitude": amplitude_column,
            "omega": omega_column,
            "piece_index": piece_index_column,
            "type": type_column,
        }
    )
    df.sort_values(by="redshift", ascending=False, inplace=True, ignore_index=True)
    df.to_csv(csv_path, header=True, index=False)


def run_pipeline(model_data):
    model_label = model_data["label"]
    model_cosmology = model_data["cosmology"]

    print(f"\n>> RUNNING PIPELINE FOR MODEL {model_label}")

    # build the tolerances this script's lookups are keyed on. Prompt 05a of
    # prompts/tolerance-convergence decoupled them: wavenumber_exit_time, GkNumericIntegration
    # and TkNumericIntegration each carry a pair of their own, measured on their own terms. A
    # reader that queries under another target's constant does not raise -- it simply fails to
    # match the row main.py wrote, which is how
    # [02-extract-tkwkb-queries-tk-numeric-under-the-shared-atol] survived unnoticed.
    hexit_atol, hexit_rtol, Gk_numeric_atol, Gk_numeric_rtol = ray.get(
        [
            pool.object_get(tolerance, tol=DEFAULT_HEXIT_ABS_TOLERANCE),
            pool.object_get(tolerance, tol=DEFAULT_HEXIT_REL_TOLERANCE),
            pool.object_get(tolerance, tol=DEFAULT_GK_NUMERIC_ABS_TOLERANCE),
            pool.object_get(tolerance, tol=DEFAULT_GK_NUMERIC_REL_TOLERANCE),
        ]
    )

    # read in the model instance, which will tell us which z-sample points to use
    model = ray.get(
        pool.object_get(
            BackgroundModel,
            solver_labels=[],
            cosmology=model_cosmology,
            # z_sample=None asks the store which grid was used rather than asserting one, so the
            # factory cannot filter on the grid digest here; it selects the digest and the
            # construction version instead, and refuses -- naming every generation it found -- if
            # these tags match rows from more than one
            z_sample=None,
            tags=run_selection.tags,
        )
    )
    # a model the store holds no background for is skipped by read_models (prompt 03)
    require_background(model, model_label)
    print(
        f"   @@ {model_label} background model: {describe_background_generation(model)}"
    )

    # set up a proxy object to avoid having to repeatedly serialize the model instance and ship it out
    model_proxy = ModelProxy(model)

    # set up/read in array of k-modes matching the SOURCE and RESPONSE k-grids
    # for now, we assume data is available for all k-modes in the database
    source_k_array = ray.get(pool.read_table("wavenumber", units=units, is_source=True))
    response_k_array = ray.get(
        pool.read_table("wavenumber", units=units, is_response=True)
    )

    def create_k_exit_work(k: wavenumber):
        return pool.object_get(
            wavenumber_exit_time,
            k=k,
            cosmology=model_cosmology,
            atol=hexit_atol,
            rtol=hexit_rtol,
        )

    # query wavenumber_exit_time objects corresponding to these k modes
    source_k_exit_queue = RayWorkPool(
        pool,
        source_k_array,
        task_builder=create_k_exit_work,
        compute_handler=None,
        store_handler=None,
        persist_handler=None,
        store_results=True,
        title="QUERY K_EXIT VALUES",
    )
    source_k_exit_queue.run()
    source_k_exit_times = wavenumber_exit_time_array(source_k_exit_queue.results)

    response_k_exit_queue = RayWorkPool(
        pool,
        response_k_array,
        task_builder=create_k_exit_work,
        compute_handler=None,
        store_handler=None,
        persist_handler=None,
        store_results=True,
        title="QUERY K_EXIT VALUES",
    )
    response_k_exit_queue.run()
    response_k_exit_times = wavenumber_exit_time_array(response_k_exit_queue.results)

    # choose a subsample of about 30% of the RESPONSE k modes
    if len(response_k_exit_times) > 20:
        k_subsample: List[wavenumber_exit_time] = sample(
            list(response_k_exit_times),
            k=int(round(0.3 * len(response_k_exit_times) + 0.5, 0)),
        )
    else:
        k_subsample: List[wavenumber_exit_time] = list(response_k_exit_times)

    z_source_array = ray.get(
        pool.read_table("redshift", is_source=True, model_proxy=model_proxy)
    )
    z_source_sample = redshift_array(z_array=z_source_array)

    # choose a subsample of around 10% of SOURCE redshifts
    z_subsample: List[redshift] = sample(
        list(z_source_sample), k=int(round(0.10 * len(z_source_sample) + 0.5, 0))
    )

    def build_plot_Gk_work(item):
        k_exit, z_source = item
        k_exit: wavenumber_exit_time
        z_source: redshift

        # query the list of GkNumeric and GkWKB data for this k, z_source combination.
        # GkNumericIntegration keeps its tolerance pair -- it reaches a DOP853 solver -- while
        # GkWKBIntegration lost it in prompt 05 of prompts/tolerance-convergence, and its accuracy
        # half of the key -- since handover prompt 23 the exact phase's settings -- is read from
        # exact_phase_settings() by the factory rather than supplied here. So the two lookups no
        # longer share one payload.
        query_payload = {
            "solver_labels": [],
            "model": model_proxy,
            "k": k_exit,
            "z_source": z_source,
            "z_sample": None,
            "tags": run_selection.tags,
        }

        GkN_ref = pool.object_get(
            "GkNumericIntegration",
            atol=Gk_numeric_atol,
            rtol=Gk_numeric_rtol,
            **query_payload,
        )
        # this reader holds the physical labels only, and a row at this (k, z_source) may be
        # seeded from a numeric row or be pure WKB, so it asks for the labels-only mode
        # (prompts/datastore-integrity prompt 07, D1): a single stored row is served, and more
        # than one is refused, naming their parents (a pure-WKB row as "pure WKB")
        GkW_ref = pool.object_get("GkWKBIntegration", labels_only=True, **query_payload)

        return plot_Gk.remote(model_label, GkN_ref, GkW_ref)

    work_grid = product(k_subsample, z_subsample)

    work_queue = RayWorkPool(
        pool,
        work_grid,
        task_builder=build_plot_Gk_work,
        compute_handler=None,
        store_handler=None,
        persist_handler=None,
        available_handler=None,
        validation_handler=None,
        post_handler=None,
        label_builder=None,
        create_batch_size=10,
        process_batch_size=10,
        notify_batch_size=50,
        notify_time_interval=120,
        title="GENERATING GkNumeric/GkWKB DATA PRODUCTS",
        store_results=False,
    )
    work_queue.run()


# establish a ShardedPool to orchestrate database access
with ShardedPool(
    version_label=VERSION_LABEL,
    db_name=args.database,
    ShardKeyType=shard_key_type,
    ShardKeyStoreIdGetter=shard_key_wavenumber_store_id,
    replicated_tables=replicated_tables,
    sharded_tables=sharded_tables,
    timeout=args.db_timeout,
    profile_agent=profile_agent,
    job_name="extract_GkWKB_data",
    read_only=True,
    read_table_config=read_table_config,
    factories=factories,
) as pool:

    # which run is being read? Every lookup below selects on it, so it is resolved once, before
    # any model is considered: extract_common.resolve_run_selection says what happens when no
    # --run-label is given, and that a datastore which records no runs at all is refused.
    run_selection = resolve_run_selection(pool, args.run_label)
    print(f"\n** {run_selection.description}")

    # get list of models we want to extract transfer functions for
    units = Mpc_units()
    model_list = select_models(build_model_list(pool, units), args.models)

    read_models(model_list, run_pipeline)
