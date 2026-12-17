import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import List

import pandas as pd
import ray
import seaborn as sns
from matplotlib import pyplot as plt

from ComputeTargets import (
    TkNumericIntegration,
    BackgroundModel,
    TkNumericValue,
    ModelProxy,
    TkWKBIntegration,
    TkWKBValue,
)
from CosmologyConcepts import (
    wavenumber,
    wavenumber_exit_time,
)
from CosmologyConcepts.wavenumber import (
    wavenumber_exit_time_array,
)
from datastorekit.SQL.ProfileAgent import ProfileAgent
from datastorekit.SQL.ShardedPool import ShardedPool
from raypoolkit import RayWorkPool
from Units import Mpc_units
from config.defaults import (
    DEFAULT_HEXIT_ABS_TOLERANCE,
    DEFAULT_HEXIT_REL_TOLERANCE,
    DEFAULT_TK_NUMERIC_ABS_TOLERANCE,
    DEFAULT_TK_NUMERIC_REL_TOLERANCE,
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
    set_loglog_axes,
    add_zexit_lines,
    safe_fabs,
    add_simple_plot_labels,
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
    "--output", default="TkWKB-out", type=str, help="specify folder for output files"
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
    label = f'{VERSION_LABEL}-jobname-extract_Tk_data-primarydb-"{args.database}"-shards-{args.shards}-{datetime.now().replace(microsecond=0).isoformat()}'

    profile_agent = ProfileAgent.options(name="ProfileAgent").remote(
        db_name=args.profile_db,
        timeout=args.db_timeout,
        label=label,
    )


@ray.remote
def plot_Tk(
    model_label: str,
    Tk_numeric: TkNumericIntegration,
    Tk_WKB: TkWKBIntegration,
):
    k_exit = Tk_numeric._k_exit

    base_path = Path(args.output).resolve()
    base_path = base_path / f"{model_label}"

    sns.set_theme()
    fig = plt.figure()
    ax = plt.gca()

    z_column = []
    T_column = []
    abs_T_column = []
    analytic_T_rad_column = []
    abs_analytic_T_rad_column = []
    analytic_T_w_column = []
    abs_analytic_T_w_column = []
    theta_column = []
    friction_column = []
    H_ratio_column = []
    omega_WKB_sq_column = []
    WKB_criterion_column = []
    # the exact phase's columns (handover prompt 22): the amplitude, d ln M/dz, omega, phi and the
    # piece; None on the numeric rows
    M_column = []
    dlnM_dz_column = []
    omega_column = []
    phi_column = []
    piece_column = []
    type_column = []

    if Tk_numeric.available:
        values: List[TkNumericValue] = Tk_numeric.values

        numeric_points = [(value.z.z, safe_fabs(value.T)) for value in values]
        analytic_rad_points = [
            (value.z, safe_fabs(value.analytic_T_rad)) for value in values
        ]
        analytic_w_points = [
            (value.z, safe_fabs(value.analytic_T_w)) for value in values
        ]

        numeric_x, numeric_y = zip(*numeric_points)
        analytic_rad_x, analytic_rad_y = zip(*analytic_rad_points)
        analytic_w_x, analytic_w_y = zip(*analytic_w_points)

        if len(numeric_x) > 0 and (
            any(y is not None and y > 0 for y in numeric_y)
            or any(y is not None and y > 0 for y in analytic_rad_y)
            or any(y is not None and y > 0 for y in analytic_w_y)
        ):
            ax.plot(
                numeric_x,
                numeric_y,
                label="Numeric $T_k$",
                linestyle="solid",
            )
            ax.plot(
                analytic_rad_x,
                analytic_rad_y,
                label="Analytic $T_k$ [radiation]",
                linestyle=LOOSE_DASHED,
            )
            # ax.plot(
            #     analytic_w_x,
            #     analytic_w_y,
            #     label="Analytic $T_k$ [$w=w(z)$]",
            #     linestyle=LOOSE_DASHED,
            # )

        z_column.extend(value.z.z for value in values)
        T_column.extend(value.T for value in values)
        abs_T_column.extend(safe_fabs(value.T) for value in values)
        analytic_T_rad_column.extend(value.analytic_T_rad for value in values)
        abs_analytic_T_rad_column.extend(
            safe_fabs(value.analytic_T_rad) for value in values
        )
        analytic_T_w_column.extend(value.analytic_T_w for value in values)
        abs_analytic_T_w_column.extend(value.analytic_T_w for value in values)
        theta_column.extend(None for _ in range(len(values)))
        friction_column.extend(None for _ in range(len(values)))
        H_ratio_column.extend(None for _ in range(len(values)))
        omega_WKB_sq_column.extend(value.omega_WKB_sq for value in values)
        WKB_criterion_column.extend(value.WKB_criterion for value in values)
        for column in (
            M_column,
            dlnM_dz_column,
            omega_column,
            phi_column,
            piece_column,
        ):
            column.extend(None for _ in range(len(values)))
        type_column.extend(0 for _ in range(len(values)))

    theta_x = None
    theta_y = None
    friction_x = None
    friction_y = None
    if Tk_WKB.available:
        values: List[TkWKBValue] = Tk_WKB.values

        numeric_points = [(value.z.z, safe_fabs(value.T_WKB)) for value in values]
        analytic_rad_points = [
            (value.z, safe_fabs(value.analytic_T_rad)) for value in values
        ]
        analytic_w_points = [
            (value.z, safe_fabs(value.analytic_T_w)) for value in values
        ]
        theta_points = [(value.z.z, safe_fabs(value.theta)) for value in values]
        friction_points = [(value.z.z, safe_fabs(value.friction)) for value in values]

        numeric_x, numeric_y = zip(*numeric_points)
        analytic_rad_x, analytic_rad_y = zip(*analytic_rad_points)
        analytic_w_x, analytic_w_y = zip(*analytic_w_points)
        theta_x, theta_y = zip(*theta_points)
        friction_x, friction_y = zip(*friction_points)

        if len(numeric_x) > 0 and (
            any(y is not None and y > 0 for y in numeric_y)
            or any(y is not None and y > 0 for y in analytic_rad_y)
            or any(y is not None and y > 0 for y in analytic_w_y)
        ):
            ax.plot(
                numeric_x,
                numeric_y,
                label="WKB $T_k$",
                linestyle="solid",
            )
            ax.plot(
                analytic_rad_x,
                analytic_rad_y,
                label="Analytic $T_k$ [radiation]",
                linestyle=LOOSE_DASHED,
            )
            # ax.plot(
            #     analytic_w_x,
            #     analytic_w_y,
            #     label="Analytic $T_k$ [$w=w(z)$]",
            #     linestyle=LOOSE_DASHED,
            # )

        z_column.extend(value.z.z for value in values)
        T_column.extend(value.T_WKB for value in values)
        abs_T_column.extend(safe_fabs(value.T_WKB) for value in values)
        analytic_T_rad_column.extend(value.analytic_T_rad for value in values)
        abs_analytic_T_rad_column.extend(
            safe_fabs(value.analytic_T_rad) for value in values
        )
        analytic_T_w_column.extend(value.analytic_T_w for value in values)
        abs_analytic_T_w_column.extend(value.analytic_T_w for value in values)
        theta_column.extend(value.theta for value in values)
        friction_column.extend(value.friction for value in values)
        H_ratio_column.extend(value.H_ratio for value in values)
        omega_WKB_sq_column.extend(value.omega_WKB_sq for value in values)
        WKB_criterion_column.extend(value.WKB_criterion for value in values)
        M_column.extend(value.M for value in values)
        dlnM_dz_column.extend(value.dlnM_dz for value in values)
        omega_column.extend(value.omega for value in values)
        phi_column.extend(value.theta_residual for value in values)
        piece_column.extend(value.piece_index for value in values)
        type_column.extend(1 for _ in range(len(values)))

    add_zexit_lines(ax, k_exit)
    add_simple_plot_labels(ax, k_exit=k_exit, model_label=model_label)

    ax.set_xlabel("source redshift $z$")
    ax.set_ylabel("$T_k(z)$")

    set_loglog_axes(ax)

    fig_path = (
        base_path
        / f"plots/full-range/k={k_exit.k.k_inv_Mpc:.5g}-k-serial={k_exit.store_id}.pdf"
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
        / f"plots/zoom-matching/k={k_exit.k.k_inv_Mpc:.5g}-k-serial={k_exit.store_id}.pdf"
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
        add_simple_plot_labels(ax, k_exit=k_exit, model_label=model_label)

        ax.set_xlabel("source redshift $z$")
        ax.set_ylabel("WKB phase $\\theta$")

        set_loglog_axes(ax)

        fig_path = (
            base_path
            / f"plots/theta/k={k_exit.k.k_inv_Mpc:.5g}-k-serial={k_exit.store_id}.pdf"
        )
        fig_path.parents[0].mkdir(exist_ok=True, parents=True)
        fig.savefig(fig_path)
        fig.savefig(fig_path.with_suffix(".png"))

        plt.close()

    if friction_x is not None and friction_y is not None:
        fig = plt.figure()
        ax = plt.gca()

        ax.plot(friction_x, friction_y, label="WKB friction")

        add_zexit_lines(ax, k_exit)
        add_simple_plot_labels(ax, k_exit=k_exit, model_label=model_label)

        ax.set_xlabel("source redshift $z$")
        ax.set_ylabel("WKB friction")

        set_loglog_axes(ax)

        fig_path = (
            base_path
            / f"plots/friction/k={k_exit.k.k_inv_Mpc:.5g}-k-serial={k_exit.store_id}.pdf"
        )
        fig_path.parents[0].mkdir(exist_ok=True, parents=True)
        fig.savefig(fig_path)
        fig.savefig(fig_path.with_suffix(".png"))

        plt.close()

    csv_path = (
        base_path / f"csv/k={k_exit.k.k_inv_Mpc:.5g}-k-serial={k_exit.store_id}.csv"
    )
    csv_path.parents[0].mkdir(exist_ok=True, parents=True)
    df = pd.DataFrame.from_dict(
        {
            "redshift": z_column,
            "T": T_column,
            "abs_T": abs_T_column,
            "analytic_T_rad": analytic_T_rad_column,
            "abs_analytic_T_rad": abs_analytic_T_rad_column,
            "analytic_T_w": analytic_T_w_column,
            "abs_analytic_T_w": abs_analytic_T_w_column,
            "theta": theta_column,
            "friction": friction_column,
            "H_ratio": H_ratio_column,
            "omega_WKB_sq": omega_WKB_sq_column,
            "WKB_criterion": WKB_criterion_column,
            "M": M_column,
            "dlnM_dz": dlnM_dz_column,
            "omega": omega_column,
            "phi": phi_column,
            "piece_index": piece_column,
            "type": type_column,
        }  # Add model identifier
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
    hexit_atol, hexit_rtol, Tk_numeric_atol, Tk_numeric_rtol = ray.get(
        [
            pool.object_get("tolerance", tol=DEFAULT_HEXIT_ABS_TOLERANCE),
            pool.object_get("tolerance", tol=DEFAULT_HEXIT_REL_TOLERANCE),
            pool.object_get("tolerance", tol=DEFAULT_TK_NUMERIC_ABS_TOLERANCE),
            pool.object_get("tolerance", tol=DEFAULT_TK_NUMERIC_REL_TOLERANCE),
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

    model_proxy = ModelProxy(model)

    # set up/read in array of k-modes matching the SOURCE k-grid
    # for now, we assume data is available for all k-modes in the database
    source_k_array = ray.get(
        pool.read_table("wavenumber", units=model_cosmology.units, is_source=True)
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
        title=f"QUERY K_EXIT VALUES FOR {model_label}",
    )
    source_k_exit_queue.run()
    source_k_exit_times = wavenumber_exit_time_array(source_k_exit_queue.results)

    # choose a subsample of the SOURCE k modes
    if len(source_k_exit_times) > 20:
        k_subsample: List[wavenumber_exit_time] = sample(
            list(source_k_exit_times),
            k=int(round(0.5 * len(source_k_exit_times) + 0.5, 0)),
        )
    else:
        k_subsample: List[wavenumber_exit_time] = list(source_k_exit_times)

    def build_plot_Tk_work(k_exit: wavenumber_exit_time):
        # TkNumericIntegration keeps its tolerance pair -- it reaches a DOP853 solver -- while
        # TkWKBIntegration lost it to rho_gauss_order in prompt 05 of
        # prompts/tolerance-convergence, and since handover prompt 22 is keyed on the exact
        # phase's settings, read from their single declaration rather than supplied here. So the
        # two lookups no longer share one payload.
        query_payload = {
            "solver_labels": [],
            "model": model_proxy,
            "k": k_exit,
            "z_sample": None,
            "tags": run_selection.tags,
        }

        TkNumeric_ref = pool.object_get(
            "TkNumericIntegration",
            atol=Tk_numeric_atol,
            rtol=Tk_numeric_rtol,
            **query_payload,
        )
        # this reader holds the physical labels only, not the numeric row the WKB row started
        # from, so it asks for the labels-only mode (prompts/datastore-integrity prompt 07, D1):
        # a single stored row is served, and more than one is refused, naming their parents
        TkWKB_ref = pool.object_get(
            "TkWKBIntegration", labels_only=True, **query_payload
        )

        return plot_Tk.remote(model_label, TkNumeric_ref, TkWKB_ref)

    work_queue = RayWorkPool(
        pool,
        k_subsample,
        task_builder=build_plot_Tk_work,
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
        title=f"GENERATING TkNumeric/TkWKB DATA PRODUCTS FOR {model_label}",
        store_results=False,
    )
    work_queue.run()


with ShardedPool(
    version_label=VERSION_LABEL,
    db_name=args.database,
    ShardKeyType=shard_key_type,
    ShardKeyStoreIdGetter=shard_key_wavenumber_store_id,
    replicated_tables=replicated_tables,
    sharded_tables=sharded_tables,
    timeout=args.db_timeout,
    profile_agent=profile_agent,
    job_name="extract_TkWKB_data",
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
