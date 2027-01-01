import argparse
import itertools
import json
import sys
from datetime import datetime
from math import fabs, pi, sqrt
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import ray
import seaborn as sns
from ray import ObjectRef

from ComputeTargets import (
    BackgroundModel,
    ModelProxy,
    QuadSourceIntegral,
    ConstantWSourceIntegral,
    GkSourceProxy,
    GkSourcePolicyData,
    QuadSource,
    GkSource,
    GkSourceValue,
    QuadSourceValue,
    QuadSourceFunctions,
)
from ComputeTargets.BackgroundModel import ModelFunctions
from ComputeTargets.GkSourcePolicyData import GkSourceFunctions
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
from raypoolkit import RayWorkPool
from Units import Mpc_units
from config.defaults import (
    DEFAULT_CONSTANT_W_B,
    DEFAULT_HEXIT_ABS_TOLERANCE,
    DEFAULT_HEXIT_REL_TOLERANCE,
    DEFAULT_FLOAT_PRECISION,
    DEFAULT_QUADRATURE_ATOL,
    DEFAULT_QUADRATURE_RTOL,
    DEFAULT_QUADSOURCE_POLICY_1PT5,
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
    safe_fabs,
    sensible_log_points,
    set_loglog_axes,
    safe_div,
    add_k_labels,
    LOOSE_DASHED,
    LOOSE_DOTTED,
    add_GkSourcePolicyData_lines,
    add_GkSource_plot_labels,
    add_region_labels,
)

DEFAULT_TIMEOUT = 60

two_pi = 2.0 * pi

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
    "--output",
    default="QuadSourceIntegral-out",
    type=str,
    help="specify folder for output files",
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
# ourselves and the dataabase.
# For performance reasons, we want all database activity to run on this node.
# For one thing, this lets us use transactions efficiently.

profile_agent = None
if args.profile_db is not None:
    label = f'{VERSION_LABEL}-jobname-extract_QuadSourceIntegral_data-primarydb-"{args.database}"-shards-{args.shards}-{datetime.now().replace(microsecond=0).isoformat()}'

    profile_agent = ProfileAgent.options(name="ProfileAgent").remote(
        db_name=args.profile_db,
        timeout=args.db_timeout,
        label=label,
    )


def add_z_labels(
    ax, GkPolicy: GkSourcePolicyData, k_exit: wavenumber_exit_time, label: str
):
    add_zexit_lines(ax, k_exit)
    add_GkSourcePolicyData_lines(ax, GkPolicy)


def refuse_ambiguous_QuadSourceIntegrals(integral_data):
    """
    This script selects its QuadSourceIntegral rows by physical labels -- k, q and r, the
    tolerances, the two policies and the run's tags -- and not by the six stored rows each one is
    computed from (its QuadSource, its GkSourcePolicyData, and the Tk numeric and WKB rows for q
    and r), which it does not hold. D1 (prompts/datastore-integrity README section 6.2; prompt 09c)
    lets it do so provided it refuses when more than one stored row matches one (k, q, r,
    z_response), naming the parents that distinguish them, rather than using one of them or all of
    them. A store built once holds one row there, and then the rows are returned as they are.
    """
    by_z_response = {}
    for obj in integral_data:
        by_z_response.setdefault(obj.z_response.store_id, []).append(obj)

    for matches in by_z_response.values():
        if len(matches) < 2:
            continue

        first = matches[0]
        differing = [
            name
            for name in QuadSourceIntegral.PARENTS
            if len({obj.parents[name] for obj in matches}) > 1
        ]
        if len({obj.z_source_max.store_id for obj in matches}) > 1:
            differing.append("z_source_max")

        def describe(obj):
            values = [
                f"{name}={obj.z_source_max.store_id if name == 'z_source_max' else obj.parents[name]}"
                for name in differing
            ]
            return f"serial={obj.store_id}: {', '.join(values)}"

        raise RuntimeError(
            f"extract_QuadSourceIntegral_data: {len(matches)} stored QuadSourceIntegral rows match "
            f"one set of physical labels (k={first.k.k_inv_Mpc:.5g}/Mpc [store_id={first.k.store_id}], "
            f"q={first.q.k_inv_Mpc:.5g}/Mpc [store_id={first.q.store_id}], "
            f"r={first.r.k_inv_Mpc:.5g}/Mpc [store_id={first.r.store_id}], "
            f"z_response={first.z_response.z:.5g} [store_id={first.z_response.store_id}]). "
            f"They differ in {', '.join(differing) if differing else 'none of their parents'} "
            f"({'; '.join(describe(obj) for obj in matches)}). This script holds only physical "
            f"labels, so it refuses to choose one."
        )

    return integral_data


def match_ConstantWSourceIntegrals(
    integral_data: List[QuadSourceIntegral],
    constant_w_data: List[ConstantWSourceIntegral],
) -> List[Optional[ConstantWSourceIntegral]]:
    """
    For each QuadSourceIntegral, the ConstantWSourceIntegral of the same (k, q, r) between the same
    two redshifts, or None if the store holds none. ``constant_w_data`` is every row read for that
    (k, q, r).

    The integral depends on both of its limits, so both are matched, by store_id and never by the
    value of z. Two rows for one pair of redshifts are refused: either could be the one meant.
    """
    by_redshifts = {}
    for obj in constant_w_data:
        by_redshifts.setdefault(
            (obj.z_response.store_id, obj.z_source_max.store_id), []
        ).append(obj)

    for matches in by_redshifts.values():
        if len(matches) < 2:
            continue

        first = matches[0]
        raise RuntimeError(
            f"extract_QuadSourceIntegral_data: {len(matches)} stored ConstantWSourceIntegral rows match "
            f"one pair of redshifts (k={first.k.k_inv_Mpc:.5g}/Mpc [store_id={first.k.store_id}], "
            f"q={first.q.k_inv_Mpc:.5g}/Mpc [store_id={first.q.store_id}], "
            f"r={first.r.k_inv_Mpc:.5g}/Mpc [store_id={first.r.store_id}], "
            f"z_response={first.z_response.z:.5g} [store_id={first.z_response.store_id}], "
            f"z_source_max={first.z_source_max.z:.5g} [store_id={first.z_source_max.store_id}]): "
            f"serials {', '.join(str(obj.store_id) for obj in matches)}. This script refuses to "
            f"choose one."
        )

    return [
        by_redshifts.get((obj.z_response.store_id, obj.z_source_max.store_id), [None])[
            0
        ]
        for obj in integral_data
    ]


@ray.remote
def plot_QuadSourceIntegral(
    model_label: str,
    k_exit: wavenumber_exit_time,
    q_exit: wavenumber_exit_time,
    r_exit: wavenumber_exit_time,
    policy: GkSourcePolicyData,
    integral_data: List[QuadSourceIntegral],
    constant_w_data: List[ConstantWSourceIntegral],
):
    # D1: the rows were selected by physical labels, so more than one at a z_response is refused
    # (prompts/datastore-integrity, prompt 09c)
    integral_data = refuse_ambiguous_QuadSourceIntegrals(integral_data)

    if len(integral_data) <= 1:
        return

    integral_data.sort(key=lambda x: x.z_response.z, reverse=True)

    # one entry for each row of integral_data, in its order: None where the store holds no match
    constant_w = match_ConstantWSourceIntegrals(integral_data, constant_w_data)

    base_path = Path(args.output).resolve()
    base_path = base_path / f"{model_label}"

    z_min_quad = None
    z_max_quad = None
    z_min_Levin = None
    z_max_Levin = None

    abs_points = []
    abs_constant_w_points = [
        (obj.z_response.z, safe_fabs(obj.value))
        for obj in constant_w
        if obj is not None
    ]

    for obj in integral_data:
        obj: QuadSourceIntegral

        abs_points.append(
            (
                obj.z_response.z,
                safe_fabs(obj.total),
            )
        )

        if obj.numeric_quad is not None and fabs(obj.numeric_quad) > 1e-25:
            if z_min_quad is None or obj.z_response < z_min_quad:
                z_min_quad = obj.z_response
            if z_max_quad is None or obj.z_response > z_max_quad:
                z_max_quad = obj.z_response

        if obj.WKB_Levin is not None and fabs(obj.WKB_Levin) > 1e-25:
            if z_min_Levin is None or obj.z_response < z_min_Levin:
                z_min_Levin = obj.z_response
            if z_max_Levin is None or obj.z_response > z_max_Levin:
                z_max_Levin = obj.z_response

    abs_x, abs_y = zip(*abs_points)

    sns.set_theme()
    if len(abs_x) > 0 and (
        any(y is not None and y > 0 for y in abs_y)
        or any(y is not None and y > 0 for _, y in abs_constant_w_points)
    ):
        fig = plt.figure()
        ax = plt.gca()

        if z_min_quad is not None and z_max_quad is not None:
            ax.axvspan(xmin=z_min_quad.z, xmax=z_max_quad.z, color="b", alpha=0.15)

        if z_min_Levin is not None and z_max_Levin is not None:
            ax.axvspan(xmin=z_min_Levin.z, xmax=z_max_Levin.z, color="g", alpha=0.15)

        ax.plot(abs_x, abs_y, label="Numeric", color="r", linestyle="solid")
        if len(abs_constant_w_points) > 0:
            abs_constant_w_x, abs_constant_w_y = zip(*abs_constant_w_points)
            ax.plot(
                abs_constant_w_x,
                abs_constant_w_y,
                label="Constant $w=1/3$",
                color="g",
                linestyle=LOOSE_DASHED,
            )

        add_z_labels(ax, policy, k_exit, "$k$")
        add_k_labels(ax, k_exit, q_exit, r_exit)
        add_region_labels(
            ax,
            z_min_quad,
            z_max_quad,
            z_min_Levin,
            z_max_Levin,
            model_label,
        )

        ax.set_xlabel("response redshift $z$")

        set_loglog_axes(ax)

        fig_path = (
            base_path
            / f"plots/k={k_exit.k.k_inv_Mpc:.5g}-q={q_exit.k.k_inv_Mpc:.5g}-r={r_exit.k.k_inv_Mpc:.5g}-k-serial={k_exit.store_id}-q-serial={q_exit.store_id}-r-serial={r_exit.store_id}/integral.pdf"
        )
        fig_path.parents[0].mkdir(exist_ok=True, parents=True)
        fig.savefig(fig_path)

        plt.close()

    csv_folder = (
        base_path
        / f"csv/k={k_exit.k.k_inv_Mpc:.5g}-q={q_exit.k.k_inv_Mpc:.5g}-r={r_exit.k.k_inv_Mpc:.5g}-k-serial={k_exit.store_id}-q-serial={q_exit.store_id}-r-serial={r_exit.store_id}"
    )

    payload = {
        "k_inv_Mpc": k_exit.k.k_inv_Mpc,
        "q_inv_Mpc": q_exit.k.k_inv_Mpc,
        "r_inv_Mpc": r_exit.k.k_inv_Mpc,
        "k_z_exit": k_exit.z_exit,
        "q_z_exit": q_exit.z_exit,
        "r_z_exit": r_exit.z_exit,
    }

    payload_path = csv_folder / "integral_metadata.csv"
    payload_path.parents[0].mkdir(exist_ok=True, parents=True)
    with open(payload_path, "w", newline="") as f:
        json.dump(payload, f, indent=4, sort_keys=True)

    z_response_column = [obj.z_response.z for obj in integral_data]
    z_source_max_column = [obj.z_source_max.z for obj in integral_data]
    eta_response_column = [obj.eta_response for obj in integral_data]
    eta_source_max_column = [obj.eta_source_max for obj in integral_data]
    total_column = [obj.total for obj in integral_data]
    numeric_quad_column = [obj.numeric_quad for obj in integral_data]
    WKB_Levin_column = [obj.WKB_Levin for obj in integral_data]
    analytic_rad_column = [obj.value if obj is not None else None for obj in constant_w]
    analytic_abserr_column = [
        obj.abserr if obj is not None else None for obj in constant_w
    ]
    analytic_converged_column = [
        obj.converged if obj is not None else None for obj in constant_w
    ]
    metadata = [obj.metadata for obj in integral_data]

    csv_path = csv_folder / "integral_data.csv"
    csv_path.parents[0].mkdir(exist_ok=True, parents=True)
    df = pd.DataFrame.from_dict(
        {
            "z_response": z_response_column,
            "z_source_max": z_source_max_column,
            "eta_response": eta_response_column,
            "eta_source_max": eta_source_max_column,
            "total": total_column,
            "numeric_quad": numeric_quad_column,
            "WKB_Levin": WKB_Levin_column,
            "analytic_rad": analytic_rad_column,
            "analytic_abserr": analytic_abserr_column,
            "analytic_converged": analytic_converged_column,
            "metadata": metadata,
        }
    )
    df.sort_values(by="z_response", ascending=False, inplace=True, ignore_index=True)
    df.to_csv(csv_path, header=True, index=False)


@ray.remote
def plot_QuadSourceIntegrand(
    model_label: str,
    k_exit: wavenumber_exit_time,
    q_exit: wavenumber_exit_time,
    r_exit: wavenumber_exit_time,
    model_proxy: ModelProxy,
    GkPolicy: GkSourcePolicyData,
    source: QuadSource,
    z_source_max: redshift,
):
    if not GkPolicy.available:
        print(f"** GkPolicy not available")
        return

    Gk: GkSource = GkPolicy._source_proxy.get()
    if not Gk.available:
        print(f"** GkSource not available")
        return

    if source.z_sample.max.z < z_source_max.z - DEFAULT_FLOAT_PRECISION:
        raise RuntimeError(
            f"supplied quadratic source term has maximum z_source={source.z_sample.max.z:.5g}, but required value is at least z_source={z_source_max.z:.5g}"
        )

    if Gk.z_sample.max.z < z_source_max.z - DEFAULT_FLOAT_PRECISION:
        raise RuntimeError(
            f"supplied Gk has maximum z_source={Gk.z_sample.max.z:.5g}, but required value is at least z_source={z_source_max.z:.5g}"
        )

    if Gk.k.store_id != k_exit.k.store_id:
        raise RuntimeError(
            f"supplied Gk is evaluated for a k-mode that does not match the required value (supplied Gk is for k={Gk.k.k_inv_Mpc:.3g}/Mpc [store_id={Gk.k.store_id}], required value is k={k_exit.k.k_inv_Mpc:.3g}/Mpc [store_id={k_exit.k.store_id}])"
        )

    if source.q.store_id != q_exit.k.store_id:
        raise RuntimeError(
            f"supplied QuadSource is evaluated for a q-mode that does not match the required value (supplied source is for q={source.q.k_inv_Mpc:.3g}/Mpc [store_id={source.q.store_id}], required value is k={q_exit.k.k_inv_Mpc:.3g}/Mpc [store_id={q_exit.k.store_id}])"
        )

    if source.r.store_id != r_exit.k.store_id:
        raise RuntimeError(
            f"supplied QuadSource is evaluated for an r-mode that does not match the required value (supplied source is for r={source.r.k_inv_Mpc:.3g}/Mpc [store_id={source.r.store_id}], required value is k={r_exit.k.k_inv_Mpc:.3g}/Mpc [store_id={r_exit.k.store_id}])"
        )

    base_path = Path(args.output).resolve()
    base_path = base_path / f"{model_label}"

    model: BackgroundModel = model_proxy.get()
    model_f: ModelFunctions = model.functions

    Gk_values: List[GkSourceValue] = Gk.values
    source_values: List[QuadSourceValue] = source.values

    Gk_value_dict = {
        value.z_source.store_id: value
        for value in Gk_values
        if value.z_source <= z_source_max
    }
    source_value_dict = {
        value.z.store_id: value for value in source_values if value.z <= z_source_max
    }

    Gk_value_ids = set(Gk_value_dict.keys())
    source_value_ids = set(source_value_dict.keys())

    common_ids = Gk_value_ids.intersection(source_value_ids)

    def integrand(store_id: int):
        Gk_value = Gk_value_dict[store_id]
        source_value = source_value_dict[store_id]

        Green_analytic = Gk_value.analytic_G_rad
        if Gk_value.has_numeric:
            Green = Gk_value.numeric.G
        elif Gk_value.has_WKB:
            Green = Gk_value.WKB.G_WKB
        else:
            raise RuntimeError("GkSource value has neither numeric nor WKB content")

        source = source_value.source
        source_analytic = source_value.analytic_source_rad

        H = model_f.Hubble(Gk_value.z_source.z)
        H_sq = H * H

        payload = {
            "z": Gk_value.z_source,
            "integrand": Green * source / H_sq,
            "analytic_integrand": Green_analytic * source_analytic / H_sq,
        }

        if Gk_value.has_WKB:
            sin_ampl = Gk_value.WKB.sin_coeff * sqrt(
                Gk_value.WKB.H_ratio / sqrt(Gk_value.omega_WKB_sq)
            )
            payload["Levin_f"] = sin_ampl * source / H_sq
            payload["analytic_Levin_f"] = sin_ampl * source_analytic / H_sq

        return payload

    integrand_points = [integrand(z_id) for z_id in common_ids]
    integrand_points.sort(key=lambda x: x["z"].z, reverse=True)

    abs_integrand_points = [
        (x["z"].z, safe_fabs(x["integrand"])) for x in integrand_points
    ]
    abs_analytic_points = [
        (x["z"].z, safe_fabs(x["analytic_integrand"])) for x in integrand_points
    ]
    abs_Levin_f_points = [
        (x["z"].z, safe_fabs(x["Levin_f"])) for x in integrand_points if "Levin_f" in x
    ]
    abs_analytic_Levin_f_points = [
        (x["z"].z, safe_fabs(x["analytic_Levin_f"]))
        for x in integrand_points
        if "analytic_Levin_f" in x
    ]

    abs_integrand_x, abs_integrand_y = zip(*abs_integrand_points)
    abs_analytic_x, abs_analytic_y = zip(*abs_analytic_points)

    abs_Levin_f_x, abs_Levin_f_y = zip(*abs_Levin_f_points)
    abs_analytic_Levin_f_x, abs_analytic_Levin_f_y = zip(*abs_analytic_Levin_f_points)

    sns.set_theme()

    if len(abs_integrand_x) > 0 and (
        any(y is not None and y > 0 for y in abs_integrand_y)
        or any(y is not None and y > 0 for y in abs_analytic_y)
    ):
        fig = plt.figure()
        ax = plt.gca()

        ax.plot(
            abs_integrand_x,
            abs_integrand_y,
            label="Numeric",
            color="r",
            linestyle="solid",
        )
        ax.plot(
            abs_analytic_x,
            abs_analytic_y,
            label="Analytic",
            color="b",
            linestyle=LOOSE_DASHED,
        )

        add_z_labels(ax, GkPolicy, k_exit, "$k$")
        add_GkSource_plot_labels(ax, Gk, GkPolicy)

        set_loglog_axes(ax)

        fig_path = (
            base_path
            / f"plots/k={k_exit.k.k_inv_Mpc:.5g}-q={q_exit.k.k_inv_Mpc:.5g}-r={r_exit.k.k_inv_Mpc:.5g}-k-serial={k_exit.store_id}-q-serial={q_exit.store_id}-r-serial={r_exit.store_id}/integrand.pdf"
        )
        fig_path.parents[0].mkdir(exist_ok=True, parents=True)
        fig.savefig(fig_path)

        ax.set_xlim(
            int(round(k_exit.z_exit_suph_e5 + 0.5, 0)),
            int(round(0.85 * k_exit.z_exit_subh_e5 + 0.5, 0)),
        )

        fig_path = (
            base_path
            / f"plots/k={k_exit.k.k_inv_Mpc:.5g}-q={q_exit.k.k_inv_Mpc:.5g}-r={r_exit.k.k_inv_Mpc:.5g}-k-serial={k_exit.store_id}-q-serial={q_exit.store_id}-r-serial={r_exit.store_id}/integrand_reentry_zoom.pdf"
        )
        fig_path.parents[0].mkdir(exist_ok=True, parents=True)
        fig.savefig(fig_path)

        plt.close()

    if len(abs_Levin_f_x) > 0 and (
        any(y is not None and y > 0 for y in abs_Levin_f_y)
        or any(y is not None and y > 0 for y in abs_analytic_Levin_f_y)
    ):
        fig = plt.figure()
        ax = plt.gca()

        ax.plot(
            abs_Levin_f_x,
            abs_Levin_f_y,
            label="Numeric",
            color="r",
            linestyle="solid",
        )
        ax.plot(
            abs_analytic_Levin_f_x,
            abs_analytic_Levin_f_y,
            label="Analytic",
            color="b",
            linestyle=LOOSE_DASHED,
        )

        add_z_labels(ax, GkPolicy, k_exit, "$k$")
        add_GkSource_plot_labels(ax, Gk, GkPolicy, model_label)

        set_loglog_axes(ax)

        fig_path = (
            base_path
            / f"plots/k={k_exit.k.k_inv_Mpc:.5g}-q={q_exit.k.k_inv_Mpc:.5g}-r={r_exit.k.k_inv_Mpc:.5g}-k-serial={k_exit.store_id}-q-serial={q_exit.store_id}-r-serial={r_exit.store_id}/Levin_function.pdf"
        )
        fig_path.parents[0].mkdir(exist_ok=True, parents=True)
        fig.savefig(fig_path)

        plt.close()

    z_source_column = [x["z"].z for x in integrand_points]
    integrand_column = [x["integrand"] for x in integrand_points]
    analytic_column = [x["analytic_integrand"] for x in integrand_points]
    Levin_f_column = [
        x["Levin_f"] if hasattr(x, "Levin_f") else None for x in integrand_points
    ]
    analytic_Levin_f_column = [
        x["analytic_Levin_f"] if hasattr(x, "analytic_Levin_f") else None
        for x in integrand_points
    ]

    csv_path = (
        base_path
        / f"csv/k={k_exit.k.k_inv_Mpc:.5g}-q={q_exit.k.k_inv_Mpc:.5g}-r={r_exit.k.k_inv_Mpc:.5g}-k-serial={k_exit.store_id}-q-serial={q_exit.store_id}-r-serial={r_exit.store_id}/integrand.csv"
    )
    csv_path.parents[0].mkdir(exist_ok=True, parents=True)
    df = pd.DataFrame.from_dict(
        {
            "z_source": z_source_column,
            "integrand": integrand_column,
            "analytic_integrand": analytic_column,
            "Levin_f": Levin_f_column,
            "analytic_Levin_f": analytic_Levin_f_column,
        }
    )
    df.sort_values(by="z_source", ascending=False, inplace=True, ignore_index=True)
    df.to_csv(csv_path, header=True, index=False)


@ray.remote
def plot_Gk(
    model_label: str,
    k_exit: wavenumber_exit_time,
    q_exit: wavenumber_exit_time,
    r_exit: wavenumber_exit_time,
    model_proxy: ModelProxy,
    GkPolicy: GkSourcePolicyData,
):
    if not GkPolicy.available:
        print(f"** GkPolicy not available")
        return

    Gk: GkSource = GkPolicy._source_proxy.get()
    if not Gk.available:
        print(f"** GkSource not available")
        return

    model: BackgroundModel = model_proxy.get()

    base_path = Path(args.output).resolve()
    base_path = base_path / f"{model_label}"

    values: List[GkSourceValue] = Gk.values

    functions: GkSourceFunctions = GkPolicy.functions

    num_max_z = None
    num_min_z = None
    WKB_max_z = None
    WKB_min_z = None

    num_region = functions.numeric_region
    if num_region is not None:
        num_max_z, num_min_z = num_region

    WKB_region = functions.WKB_region
    if WKB_region is not None:
        WKB_max_z, WKB_min_z = WKB_region

    if num_region is not None:
        numeric_points = [
            value for value in values if num_max_z >= value.z_source.z >= num_min_z
        ]
    else:
        numeric_points = []

    if WKB_region is not None:
        WKB_points = [
            value for value in values if WKB_max_z >= value.z_source.z >= WKB_min_z
        ]
    else:
        WKB_points = []

    abs_G_points = [
        (
            value.z_source.z,
            safe_div(
                safe_fabs(value.numeric.G),
                (1.0 + value.z_source.z)
                * model.functions.Hubble(value.z_source.z) ** 2,
            ),
        )
        for value in values
    ]
    abs_G_WKB_points = [
        (
            value.z_source.z,
            safe_div(
                safe_fabs(value.WKB.G_WKB),
                (1.0 + value.z_source.z)
                * model.functions.Hubble(value.z_source.z) ** 2,
            ),
        )
        for value in values
    ]
    abs_G_spline_points = [
        (
            value.z_source.z,
            safe_div(
                safe_fabs(functions.numeric_Gk(value.z_source.z)),
                (1.0 + value.z_source.z)
                * model.functions.Hubble(value.z_source.z) ** 2,
            ),
        )
        for value in numeric_points
    ]
    abs_G_WKB_spline_points = [
        (
            value.z_source.z,
            safe_div(
                safe_fabs(functions.WKB_Gk(value.z_source.z)),
                (1.0 + value.z_source.z)
                * model.functions.Hubble(value.z_source.z) ** 2,
            ),
        )
        for value in WKB_points
    ]
    abs_analytic_G_rad_points = [
        (
            value.z_source.z,
            safe_div(
                safe_fabs(value.analytic_G_rad),
                (1.0 + value.z_source.z)
                * model.functions.Hubble(value.z_source.z) ** 2,
            ),
        )
        for value in values
    ]
    # the constant-w form only where it is finite and within ANALYTIC_PLOT_DECADES of this plot's
    # |G|: outside 1 + 3w > 0 it is astronomically large and breaks the log axis (prompts/handover
    # prompt 09)
    abs_analytic_G_w_points = sensible_log_points(
        [
            (
                value.z_source.z,
                safe_div(
                    safe_fabs(value.analytic_G_w),
                    (1.0 + value.z_source.z)
                    * model.functions.Hubble(value.z_source.z) ** 2,
                ),
            )
            for value in values
        ],
        [y for _, y in abs_G_points] + [y for _, y in abs_G_WKB_points],
    )

    abs_G_x, abs_G_y = zip(*abs_G_points)
    abs_G_WKB_x, abs_G_WKB_y = zip(*abs_G_WKB_points)
    abs_analytic_G_rad_x, abs_analytic_G_rad_y = zip(*abs_analytic_G_rad_points)
    abs_analytic_G_w_x, abs_analytic_G_w_y = (
        zip(*abs_analytic_G_w_points) if len(abs_analytic_G_w_points) > 0 else ([], [])
    )

    abs_G_spline_x, abs_G_spline_y = (
        zip(*abs_G_spline_points) if len(abs_G_spline_points) > 0 else ([], [])
    )
    abs_G_WKB_spline_x, abs_G_WKB_spline_y = (
        zip(*abs_G_WKB_spline_points) if len(abs_G_WKB_spline_points) > 0 else ([], [])
    )

    z_response = Gk.z_response

    sns.set_theme()

    if len(abs_G_x) > 0 and (
        any(y is not None and y > 0 for y in abs_G_y)
        or any(y is not None and y > 0 for y in abs_G_WKB_y)
        or any(y is not None and y > 0 for y in abs_analytic_G_rad_y)
        or any(y is not None and y > 0 for y in abs_analytic_G_w_y)
        or any(y is not None and y > 0 for y in abs_G_spline_y)
        or any(y is not None and y > 0 for y in abs_G_WKB_spline_y)
    ):
        fig = plt.figure()
        ax = plt.gca()

        ax.plot(
            abs_G_x,
            abs_G_y,
            label="Numeric $G_k$",
            color="r",
            linestyle="solid",
        )
        ax.plot(
            abs_G_WKB_x,
            abs_G_WKB_y,
            label="WKB $G_k$",
            color="b",
            linestyle="solid",
        )
        ax.plot(
            abs_analytic_G_rad_x,
            abs_analytic_G_rad_y,
            label="Analytic $G_k$ [radiation]",
            color="g",
            linestyle=LOOSE_DASHED,
        )
        # the w(z) form under its own label, and only where it has points: GkSource stores no
        # analytic_G_w column, so a GkSource read from a store carries None and the series is
        # empty (`[09-two-readers-plot-the-radiation-form-under-the-w-label]`); until
        # 2026-12-17 this plotted the radiation form a second time under this label
        if len(abs_analytic_G_w_x) > 0:
            ax.plot(
                abs_analytic_G_w_x,
                abs_analytic_G_w_y,
                label="Analytic $G_k$ [$w=w(z)$]",
                color="b",
                linestyle=LOOSE_DASHED,
            )
        ax.plot(
            abs_G_spline_x,
            abs_G_spline_y,
            label="Spline $G_k$",
            color="r",
            linestyle=LOOSE_DOTTED,
        )
        ax.plot(
            abs_G_WKB_spline_x,
            abs_G_WKB_spline_y,
            label="Spline WKB $G_k$",
            color="b",
            linestyle=LOOSE_DOTTED,
        )

        add_z_labels(ax, GkPolicy, k_exit, "$k$")
        add_GkSource_plot_labels(ax, Gk, GkPolicy, model_label)

        ax.set_xlabel("source redshift $z$")
        ax.set_ylabel("$G_k(z, z') / [(1+z') H(z')^2 ]$")

        set_loglog_axes(ax)

        fig_path = (
            base_path
            / f"plots/k={k_exit.k.k_inv_Mpc:.5g}-q={q_exit.k.k_inv_Mpc:.5g}-r={r_exit.k.k_inv_Mpc:.5g}-k-serial={k_exit.store_id}-q-serial={q_exit.store_id}-r-serial={r_exit.store_id}/GkSource.pdf"
        )
        fig_path.parents[0].mkdir(exist_ok=True, parents=True)
        fig.savefig(fig_path)

        if z_response.z <= k_exit.z_exit_suph_e3:
            ax.set_xlim(
                int(round(k_exit.z_exit_suph_e5 + 0.5, 0)),
                int(round(0.85 * k_exit.z_exit_subh_e5 + 0.5, 0)),
            )

            fig_path = (
                base_path
                / f"plots/k={k_exit.k.k_inv_Mpc:.5g}-q={q_exit.k.k_inv_Mpc:.5g}-r={r_exit.k.k_inv_Mpc:.5g}-k-serial={k_exit.store_id}-q-serial={q_exit.store_id}-r-serial={r_exit.store_id}/GkSource-reentry-zoom.pdf"
            )
            fig_path.parents[0].mkdir(exist_ok=True, parents=True)
            fig.savefig(fig_path)

        plt.close()

    z_source_column = [value.z_source.z for value in values]
    G_column = [value.numeric.G for value in values]
    Gprime_column = [value.numeric.Gprime for value in values]
    G_WKB_column = [value.WKB.G_WKB for value in values]
    theta_div_2pi_column = [value.WKB.theta_div_2pi for value in values]
    theta_mod_2pi_column = [value.WKB.theta_mod_2pi for value in values]
    theta_column = [value.WKB.theta for value in values]
    H_ratio_column = [value.WKB.H_ratio for value in values]
    sin_coeff_column = [value.WKB.sin_coeff for value in values]
    cos_coeff_column = [value.WKB.cos_coeff for value in values]
    omega_WKB_sq_column = [value.omega_WKB_sq for value in values]
    WKB_criterion_column = [value.WKB_criterion for value in values]
    analytic_G_column = [value.analytic_G_rad for value in values]
    analytic_Gprime_column = [value.analytic_Gprime_rad for value in values]

    csv_path = (
        base_path
        / f"csv/k={k_exit.k.k_inv_Mpc:.5g}-q={q_exit.k.k_inv_Mpc:.5g}-r={r_exit.k.k_inv_Mpc:.5g}-k-serial={k_exit.store_id}-q-serial={q_exit.store_id}-r-serial={r_exit.store_id}/GkSource.csv"
    )
    csv_path.parents[0].mkdir(exist_ok=True, parents=True)
    df = pd.DataFrame.from_dict(
        {
            "z_source": z_source_column,
            "G": G_column,
            "Gprime": Gprime_column,
            "G_WKB": G_WKB_column,
            "theta_div_2pi": theta_div_2pi_column,
            "theta_mod_2pi": theta_mod_2pi_column,
            "theta": theta_column,
            "H_ratio": H_ratio_column,
            "sin_coeff": sin_coeff_column,
            "cos_coeff": cos_coeff_column,
            "omega_WKB_sq": omega_WKB_sq_column,
            "WKB_criterion": WKB_criterion_column,
            "analytic_G_rad": analytic_G_column,
            "analytic_Gprime_rad": analytic_Gprime_column,
        }
    )
    df.sort_values(by="z_source", ascending=False, inplace=True, ignore_index=True)
    df.to_csv(csv_path, header=True, index=False)


@ray.remote
def plot_tensor_source(
    model_label: str,
    k_exit: wavenumber_exit_time,
    q_exit: wavenumber_exit_time,
    r_exit: wavenumber_exit_time,
    policy: GkSourcePolicyData,
    source: QuadSource,
):
    base_path = Path(args.output).resolve()
    base_path = base_path / f"{model_label}"

    sns.set_theme()

    values: List[QuadSourceValue] = source.values
    functions: QuadSourceFunctions = source.functions

    abs_source_points = [(value.z.z, safe_fabs(value.source)) for value in values]
    abs_analytic_rad_points = [
        (value.z.z, safe_fabs(value.analytic_source_rad)) for value in values
    ]

    abs_source_x, abs_source_y = zip(*abs_source_points)
    abs_analytic_rad_x, abs_analytic_rad_y = zip(*abs_analytic_rad_points)

    abs_spline_y = [fabs(functions.source(z)) for z in abs_source_x]

    if len(abs_source_x) > 0 and (
        any(y is not None and y > 0 for y in abs_source_y)
        or any(y is not None and y > 0 for y in abs_analytic_rad_y)
    ):
        fig = plt.figure()
        ax = plt.gca()

        ax.plot(abs_source_x, abs_source_y, label="Numeric")
        ax.plot(
            abs_analytic_rad_x,
            abs_analytic_rad_y,
            label="Analytic [radiation]",
            linestyle=LOOSE_DASHED,
        )
        ax.plot(abs_source_x, abs_spline_y, label="Spline")

        add_z_labels(ax, policy, q_exit, "$q$")
        add_k_labels(ax, k_exit, q_exit, r_exit)

        ax.set_xlabel("source redshift $z$")
        ax.set_ylabel("$T_k(z)$")

        set_loglog_axes(ax)

        fig_path = (
            base_path
            / f"plots/k={k_exit.k.k_inv_Mpc:.5g}-q={q_exit.k.k_inv_Mpc:.5g}-r={r_exit.k.k_inv_Mpc:.5g}-k-serial={k_exit.store_id}-q-serial={q_exit.store_id}-r-serial={r_exit.store_id}/quad_source.pdf"
        )
        fig_path.parents[0].mkdir(exist_ok=True, parents=True)
        fig.savefig(fig_path)

        ax.set_xlim(
            int(round(q_exit.z_exit_suph_e3 + 0.5, 0)),
            int(round(0.85 * q_exit.z_exit_subh_e5 + 0.5, 0)),
        )

        fig_path = (
            base_path
            / f"plots/k={k_exit.k.k_inv_Mpc:.5g}-q={q_exit.k.k_inv_Mpc:.5g}-r={r_exit.k.k_inv_Mpc:.5g}-k-serial={k_exit.store_id}-q-serial={q_exit.store_id}-r-serial={r_exit.store_id}/quad_source_q_reentry_zoom.pdf"
        )
        fig_path.parents[0].mkdir(exist_ok=True, parents=True)
        fig.savefig(fig_path)

        if q_exit.store_id != r_exit.store_id:
            plt.close()

            fig = plt.figure()
            ax = plt.gca()

            ax.plot(abs_source_x, abs_source_y, label="Numeric")
            ax.plot(
                abs_analytic_rad_x,
                abs_analytic_rad_y,
                label="Analytic [radiation]",
                linestyle=LOOSE_DASHED,
            )
            ax.plot(abs_source_x, abs_spline_y, label="Spline")

            ax.set_xlim(
                int(round(r_exit.z_exit_suph_e3 + 0.5, 0)),
                int(round(0.85 * r_exit.z_exit_subh_e5 + 0.5, 0)),
            )

            add_z_labels(ax, policy, r_exit, "$r$")
            add_k_labels(ax, k_exit, q_exit, r_exit)

            ax.set_xlabel("source redshift $z$")
            ax.set_ylabel("$T_k(z)$")

            set_loglog_axes(ax)

            fig_path = (
                base_path
                / f"plots/k={k_exit.k.k_inv_Mpc:.5g}-q={q_exit.k.k_inv_Mpc:.5g}-r={r_exit.k.k_inv_Mpc:.5g}-k-serial={k_exit.store_id}-q-serial={q_exit.store_id}-r-serial={r_exit.store_id}/quad_source_r_reentry_zoom.pdf"
            )
            fig_path.parents[0].mkdir(exist_ok=True, parents=True)
            fig.savefig(fig_path)

        plt.close()

    z_column = [value.z.z for value in values]
    source_column = [value.source for value in values]
    undiff_column = [value.undiff for value in values]
    diff_column = [value.diff for value in values]
    analytic_source_rad_column = [value.analytic_source_rad for value in values]
    analytic_undiff_rad_column = [value.analytic_undiff_rad for value in values]
    analytic_diff_rad_column = [value.analytic_diff_rad for value in values]
    analytic_source_w_column = [value.analytic_source_w for value in values]
    analytic_undiff_w_column = [value.analytic_undiff_w for value in values]
    analytic_diff_w_column = [value.analytic_diff_w for value in values]
    source_spline = [functions.source(z) for z in z_column]
    spline_diff = [source_spline[i] - source_column[i] for i in range(len(z_column))]
    spline_err = [spline_diff[i] / source_column[i] for i in range(len(z_column))]

    csv_path = (
        base_path
        / f"csv/k={k_exit.k.k_inv_Mpc:.5g}-q={q_exit.k.k_inv_Mpc:.5g}-r={r_exit.k.k_inv_Mpc:.5g}-k-serial={k_exit.store_id}-q-serial={q_exit.store_id}-r-serial={r_exit.store_id}/quad_source.csv"
    )
    csv_path.parents[0].mkdir(exist_ok=True, parents=True)
    df = pd.DataFrame.from_dict(
        {
            "z": z_column,
            "source": source_column,
            "undiff": undiff_column,
            "diff": diff_column,
            "analytic_source_rad": analytic_source_rad_column,
            "analytic_undiff_rad": analytic_undiff_rad_column,
            "analytic_diff_rad": analytic_diff_rad_column,
            "analytic_source_w": analytic_source_w_column,
            "analytic_undiff_w": analytic_undiff_w_column,
            "analytic_diff_w": analytic_diff_w_column,
            "source_spline": source_spline,
            "spline_diff": spline_diff,
            "spline_err": spline_err,
        }
    )
    df.sort_values(by="z", ascending=False, inplace=True, ignore_index=True)
    df.to_csv(csv_path, header=True, index=False)


def find_QuadSource_policy(pool):
    """
    The QuadSourcePolicy that main.py keys every QuadSourceIntegral on (prompts/
    datastore-integrity, prompt 08): the "1.5" policy, named by config.defaults'
    DEFAULT_QUADSOURCE_POLICY_1PT5, which main.py creates it from.

    It is looked up with read_table, never object_get. object_get on a replicated class inserts a
    row when none matches, and commits an in-flight record on the primary before the call whether
    or not one does, so a reader that used it could write to the store it reads. read_table reads
    one shard and writes nothing, so this refuses without leaving a trace.

    Refuses if the store holds no such policy (naming the parameters: a store main.py did not
    build this way cannot be read) or more than one (naming their serials).
    """
    params = DEFAULT_QUADSOURCE_POLICY_1PT5
    found = ray.get(
        pool.read_table(
            "QuadSourcePolicy",
            Levin_threshold=params["Levin_threshold"],
            numeric_policy=params["numeric_policy"],
        )
    )

    if len(found) == 0:
        raise RuntimeError(
            f"extract_QuadSourceIntegral_data: this datastore holds no QuadSourcePolicy with "
            f'Levin_threshold={params["Levin_threshold"]} and '
            f'numeric_policy="{params["numeric_policy"]}", the policy main.py keys every '
            f"QuadSourceIntegral on, so there are no QuadSourceIntegral rows for this script to "
            f"read. It does not create one."
        )

    if len(found) > 1:
        serials = ", ".join(str(policy.store_id) for policy in found)
        raise RuntimeError(
            f"extract_QuadSourceIntegral_data: this datastore holds {len(found)} QuadSourcePolicy "
            f"rows with Levin_threshold={params['Levin_threshold']} and "
            f'numeric_policy="{params["numeric_policy"]}" (serials {serials}), and it is not '
            f"possible to say which one the QuadSourceIntegral rows are keyed on."
        )

    return found[0]


def run_pipeline(model_data):
    model_label = model_data["label"]
    model_cosmology = model_data["cosmology"]

    print(f"\n>> RUNNING PIPELINE FOR MODEL {model_label}")

    # build absolute and relative tolerances
    # build the tolerances this script's lookups are keyed on. Prompt 05a of
    # prompts/tolerance-convergence decoupled them: wavenumber_exit_time, GkNumericIntegration
    # and TkNumericIntegration each carry a pair of their own, measured on their own terms. A
    # reader that queries under another target's constant does not raise -- it simply fails to
    # match the row main.py wrote, which is how
    # [02-extract-tkwkb-queries-tk-numeric-under-the-shared-atol] survived unnoticed.
    hexit_atol, hexit_rtol, quad_atol, quad_rtol = ray.get(
        [
            pool.object_get("tolerance", tol=DEFAULT_HEXIT_ABS_TOLERANCE),
            pool.object_get("tolerance", tol=DEFAULT_HEXIT_REL_TOLERANCE),
            pool.object_get("tolerance", tol=DEFAULT_QUADRATURE_ATOL),
            pool.object_get("tolerance", tol=DEFAULT_QUADRATURE_RTOL),
        ]
    )

    # read in the model instance, which will tell us which z-sample points to use
    model: BackgroundModel = ray.get(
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

    # array of k-modes matching the SOURCE and RESPONSE k-grids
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

    # choose a subsample of the RESPONSE k modes
    k_subsample: List[wavenumber_exit_time] = sample(
        list(response_k_exit_times),
        k=int(round(0.4 * len(response_k_exit_times) + 0.5, 0)),
    )

    qs_range = list(itertools.combinations_with_replacement(source_k_exit_times, 2))
    qs_subsample: List[Tuple[wavenumber_exit_time, wavenumber_exit_time]] = sample(
        qs_range,
        k=int(round(0.4 * len(qs_range) + 0.5, 0)),
    )

    z_source_array = ray.get(
        pool.read_table("redshift", is_source=True, model_proxy=model_proxy)
    )
    z_source_sample = redshift_array(z_array=z_source_array)

    z_response_array = ray.get(
        pool.read_table("redshift", is_response=True, model_proxy=model_proxy)
    )
    z_response_sample = redshift_array(z_array=z_response_array)

    # choose a subsample of RESPONSE redshifts
    # z_subsample: List[redshift] = sample(
    #     list(z_response_sample), k=int(round(0.12 * len(z_response_sample) + 0.5, 0))
    # )

    z_source_integral_max_z = z_source_sample[10]
    z_source_integral_response_sample = z_response_sample.truncate(
        z_source_integral_max_z, keep="lower-strict"
    )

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

    # a QuadSourceIntegral is keyed on its QuadSourcePolicy (prompts/datastore-integrity, prompt
    # 08). The parameters come from config.defaults, as main.py's do, and the row is found
    # without being created
    QuadSource_policy_1pt5 = find_QuadSource_policy(pool)

    # the same integrals at constant w, for comparison. main.py computes them only when it is asked
    # to, so there may be none. They are read once for each k, and each plot is handed those of its
    # (q, r). The shard key is the wavenumber and not its exit time: it replaces the payload's k, and
    # read_batch filters on that k's store_id, which is a wavenumber's
    constant_w_batches = ray.get(
        [
            pool.object_read_batch(
                ObjectClass="ConstantWSourceIntegral",
                shard_key={"k": k_exit.k},
                model=model_proxy,
                b=DEFAULT_CONSTANT_W_B,
                atol=quad_atol,
                rtol=quad_rtol,
                tags=run_selection.tags,
            )
            for k_exit in k_subsample
        ]
    )
    constant_w_rows = {}
    for batch in constant_w_batches:
        for obj in batch:
            constant_w_rows.setdefault(
                (obj.k.store_id, obj.q.store_id, obj.r.store_id), []
            ).append(obj)
    if len(constant_w_rows) == 0:
        print(
            f"   @@ {model_label}: no ConstantWSourceIntegral rows were found, so no constant-w curve is drawn"
        )

    def build_plot_QuadSourceIntegral_work(item):
        k_exit, qr_pair = item
        q_exit, r_exit = qr_pair

        k_exit: wavenumber_exit_time
        q_exit: wavenumber_exit_time
        r_exit: wavenumber_exit_time

        # a QuadSourceIntegral is keyed on the six stored rows it is computed from
        # (prompts/datastore-integrity, prompt 09c). This script holds only physical labels, so it
        # names none of them: read_batch hands back each row's parents, and
        # plot_QuadSourceIntegral refuses more than one row at a z_response, naming them (D1)
        Integral_ref: ObjectRef = pool.object_read_batch(
            ObjectClass="QuadSourceIntegral",
            shard_key={"k": k_exit},
            model=model_proxy,
            policy=GkSource_policy_1pt5,
            quad_policy=QuadSource_policy_1pt5,
            k=k_exit,
            q=q_exit,
            r=r_exit,
            z_response=None,
            z_source_max=None,
            atol=quad_atol,
            rtol=quad_rtol,
            tags=run_selection.tags,
        )

        # a GkSource is keyed on the Gk rows it is assembled from (prompts/datastore-integrity,
        # prompt 09b); this script holds only physical labels, so it asks for the reader mode,
        # which refuses more than one stored match
        GkSource_ref: ObjectRef = pool.object_get(
            "GkSource",
            model=model_proxy,
            k=k_exit,
            z_response=z_source_integral_response_sample.min,
            z_sample=None,
            labels_only=True,
            tags=run_selection.tags,
        )
        GkSource = ray.get(GkSource_ref)
        GkSource_proxy = GkSourceProxy(GkSource)

        Policy_ref: ObjectRef = pool.object_get(
            "GkSourcePolicyData",
            source=GkSource_proxy,
            policy=GkSource_policy_1pt5,
            k=k_exit,
        )

        # a QuadSource is keyed on the two TkNumericIntegrations it is computed from
        # (prompts/datastore-integrity, prompt 09a); this script holds only physical labels, so it
        # asks for the reader mode, which refuses more than one stored match
        Tsource_ref = pool.object_get(
            "QuadSource",
            model=model_proxy,
            z_sample=None,
            q=q_exit,
            r=r_exit,
            labels_only=True,
            tags=run_selection.tags,
        )

        return [
            plot_QuadSourceIntegral.remote(
                model_label,
                k_exit,
                q_exit,
                r_exit,
                Policy_ref,
                Integral_ref,
                constant_w_rows.get(
                    (k_exit.k.store_id, q_exit.k.store_id, r_exit.k.store_id), []
                ),
            ),
            plot_QuadSourceIntegrand.remote(
                model_label,
                k_exit,
                q_exit,
                r_exit,
                model_proxy,
                Policy_ref,
                Tsource_ref,
                z_source_integral_max_z,
            ),
            plot_Gk.remote(
                model_label, k_exit, q_exit, r_exit, model_proxy, Policy_ref
            ),
            plot_tensor_source.remote(
                model_label, k_exit, q_exit, r_exit, Policy_ref, Tsource_ref
            ),
        ]

    work_grid = itertools.product(k_subsample, qs_subsample)

    work_queue = RayWorkPool(
        pool,
        work_grid,
        task_builder=build_plot_QuadSourceIntegral_work,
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
        title="GENERATING QuadSourceIntegral DATA PRODUCTS",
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
    job_name="extract_QuadSourceIntegral_data",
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
