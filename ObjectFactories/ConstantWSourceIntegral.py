import json
from typing import Optional, List

import sqlalchemy as sqla
from sqlalchemy import and_
from sqlalchemy.exc import MultipleResultsFound

from ComputeTargets import ConstantWSourceIntegral
from ComputeTargets.BackgroundModel import ModelProxy
from CosmologyConcepts import wavenumber, redshift
from datastorekit.SQL.factory_base import SQLAFactoryBase
from MetadataConcepts import store_tag, tolerance
from config.defaults import DEFAULT_STRING_LENGTH


class sqla_ConstantWSourceIntegralTagAssociation_factory(SQLAFactoryBase):
    def __init__(self):
        pass

    @staticmethod
    def register():
        return {
            "serial": False,
            "version": False,
            "stepping": False,
            "timestamp": True,
            "columns": [
                sqla.Column(
                    "parent_serial",
                    sqla.Integer,
                    sqla.ForeignKey("ConstantWSourceIntegral.serial"),
                    index=True,
                    nullable=False,
                    primary_key=True,
                ),
                sqla.Column(
                    "tag_serial",
                    sqla.Integer,
                    sqla.ForeignKey("store_tag.serial"),
                    index=True,
                    nullable=False,
                    primary_key=True,
                ),
            ],
        }

    @staticmethod
    def build(payload, conn, table, inserter, tables, inserters):
        raise NotImplementedError

    @staticmethod
    def add_tag(conn, inserter, source: ConstantWSourceIntegral, tag: store_tag):
        inserter(
            conn,
            {
                "parent_serial": source.store_id,
                "tag_serial": tag.store_id,
            },
        )

    @staticmethod
    def remove_tag(conn, table, source: ConstantWSourceIntegral, tag: store_tag):
        conn.execute(
            sqla.delete(table).where(
                and_(
                    table.c.parent_serial == source.store_id,
                    table.c.tag_serial == tag.store_id,
                )
            )
        )


class sqla_ConstantWSourceIntegral_factory(SQLAFactoryBase):
    #: columns whose values depend on when or where the row was computed, not on what was computed:
    #: the label holds a date, and the other is a wall-clock timing. tools/store_value_diff.py
    #: reports their differences apart from the computed values'
    VOLATILE_COLUMNS = ("label", "compute_time")
    #: keys of a JSON column (metadata) whose values are volatile in the same sense
    VOLATILE_JSON_KEYS = ("compute_time", "elapsed")

    def __init__(self):
        pass

    @staticmethod
    def register():
        return {
            "version": True,
            "stepping": False,
            "timestamp": True,
            "validate_on_startup": False,
            "columns": [
                sqla.Column("label", sqla.String(DEFAULT_STRING_LENGTH)),
                sqla.Column(
                    "model_serial",
                    sqla.Integer,
                    sqla.ForeignKey("BackgroundModel.serial"),
                    index=True,
                    nullable=False,
                ),
                # the constant equation of state, w = (1-b)/(3(1+b)). Part of the key, and matched
                # exactly: two values that differ are two calculations
                sqla.Column("b", sqla.Float(64), nullable=False),
                # wavenumbers, not exit times: the calculation reads no exit time, so a row must not
                # be lost when the tolerance of one changes (ComputeTargets/ConstantWSourceIntegral.py)
                sqla.Column(
                    "k_wavenumber_serial",
                    sqla.Integer,
                    sqla.ForeignKey("wavenumber.serial"),
                    index=True,
                    nullable=False,
                ),
                sqla.Column(
                    "q_wavenumber_serial",
                    sqla.Integer,
                    sqla.ForeignKey("wavenumber.serial"),
                    index=True,
                    nullable=False,
                ),
                sqla.Column(
                    "r_wavenumber_serial",
                    sqla.Integer,
                    sqla.ForeignKey("wavenumber.serial"),
                    index=True,
                    nullable=False,
                ),
                sqla.Column(
                    "z_response_serial",
                    sqla.Integer,
                    sqla.ForeignKey("redshift.serial"),
                    index=True,
                    nullable=False,
                ),
                sqla.Column(
                    "z_source_max_serial",
                    sqla.Integer,
                    sqla.ForeignKey("redshift.serial"),
                    index=True,
                    nullable=False,
                ),
                sqla.Column(
                    "atol_serial",
                    sqla.Integer,
                    sqla.ForeignKey("tolerance.serial"),
                    index=True,
                    nullable=False,
                ),
                sqla.Column(
                    "rtol_serial",
                    sqla.Integer,
                    sqla.ForeignKey("tolerance.serial"),
                    index=True,
                    nullable=False,
                ),
                sqla.Column("value", sqla.Float(64), nullable=False),
                sqla.Column("abserr", sqla.Float(64), nullable=True),
                sqla.Column("converged", sqla.Boolean, nullable=True),
                sqla.Column("eta_source_max", sqla.Float(64), nullable=True),
                sqla.Column("eta_response", sqla.Float(64), nullable=True),
                sqla.Column("compute_time", sqla.Float(64), nullable=True),
                sqla.Column(
                    "metadata", sqla.String(DEFAULT_STRING_LENGTH), nullable=True
                ),
            ],
        }

    @staticmethod
    def build(payload, conn, table, inserter, tables, inserters):
        model_proxy: ModelProxy = payload["model"]
        b: float = payload["b"]

        k: wavenumber = payload["k"]
        q: wavenumber = payload["q"]
        r: wavenumber = payload["r"]
        z_response: redshift = payload["z_response"]
        z_source_max: redshift = payload["z_source_max"]

        atol: tolerance = payload["atol"]
        rtol: tolerance = payload["rtol"]

        label: Optional[str] = payload.get("label", None)
        tags: List[store_tag] = payload.get("tags", [])

        tag_table = tables["ConstantWSourceIntegral_tags"]

        query = sqla.select(
            table.c.serial,
            table.c.label,
            table.c.value,
            table.c.abserr,
            table.c.converged,
            table.c.eta_source_max,
            table.c.eta_response,
            table.c.compute_time,
            table.c.metadata,
        ).filter(
            table.c.model_serial == model_proxy.store_id,
            table.c.b == b,
            table.c.k_wavenumber_serial == k.store_id,
            table.c.q_wavenumber_serial == q.store_id,
            table.c.r_wavenumber_serial == r.store_id,
            table.c.z_response_serial == z_response.store_id,
            table.c.z_source_max_serial == z_source_max.store_id,
            table.c.atol_serial == atol.store_id,
            table.c.rtol_serial == rtol.store_id,
        )

        # require that the queried calculation has any specified tags
        count = 0
        for tag in tags:
            tag: store_tag
            tab = tag_table.alias(f"tag_{count}")
            count += 1
            query = query.join(
                tab,
                and_(
                    tab.c.parent_serial == table.c.serial,
                    tab.c.tag_serial == tag.store_id,
                ),
            )

        try:
            row_data = conn.execute(query).one_or_none()
        except MultipleResultsFound as e:
            print(
                f"!! ConstantWSourceIntegral.build(): multiple results found when querying for ConstantWSourceIntegral (b={b:.5g} | k={k.k_inv_Mpc:.5g}/Mpc, store_id={k.store_id} | q={q.k_inv_Mpc:.5g}/Mpc, store_id={q.store_id} | r={r.k_inv_Mpc:.5g}/Mpc, store_id={r.store_id})"
            )
            raise e

        if row_data is None:
            return ConstantWSourceIntegral(
                payload=None,
                model=model_proxy,
                b=b,
                k=k,
                q=q,
                r=r,
                z_response=z_response,
                z_source_max=z_source_max,
                atol=atol,
                rtol=rtol,
                label=label,
                tags=tags,
            )

        obj = ConstantWSourceIntegral(
            payload={
                "store_id": row_data.serial,
                "value": row_data.value,
                "abserr": row_data.abserr,
                "converged": row_data.converged,
                "eta_source_max": row_data.eta_source_max,
                "eta_response": row_data.eta_response,
                "compute_time": row_data.compute_time,
                "metadata": (
                    json.loads(row_data.metadata)
                    if row_data.metadata is not None
                    else None
                ),
            },
            model=model_proxy,
            b=b,
            k=k,
            q=q,
            r=r,
            z_response=z_response,
            z_source_max=z_source_max,
            atol=atol,
            rtol=rtol,
            label=row_data.label,
            tags=tags,
        )
        obj._deserialized = True
        return obj

    @staticmethod
    def store(
        obj: ConstantWSourceIntegral,
        conn,
        table,
        inserter,
        tables,
        inserters,
    ):
        store_id = inserter(
            conn,
            {
                "label": obj.label,
                "model_serial": obj.model_proxy.store_id,
                "b": obj.b,
                "k_wavenumber_serial": obj.k.store_id,
                "q_wavenumber_serial": obj.q.store_id,
                "r_wavenumber_serial": obj.r.store_id,
                "z_response_serial": obj.z_response.store_id,
                "z_source_max_serial": obj.z_source_max.store_id,
                "atol_serial": obj._atol.store_id,
                "rtol_serial": obj._rtol.store_id,
                "value": obj.value,
                "abserr": obj.abserr,
                "converged": obj.converged,
                "eta_source_max": obj.eta_source_max,
                "eta_response": obj.eta_response,
                "compute_time": obj.compute_time,
                "metadata": (
                    json.dumps(obj.metadata) if obj.metadata is not None else None
                ),
            },
        )

        # set store_id on behalf of the ConstantWSourceIntegral instance
        obj._my_id = store_id

        # add any tags that have been specified
        tag_inserter = inserters["ConstantWSourceIntegral_tags"]
        for tag in obj.tags:
            sqla_ConstantWSourceIntegralTagAssociation_factory.add_tag(
                conn, tag_inserter, obj, tag
            )

        return obj

    @staticmethod
    def read_batch(payload, conn, table, tables):
        """
        Every row for one k at one b and one pair of tolerances. q, r, z_response and z_source_max
        filter the rows if they are given, and are read from the store either way.
        """
        model_proxy: ModelProxy = payload["model"]
        b: float = payload["b"]

        k: wavenumber = payload["k"]
        q: Optional[wavenumber] = payload.get("q", None)
        r: Optional[wavenumber] = payload.get("r", None)

        z_response: Optional[redshift] = payload.get("z_response", None)
        z_source_max: Optional[redshift] = payload.get("z_source_max", None)

        atol: tolerance = payload["atol"]
        rtol: tolerance = payload["rtol"]

        tags: List[store_tag] = payload.get("tags", [])

        q_tab = tables["wavenumber"].alias("q_tab")
        r_tab = tables["wavenumber"].alias("r_tab")
        z_response_tab = tables["redshift"].alias("z_resp_tab")
        z_source_max_tab = tables["redshift"].alias("z_src_max_tab")

        query = (
            sqla.select(
                table.c.serial,
                table.c.label,
                table.c.value,
                table.c.abserr,
                table.c.converged,
                table.c.eta_source_max,
                table.c.eta_response,
                table.c.compute_time,
                table.c.metadata,
                table.c.q_wavenumber_serial,
                q_tab.c.k_inv_Mpc.label("q_inv_Mpc"),
                q_tab.c.source.label("q_is_source"),
                q_tab.c.response.label("q_is_response"),
                table.c.r_wavenumber_serial,
                r_tab.c.k_inv_Mpc.label("r_inv_Mpc"),
                r_tab.c.source.label("r_is_source"),
                r_tab.c.response.label("r_is_response"),
                table.c.z_response_serial,
                z_response_tab.c.z.label("z_response"),
                z_response_tab.c.source.label("z_response_is_source"),
                z_response_tab.c.response.label("z_response_is_response"),
                table.c.z_source_max_serial,
                z_source_max_tab.c.z.label("z_source_max"),
                z_source_max_tab.c.source.label("z_source_max_is_source"),
                z_source_max_tab.c.response.label("z_source_max_is_response"),
            )
            .select_from(
                table.join(q_tab, q_tab.c.serial == table.c.q_wavenumber_serial)
                .join(r_tab, r_tab.c.serial == table.c.r_wavenumber_serial)
                .join(
                    z_response_tab,
                    z_response_tab.c.serial == table.c.z_response_serial,
                )
                .join(
                    z_source_max_tab,
                    z_source_max_tab.c.serial == table.c.z_source_max_serial,
                )
            )
            .filter(
                table.c.model_serial == model_proxy.store_id,
                table.c.b == b,
                table.c.k_wavenumber_serial == k.store_id,
                table.c.atol_serial == atol.store_id,
                table.c.rtol_serial == rtol.store_id,
            )
        )

        if q is not None:
            query = query.filter(table.c.q_wavenumber_serial == q.store_id)

        if r is not None:
            query = query.filter(table.c.r_wavenumber_serial == r.store_id)

        if z_response is not None:
            query = query.filter(table.c.z_response_serial == z_response.store_id)

        if z_source_max is not None:
            query = query.filter(table.c.z_source_max_serial == z_source_max.store_id)

        count = 0
        for tag in tags:
            tag: store_tag
            tab = tables["ConstantWSourceIntegral_tags"].alias(f"tag_{count}")
            count += 1
            query = query.join(
                tab,
                and_(
                    tab.c.parent_serial == table.c.serial,
                    tab.c.tag_serial == tag.store_id,
                ),
            )

        row_data = conn.execute(query)

        def make_object(row):
            obj = ConstantWSourceIntegral(
                payload={
                    "store_id": row.serial,
                    "value": row.value,
                    "abserr": row.abserr,
                    "converged": row.converged,
                    "eta_source_max": row.eta_source_max,
                    "eta_response": row.eta_response,
                    "compute_time": row.compute_time,
                    "metadata": (
                        json.loads(row.metadata) if row.metadata is not None else None
                    ),
                },
                model=model_proxy,
                b=b,
                k=k,
                q=wavenumber(
                    store_id=row.q_wavenumber_serial,
                    k_inv_Mpc=row.q_inv_Mpc,
                    units=model_proxy.units,
                    is_source=row.q_is_source,
                    is_response=row.q_is_response,
                ),
                r=wavenumber(
                    store_id=row.r_wavenumber_serial,
                    k_inv_Mpc=row.r_inv_Mpc,
                    units=model_proxy.units,
                    is_source=row.r_is_source,
                    is_response=row.r_is_response,
                ),
                z_response=redshift(
                    store_id=row.z_response_serial,
                    z=row.z_response,
                    is_source=row.z_response_is_source,
                    is_response=row.z_response_is_response,
                ),
                z_source_max=redshift(
                    store_id=row.z_source_max_serial,
                    z=row.z_source_max,
                    is_source=row.z_source_max_is_source,
                    is_response=row.z_source_max_is_response,
                ),
                atol=atol,
                rtol=rtol,
                label=row.label,
                tags=tags,
            )
            obj._deserialized = True
            return obj

        return [make_object(row) for row in row_data]

    @staticmethod
    def inventory_spec():
        # the physical identity of a ConstantWSourceIntegral row: what build() filters on -- the
        # model, b, the three wavenumbers, the two redshifts and the two tolerances -- with its tags.
        # It names no other computed row (ComputeTargets/ConstantWSourceIntegral.py says why)
        from datastorekit.store_inventory import InventorySpec, Parent

        return InventorySpec(
            leaves=("b",),
            parents={
                "model": Parent("model_serial", "BackgroundModel"),
                "k": Parent("k_wavenumber_serial", "wavenumber"),
                "q": Parent("q_wavenumber_serial", "wavenumber"),
                "r": Parent("r_wavenumber_serial", "wavenumber"),
                "z_response": Parent("z_response_serial", "redshift"),
                "z_source_max": Parent("z_source_max_serial", "redshift"),
                "atol": Parent("atol_serial", "tolerance"),
                "rtol": Parent("rtol_serial", "tolerance"),
            },
            tags=("ConstantWSourceIntegral_tags", "parent_serial"),
        )
