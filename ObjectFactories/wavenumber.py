from typing import Optional

import sqlalchemy as sqla
from sqlalchemy.exc import MultipleResultsFound

from CosmologyConcepts import wavenumber, wavenumber_exit_time
from CosmologyConcepts.wavenumber import (
    WAVENUMBER_EXIT_TIMES_SUPERHORIZON_EFOLDS,
    WAVENUMBER_EXIT_TIMES_SUBHORIZON_EFOLDS,
)
from datastorekit.SQL.factory_base import SQLAFactoryBase
from MetadataConcepts import tolerance
from Units.base import UnitsLike
from config.defaults import (
    DEFAULT_FLOAT_PRECISION,
)


class sqla_wavenumber_factory(SQLAFactoryBase):
    def __init__(self):
        pass

    @staticmethod
    def register():
        return {
            "version": False,
            "timestamp": True,
            "columns": [
                sqla.Column("k_inv_Mpc", sqla.Float(64)),
                sqla.Column("source", sqla.Boolean, default=False),
                sqla.Column("response", sqla.Boolean, default=False),
            ],
            # the pool's check at open may set these from the controlling shard after a get
            "monotone_flags": ("source", "response"),
        }

    @staticmethod
    def build(payload, conn, table, inserter, tables, inserters):
        k_inv_Mpc: float = payload["k_inv_Mpc"]
        units: UnitsLike = payload["units"]
        is_source = payload["is_source"]
        is_response = payload["is_response"]

        # query for this wavenumber in the datastore
        query = sqla.select(
            table.c.serial,
            table.c.source,
            table.c.response,
        ).filter(sqla.func.abs(table.c.k_inv_Mpc - k_inv_Mpc) < DEFAULT_FLOAT_PRECISION)
        row_data = conn.execute(query).one_or_none()

        # if not present, create a new id using the provided inserter
        if row_data is None:
            insert_data = {
                "k_inv_Mpc": k_inv_Mpc,
                "source": is_source,
                "response": is_response,
            }
            if "serial" in payload:
                insert_data["serial"] = payload["serial"]
            store_id = inserter(conn, insert_data)
            attribute_set = {"_new_insert": True}
        else:
            store_id = row_data.serial
            attribute_set = {"_deserialized": True}

            new_is_source = is_source or row_data.source
            new_is_response = is_response or row_data.response
            if (new_is_source and not row_data.source) or (
                new_is_response and not row_data.response
            ):
                conn.execute(
                    sqla.update(table)
                    .where(table.c.serial == store_id)
                    .values(source=new_is_source, response=new_is_response)
                )
                attribute_set["_updated"] = True

        # return constructed object
        obj = wavenumber(
            store_id=store_id,
            k_inv_Mpc=k_inv_Mpc,
            units=units,
            is_source=is_source,
            is_response=is_response,
        )
        for key, value in attribute_set.items():
            setattr(obj, key, value)
        return obj

    @staticmethod
    def read_table(
        conn,
        table,
        units: UnitsLike,
        is_source: Optional[bool] = None,
        is_response: Optional[bool] = None,
    ):
        # query for all wavenumber records in the table
        query = sqla.select(
            table.c.serial,
            table.c.k_inv_Mpc,
            table.c.source,
            table.c.response,
        )

        if is_source is not None:
            query = query.filter(table.c.source == is_source)
        if is_response is not None:
            query = query.filter(table.c.response == is_response)

        rows = conn.execute(query.order_by(table.c.k_inv_Mpc))

        return [
            wavenumber(
                store_id=row.serial,
                k_inv_Mpc=row.k_inv_Mpc,
                units=units,
                is_source=row.source,
                is_response=row.response,
            )
            for row in rows
        ]

    @staticmethod
    def inventory_spec():
        # the physical identity of a wavenumber row (store-fingerprint prompt 02): k_inv_Mpc as
        # stored, which is what build() matches (absolute 1e-7). The source/response flags
        # accumulate by OR and are not identity
        from datastorekit.store_inventory import InventorySpec

        return InventorySpec(leaves=("k_inv_Mpc",))


class sqla_wavenumber_exit_time_factory(SQLAFactoryBase):
    #: columns whose values depend on when or where the row was computed, not on what was computed:
    #: a wall-clock timing. tools/store_value_diff.py reports their differences apart from the
    #: computed values' (`[05-store-value-diff-compares-volatile-columns]`)
    VOLATILE_COLUMNS = ("compute_time",)

    def __init__(self):
        pass

    @staticmethod
    def register():
        # Does not set up a foreign key constraint for the cosmology object.
        # The issue is that this is polymorphic, because we have different implementations of the CosmologyBase concept.
        # Rather than try to deal with this using SQLAlchemy-level polymorphism, we handle the polymorphism ourselves
        # and just skip foreign key constraints here
        columns = [
            sqla.Column(
                "wavenumber_serial",
                sqla.Integer,
                sqla.ForeignKey("wavenumber.serial"),
                index=True,
                nullable=False,
            ),
            sqla.Column("cosmology_type", sqla.Integer, index=True, nullable=False),
            sqla.Column("cosmology_serial", sqla.Integer, index=True, nullable=False),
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
            sqla.Column("compute_time", sqla.Float(64)),
            sqla.Column("z_exit", sqla.Float(64)),
        ]
        for z_offset in WAVENUMBER_EXIT_TIMES_SUPERHORIZON_EFOLDS:
            columns.append(sqla.Column(f"z_exit_suph_e{z_offset}", sqla.Float(64)))
        for z_offset in WAVENUMBER_EXIT_TIMES_SUBHORIZON_EFOLDS:
            columns.append(sqla.Column(f"z_exit_subh_e{z_offset}", sqla.Float(64)))

        return {
            "version": True,
            "timestamp": True,
            "stepping": "exact",
            "columns": columns,
        }

    @staticmethod
    def build(payload, conn, table, inserter, tables, inserters):
        target_atol = payload["atol"]
        target_rtol = payload["rtol"]

        k = payload["k"]
        cosmology = payload["cosmology"]

        target_stepping = payload.get("stepping", 0)

        # Note that if we just have .select_from(BASE_TABLE), we cannot access any columns from the joined tables (at least using SQLite)
        # see: https://stackoverflow.com/questions/68137220/getting-columns-of-the-joined-table-using-sqlalchemy-core

        # the tolerance table is joined twice, as "atol" and "rtol", only to return each tolerance's log10_tol;
        # the match itself is exact on the two serials, so no other stored tolerance can be served
        atol_table = tables["tolerance"].alias("atol")
        rtol_table = tables["tolerance"].alias("rtol")

        try:
            query = (
                sqla.select(
                    table.c.serial,
                    table.c.stepping,
                    table.c.atol_serial,
                    table.c.rtol_serial,
                    table.c.compute_time,
                    atol_table.c.log10_tol.label("log10_atol"),
                    rtol_table.c.log10_tol.label("log10_rtol"),
                    table.c.z_exit,
                )
                .select_from(
                    table.join(
                        atol_table, atol_table.c.serial == table.c.atol_serial
                    ).join(rtol_table, rtol_table.c.serial == table.c.rtol_serial)
                )
                .filter(
                    sqla.and_(
                        table.c.wavenumber_serial == k.store_id,
                        table.c.cosmology_type == cosmology.type_id,
                        table.c.cosmology_serial == cosmology.store_id,
                        # exact match on the tolerance serials and the stepping (prompts/
                        # datastore-integrity, prompt 03, L1): tolerance.build has already mapped
                        # the requested value to one serial, so this is the same equality every
                        # other keyed type uses, not the "at least as tight" inequality this
                        # lookup used to apply
                        table.c.atol_serial == target_atol.store_id,
                        table.c.rtol_serial == target_rtol.store_id,
                        table.c.stepping == target_stepping,
                    )
                )
            )
            for z_offset in WAVENUMBER_EXIT_TIMES_SUPERHORIZON_EFOLDS:
                query = query.add_columns(table.c[f"z_exit_suph_e{z_offset}"])
            for z_offset in WAVENUMBER_EXIT_TIMES_SUBHORIZON_EFOLDS:
                query = query.add_columns(table.c[f"z_exit_subh_e{z_offset}"])

            row_data = conn.execute(query).one_or_none()
        except MultipleResultsFound as e:
            print(
                f"!! wavenumber_exit_time.build(): multiple results found when querying for wavenumber_exit_time"
            )
            raise e

        if row_data is None:
            # build and return an unpopulated object
            return wavenumber_exit_time(
                payload=None,
                k=k,
                cosmology=cosmology,
                atol=target_atol,
                rtol=target_rtol,
            )

        store_id = row_data.serial
        compute_time = row_data.compute_time
        stepping = row_data.stepping

        atol = tolerance(store_id=row_data.atol_serial, log10_tol=row_data.log10_atol)
        rtol = tolerance(store_id=row_data.rtol_serial, log10_tol=row_data.log10_rtol)

        payload = {
            "store_id": store_id,
            "z_exit": row_data.z_exit,
            "compute_time": compute_time,
            "stepping": stepping,
        }
        for z_offset in WAVENUMBER_EXIT_TIMES_SUPERHORIZON_EFOLDS:
            payload[f"z_exit_suph_e{z_offset}"] = row_data._mapping[
                f"z_exit_suph_e{z_offset}"
            ]
        for z_offset in WAVENUMBER_EXIT_TIMES_SUBHORIZON_EFOLDS:
            payload[f"z_exit_subh_e{z_offset}"] = row_data._mapping[
                f"z_exit_subh_e{z_offset}"
            ]

        obj = wavenumber_exit_time(
            payload=payload,
            k=k,
            cosmology=cosmology,
            atol=atol,
            rtol=rtol,
        )
        obj._deserialized = True
        return obj

    @staticmethod
    def store(
        obj: wavenumber_exit_time,
        conn,
        table,
        inserter,
        tables,
        inserters,
    ):
        # now serialize the computed value in the database
        payload = {
            "stepping": obj.stepping,
            "wavenumber_serial": obj.k.store_id,
            "cosmology_type": obj.cosmology.type_id,
            "cosmology_serial": obj.cosmology.store_id,
            "atol_serial": obj._atol.store_id,
            "rtol_serial": obj._rtol.store_id,
            "compute_time": obj.compute_time,
            "z_exit": obj.z_exit,
        }
        for z_offset in WAVENUMBER_EXIT_TIMES_SUPERHORIZON_EFOLDS:
            payload[f"z_exit_suph_e{z_offset}"] = getattr(
                obj, f"z_exit_suph_e{z_offset}"
            )
        for z_offset in WAVENUMBER_EXIT_TIMES_SUBHORIZON_EFOLDS:
            payload[f"z_exit_subh_e{z_offset}"] = getattr(
                obj, f"z_exit_subh_e{z_offset}"
            )

        if hasattr(obj, "_my_id") and obj._my_id is not None:
            payload.update({"serial": obj._my_id})

        # an object that already carries a serial is a replica: ShardedPool sends every other
        # shard the controlling shard's stored object. A replica inserts or verifies, by serial
        # (prompts/datastore-integrity, prompt 01, W3):
        #   - no row with this serial and no row with this key: insert it under the serial;
        #   - a row with this serial whose columns equal the object's: return it, write nothing;
        #   - a row with this serial that differs, or the key held under another serial: raise.
        # The controlling shard's own store (no serial yet) is unchanged.
        if "serial" in payload:
            from datastorekit.replication import ReplicationMismatch, differing_columns

            serial = payload["serial"]
            row = (
                conn.execute(sqla.select(table).filter(table.c.serial == serial))
                .mappings()
                .one_or_none()
            )
            if row is not None:
                differing = differing_columns(payload, row)
                if len(differing) > 0:
                    raise ReplicationMismatch(
                        None,
                        "wavenumber_exit_time",
                        serial,
                        serial,
                        detail=f"the row under this serial differs in {differing}",
                    )
                return obj

            # the key is what the inventory takes as this row's identity: the wavenumber, the
            # cosmology (type and row), atol, rtol and stepping, compared exactly
            key_columns = (
                "wavenumber_serial",
                "cosmology_type",
                "cosmology_serial",
                "atol_serial",
                "rtol_serial",
                "stepping",
            )
            others = (
                conn.execute(
                    sqla.select(table.c.serial).filter(
                        *[table.c[name] == payload[name] for name in key_columns]
                    )
                )
                .scalars()
                .all()
            )
            if len(others) > 0:
                raise ReplicationMismatch(
                    None,
                    "wavenumber_exit_time",
                    serial,
                    others[0],
                    detail="the key is held under another serial",
                )

        store_id = inserter(conn, payload)

        # set store_id on behalf of constructed object
        obj._my_id = store_id

        return obj

    @staticmethod
    def inventory_spec():
        # the physical identity of a wavenumber_exit_time row (store-fingerprint prompt 02): what
        # build() filters on -- the wavenumber, the cosmology (its type and the row that type
        # names; the serial has no foreign key), atol, rtol and stepping
        from ObjectFactories.cosmology_types import COSMOLOGY_TYPES
        from datastorekit.store_inventory import InventorySpec, Parent

        return InventorySpec(
            leaves=("cosmology_type", "stepping"),
            parents={
                "k": Parent("wavenumber_serial", "wavenumber"),
                "cosmology": Parent(
                    "cosmology_serial",
                    type_column="cosmology_type",
                    types=COSMOLOGY_TYPES,
                ),
                "atol": Parent("atol_serial", "tolerance"),
                "rtol": Parent("rtol_serial", "tolerance"),
            },
        )
