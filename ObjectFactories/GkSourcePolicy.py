import sqlalchemy as sqla

from datastorekit.SQL.factory_base import SQLAFactoryBase
from MetadataConcepts import GkSourcePolicy
from config.defaults import DEFAULT_STRING_LENGTH, DEFAULT_FLOAT_PRECISION


class sqla_GkSourcePolicy_factory(SQLAFactoryBase):
    def __init__(self):
        pass

    @staticmethod
    def register():
        return {
            "version": True,
            "timestamp": True,
            "columns": [
                sqla.Column("label", sqla.String(DEFAULT_STRING_LENGTH), nullable=True),
                sqla.Column("Levin_threshold", sqla.Float(64), nullable=False),
                sqla.Column(
                    "numeric_policy", sqla.String(DEFAULT_STRING_LENGTH), nullable=False
                ),
            ],
        }

    @staticmethod
    def build(payload, conn, table, inserter, tables, inserters):
        Levin_threshold = payload["Levin_threshold"]
        # match and store the value the object will hold, not the raw request: the constructor
        # substitutes the default for a rejected value, and the row must say what the object says
        # (handover prompt 27, Part A's log observation 3)
        numeric_policy = GkSourcePolicy.accepted_numeric_policy(
            payload["numeric_policy"]
        )

        label = payload.get("label", None)

        # scalar_one_or_none() raises MultipleResultsFound on a duplicate rather than silently
        # serving the first row scalar() would have returned (prompts/datastore-integrity,
        # prompt 03, L3)
        store_id = conn.execute(
            sqla.select(table.c.serial).filter(
                sqla.func.abs(table.c.Levin_threshold - Levin_threshold)
                < DEFAULT_FLOAT_PRECISION,
                table.c.numeric_policy == numeric_policy,
            )
        ).scalar_one_or_none()

        if store_id is None:
            insert_data = {
                "label": label,
                "Levin_threshold": Levin_threshold,
                "numeric_policy": numeric_policy,
            }
            if "serial" in payload:
                insert_data["serial"] = payload["serial"]
            store_id = inserter(conn, insert_data)

            attribute_set = {"_new_insert": True}
        else:
            attribute_set = {"_deserialized": True}

        obj = GkSourcePolicy(
            store_id=store_id,
            Levin_threshold=Levin_threshold,
            numeric_policy=numeric_policy,
            label=label,
        )
        for key, value in attribute_set.items():
            setattr(obj, key, value)
        return obj

    @staticmethod
    def inventory_spec():
        # the physical identity of a GkSourcePolicy row (store-fingerprint prompt 02): the two
        # columns build() matches. The label is descriptive and is not identity
        from datastorekit.store_inventory import InventorySpec

        return InventorySpec(
            leaves=("Levin_threshold", "numeric_policy"),
        )
