"""
Datastore factory for QCD_Consistent_Cosmology.

It is QCD_Cosmology's factory with one more key column. Beside the seven parameter values and
"T_z_representation" (see ObjectFactories/QCD_Cosmology.py for why that is in the key), the lookup
key carries "eos_construction". It holds QCD_Consistent_EOS.CONSTRUCTION_VERSION, which identifies the
fitted coefficients and the formulas that evaluate them.

Without it, a new fit -- other knots, another degree -- would be served the row, and with it every
BackgroundModel, T and G, computed with the old one. No column would differ.
"""

from math import log10

import sqlalchemy as sqla

from CosmologyModels.GenericEOS import QCD_Consistent_EOS as consistent_eos
from CosmologyModels.GenericEOS.QCD_Consistent_Cosmology import (
    QCD_Consistent_Cosmology,
)
from datastorekit.SQL.factory_base import SQLAFactoryBase
from config.defaults import DEFAULT_FLOAT_PRECISION, DEFAULT_STRING_LENGTH


class sqla_QCDConsistentCosmology_factory(SQLAFactoryBase):
    def __init__(self):
        pass

    @staticmethod
    def register():
        return {
            "version": False,
            "timestamp": True,
            "columns": [
                sqla.Column("name", sqla.String(DEFAULT_STRING_LENGTH)),
                sqla.Column("omega_m", sqla.Float(64)),
                sqla.Column("omega_cc", sqla.Float(64)),
                sqla.Column("h", sqla.Float(64)),
                sqla.Column("f_baryon", sqla.Float(64)),
                sqla.Column("T_CMB_Kelvin", sqla.Float(64)),
                sqla.Column("Neff", sqla.Float(64)),
                sqla.Column("log10_max_z", sqla.Float(64)),
                # the identities of the T(z) representation and of the equation of state's
                # construction (module docstring above). Integer identifiers, not measured
                # quantities: they are compared for equality.
                sqla.Column(
                    "T_z_representation", sqla.Integer, index=True, nullable=False
                ),
                sqla.Column(
                    "eos_construction", sqla.Integer, index=True, nullable=False
                ),
            ],
        }

    @staticmethod
    def build(payload, conn, table, inserter, tables, inserters):
        params = payload["params"]
        units = payload["units"]

        max_z = payload["max_z"]

        log10_max_z = log10(1.0 + max_z)

        name = params.name
        omega_m = params.omega_m
        omega_cc = params.omega_cc
        h = params.h
        f_baryon = params.f_baryon
        T_CMB_Kelvin = params.T_CMB_Kelvin
        Neff = params.Neff

        # both are read now, each from its single declaration. A literal here, or a name bound at
        # import, would stop tracking the declaration.
        T_z_representation = QCD_Consistent_Cosmology.T_Z_REPRESENTATION_VERSION
        eos_construction = consistent_eos.CONSTRUCTION_VERSION

        query = sqla.select(table.c.serial).filter(
            sqla.and_(
                sqla.func.abs(table.c.omega_m - omega_m) < DEFAULT_FLOAT_PRECISION,
                sqla.func.abs(table.c.omega_cc - omega_cc) < DEFAULT_FLOAT_PRECISION,
                sqla.func.abs(table.c.h - h) < DEFAULT_FLOAT_PRECISION,
                sqla.func.abs(table.c.f_baryon - f_baryon) < DEFAULT_FLOAT_PRECISION,
                sqla.func.abs(table.c.T_CMB_Kelvin - T_CMB_Kelvin)
                < DEFAULT_FLOAT_PRECISION,
                sqla.func.abs(table.c.Neff - Neff) < DEFAULT_FLOAT_PRECISION,
                sqla.func.abs(table.c.log10_max_z - log10_max_z)
                < DEFAULT_FLOAT_PRECISION,
                # a row built under another T(z) representation, or on another fit of the equation
                # of state, is a different background and must miss
                table.c.T_z_representation == T_z_representation,
                table.c.eos_construction == eos_construction,
            )
        )

        # scalar_one_or_none() raises MultipleResultsFound on a duplicate rather than silently
        # serving the first row scalar() would have returned. Any database error, that one
        # included, reaches the caller as itself.
        store_id = conn.execute(query).scalar_one_or_none()

        # if not present, create a new id using the provided inserter
        if store_id is None:
            insert_data = {
                "name": name,
                "omega_m": omega_m,
                "omega_cc": omega_cc,
                "h": h,
                "f_baryon": f_baryon,
                "T_CMB_Kelvin": T_CMB_Kelvin,
                "Neff": Neff,
                "log10_max_z": log10_max_z,
                "T_z_representation": T_z_representation,
                "eos_construction": eos_construction,
            }
            if "serial" in payload:
                insert_data["serial"] = payload["serial"]
            store_id = inserter(
                conn,
                insert_data,
            )

            attribute_set = {"_new_insert": True}
        else:
            attribute_set = {"_deserialized": True}

        obj = QCD_Consistent_Cosmology(
            store_id=store_id, units=units, params=params, max_z=max_z
        )
        for key, value in attribute_set.items():
            setattr(obj, key, value)

        return obj

    @staticmethod
    def inventory_spec():
        # the physical identity of a QCD_Consistent_Cosmology row: the six parameters, log10_max_z,
        # T_z_representation and eos_construction, which build() matches. The name is descriptive and
        # is not identity
        from datastorekit.store_inventory import InventorySpec

        return InventorySpec(
            leaves=(
                "omega_m",
                "omega_cc",
                "h",
                "f_baryon",
                "T_CMB_Kelvin",
                "Neff",
                "log10_max_z",
                "T_z_representation",
                "eos_construction",
            ),
        )
