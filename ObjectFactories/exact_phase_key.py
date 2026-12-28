"""
The exact phase's settings as key columns, shared by the TkWKBIntegration and GkWKBIntegration
factories.

The adapter's settings are the accuracy half of both sectors' keys (handover prompt 22 §2.3 for T,
prompt 23 §2.3 for G), one column each, named from ``exact_phase_settings()`` and read from it at
call time: the work item, the lookup and the inventory all see the same values, and none is a
literal here. One definition serves both factories, so that the two sectors' keys cannot drift
apart.

One of the settings, the junction depth, is the cosmology's (``exact_phase_junction_efolds``;
prompts/qcd-consistent-eos/README.md §6 D9). So the filter and the row, which hold values, take the
cosmology; the functions that give only the columns' names or types do not.
"""

from typing import List

import sqlalchemy as sqla
from sqlalchemy import and_

from ComputeTargets.exact_phase import exact_phase_settings

EXACT_PHASE_KEY_PREFIX = "ep_"


def exact_phase_key_columns() -> List[str]:
    """The key columns of the adapter's settings, in exact_phase_settings()' order."""
    return [f"{EXACT_PHASE_KEY_PREFIX}{name}" for name in exact_phase_settings()]


def exact_phase_key_schema() -> List[sqla.Column]:
    """The key columns' schema: an integer setting is an Integer column, any other a Float(64)."""
    columns = []
    for name, value in exact_phase_settings().items():
        kind = (
            sqla.Integer
            if isinstance(value, int) and not isinstance(value, bool)
            else sqla.Float(64)
        )
        columns.append(
            sqla.Column(
                f"{EXACT_PHASE_KEY_PREFIX}{name}", kind, index=True, nullable=False
            )
        )
    return columns


def exact_phase_key_filter(table, cosmology):
    """
    The settings a solve on ``cosmology`` uses, read now: a row solved at others is another row.
    ``cosmology`` has no default: leaving it out would ask for another cosmology's junction.
    """
    return and_(
        *(
            table.c[f"{EXACT_PHASE_KEY_PREFIX}{name}"] == value
            for name, value in exact_phase_settings(cosmology).items()
        )
    )


def exact_phase_key_values(settings: dict, owner: str) -> dict:
    """An object's own exact-phase settings as the key columns' values. Refuses settings that are
    not the adapter's set: a row must record every one of them, and nothing else. ``owner`` names
    the object's class in the refusal.
    """
    if set(settings) != set(exact_phase_settings()):
        raise RuntimeError(
            f"{owner}: the object's exact-phase settings {sorted(settings)} are not the "
            f"adapter's {sorted(exact_phase_settings())}"
        )
    return {
        f"{EXACT_PHASE_KEY_PREFIX}{name}": settings[name]
        for name in exact_phase_settings()
    }


def exact_phase_key_row(cosmology=None) -> dict:
    """
    The key columns' values at the settings a solve on ``cosmology`` reads now: what a row written now
    holds. None is a cosmology that declares no junction depth of its own.
    """
    return exact_phase_key_values(
        exact_phase_settings(cosmology), "exact_phase_key_row"
    )
