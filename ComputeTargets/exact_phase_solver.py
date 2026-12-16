"""
The ``IntegrationSolver`` label both WKB sectors record their phase under, since handover prompt 23:
the exact non-oscillatory phase of ``ComputeTargets/exact_phase.py`` (Kummer's equation, ``K_c``
below the junction and ``K`` above it), in place of the phase residual table's
``wkb-primitive-stepping4``, which ``TkWKBIntegration`` had carried since prompt 22 though it no
longer used that table.

**What the label carries.** ``stepping`` is an integer and the adapter's accuracy is six settings
(``exact_phase_settings()``: the collocation degree and tolerance, ``K``'s tolerance and the three
junction and domain choices), so no one integer can name it. The label names the *method*, with
``stepping`` 0 as the ``solve_ivp`` labels carry it; the settings are each WKB object's own lookup
key (``GkWKBIntegration.exact_phase_settings``, ``TkWKBIntegration.exact_phase_settings``), which is
where a change of setting must make a different row. A label that encoded one setting would be
stale for the other five, and a second source of truth for the one it named.
"""

#: the method, as the IntegrationSolver row's label
EXACT_PHASE_SOLVER_LABEL_BASE = "exact-phase"

#: no integer names the adapter's settings (module docstring); 0, as the solve_ivp labels
EXACT_PHASE_SOLVER_STEPPING = 0

#: the label main.py registers, and both WKB sectors record their phase (and T its friction) under
EXACT_PHASE_SOLVER_LABEL = (
    f"{EXACT_PHASE_SOLVER_LABEL_BASE}-stepping{EXACT_PHASE_SOLVER_STEPPING}"
)
