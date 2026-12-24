"""handover prompt 29: g29_launch.py, unedited, with the stage of the two-cell re-run.   python -B g29_rerun_launch.py rerun --workers 2"""

import g29_launch as L

L.DRIVER = L.HERE / "g29_rerun_driver.py"
L.STAGES["rerun"] = dict(
    slug="g-prod-rerun", script="g29_rerun.py", stamp="g29_rerun.py,g29_prod.py,g29_common.py", models="QCD", n=2,
    purpose="Part B's one cell that raised in handover-29-g-prod-20261222T155430 (QCD, k=1.922413e5: a reference's own-error solve), by the "
    "rule of log.md deviation 13, and one cell that succeeded there (QCD, k=2.263645e5), to show nothing else changes",
)

if __name__ == "__main__":
    L.main()
