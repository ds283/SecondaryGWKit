"""handover prompt 29: g29_driver.py, unedited, over two QCD cells: the one that raised, 1.922413e5, and its neighbour 2.263645e5
as the check that g29_rerun.py changes nothing else. Arguments as g29_driver.py."""

import g29_driver as D
import p2_backgrounds as p2

p2.K_INV_MPC = [k for k in p2.K_INV_MPC if abs(k / 1.922413e5 - 1) < 1e-5 or abs(k / 2.263645e5 - 1) < 1e-5]
assert len(p2.K_INV_MPC) == 2

if __name__ == "__main__":
    D.main()
