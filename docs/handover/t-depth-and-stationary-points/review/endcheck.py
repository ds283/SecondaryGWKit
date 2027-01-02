"""Review: the background at QCD_Cosmology's declared points, by bare z, one rounding step either side; T's wrong-side read."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import h29a_common as H, numpy as np
from math import log1p,expm1
n=H.seam('QCD_Cosmology'); import p2_backgrounds as p2
M=p2.model_bundle(n); f=M['model'].functions
from ComputeTargets.BackgroundModel import BREAK_POINT_ALL,_cosmology_break_points as B
for u in sorted(B(M['cosmo'],M['z_bot'],M['z_hi'],kind=BREAK_POINT_ALL)):
    z=expm1(float(u)); lo,hi=expm1(float(u)-1e-9),expm1(float(u)+1e-9)
    print('declared z %.6g'%z)
    for nm in('Hubble','wPerturbations','wBackground'):
        g=getattr(f,nm); a,c,b=float(g(lo)),float(g(z)),float(g(hi))
        print('   %-15s below %.12g  at %.12g  above %.12g | at/below-1 %+.3e  at/above-1 %+.3e'%(nm,a,c,b,c/a-1,c/b-1))
