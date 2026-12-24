"""Review: is bessel_modulus_phase's turn count wrong at small x? Own reference: scipy jv/yv, unwrapped continuously from small x."""
import sys, numpy as np
sys.path.insert(0,'.')
from scipy.special import jv, yv
from ComputeTargets.tests.test_phase_groups import bessel_modulus_phase as f
import inspect; print(inspect.signature(f))
for nu in (0.5,0.7,1.5,1.7):
    x=np.geomspace(1e-5,60,400001)
    ph=np.unwrap(np.arctan2(yv(nu,x),jv(nu,x)))   # atan2(Y,J): starts at -pi/2, increasing
    ref=ph+np.pi/2
    print('nu',nu,'ref+pi/2 at 1e-5',ref[0],'min step',np.diff(ph).min(),'asympt diff at 60',ph[-1]-(x[-1]-nu*np.pi/2-np.pi/4))
    for xs in (7e-4,1e-3,7e-3,1e-2,.05,.09,.0955,.1,.2,.5,1,5,50):
        r=np.interp(xs,x,ph)
        try: v=f(nu,np.array([xs])) if False else f(nu,xs)
        except Exception as e:
            print('  x',xs,'ref',r,'RAISES',type(e).__name__,str(e)[:110]); continue
        v=[float(np.ravel(a)[0]) for a in (v if isinstance(v,tuple) else (v,))]
        print('  x',xs,'ref',round(r,6),'returned',v,'(ret-ref)/2pi per item',[round((a-r)/(2*np.pi),4) for a in v])
