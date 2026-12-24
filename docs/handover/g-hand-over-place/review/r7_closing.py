"""Review: deepest N_G at which G-q+r (either order) has a zero on triples that close, |q-r|<=k<=q+r. Exact Bessel moduli."""
import numpy as np
from scipy.special import jve,yve,jv,yv
def rate(nu,x): return 2/(np.pi*x*(jv(nu,x)**2+yv(nu,x)**2))
y=np.linspace(-9,4,5201)   # N_G; x=(1+b)e^N
for b in (0,.05,.1,.2,.3):
    cs=np.sqrt((1-b)/(3*(1+b))); x=(1+b)*np.exp(y); g=rate(.5+b,x); best=(-99,)
    for lq in np.linspace(-.69,5,150):          # q/k
        q=np.exp(lq); fq=cs*q*rate(1.5+b,cs*q*x)
        for d in np.linspace(.02,1,50):         # (r-q)/k <= 1
            r=q+d
            if q+r<1: continue
            v=g+fq-cs*r*rate(1.5+b,cs*r*x); i=np.where(np.sign(v[1:])!=np.sign(v[:-1]))[0]
            if len(i) and y[i[-1]]>best[0]: best=(y[i[-1]],q,r)
    print('b',b,'deepest N_G',best)
