"""Review: where is the G+q+r phase rate zero on `together`, b=0, from exact Bessel moduli alone (no harness)?
theta' in x units: rate(k) = d vartheta/d tau = k*2/(pi x m^2). G: nu=1/2 (rate = k exactly), T: nu=3/2 at x=c_s q tau."""
import numpy as np
from scipy.special import jv,yv
from scipy.optimize import brentq
def rate(nu,x): return 2/(np.pi*x*(jv(nu,x)**2+yv(nu,x)**2))
cs=1/np.sqrt(3); k,q,r=1.1e4,1e4,1.2e4
for b,(nug,nut) in {0:(.5,1.5),.2:(.7,1.7)}.items():
    w=(1-b)/(3*(1+b)); cs=np.sqrt(w)
    f=lambda tau:k*rate(nug,k*tau)-cs*q*rate(nut,cs*q*tau)-cs*r*rate(nut,cs*r*tau)
    T=np.geomspace(1e-7,1e0,200001); v=f(T); i=np.where(np.sign(v[1:])!=np.sign(v[:-1]))[0]
    print('b',b,'cs',cs,'asymptotic (k-cs(q+r))/k',1-cs*(q+r)/k)
    for j in i:
        t=brentq(f,T[j],T[j+1]); aH=(1+b)/t
        print('   zero at tau',t,'N_G',np.log(k/aH),'N_q',np.log(q/aH),'N_r',np.log(r/aH),'z(b=0: 1/tau-1)',1/t-1)
