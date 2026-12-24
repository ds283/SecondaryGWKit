"""Review: G-q+r on `T-first`, from exact Bessel moduli alone. In the harness's labels theta_G runs the other way,
so its rate is k g(k tau) + c_s q f_q - c_s r f_r."""
import numpy as np
from scipy.special import jv,yv
from scipy.optimize import brentq
def rate(nu,x): return 2/(np.pi*x*(jv(nu,x)**2+yv(nu,x)**2))
k,q,r=1e3,1e4,1.2e4
for b,(nug,nut) in {0:(.5,1.5),.2:(.7,1.7)}.items():
    cs=np.sqrt((1-b)/(3*(1+b)))
    for name,(sq,sr) in {'G-q+r':(1,-1),'G+q-r':(-1,1),'G+q+r':(-1,-1)}.items():
        f=lambda t:k*rate(nug,k*t)+sq*cs*q*rate(nut,cs*q*t)+sr*cs*r*rate(nut,cs*r*t)
        T=np.geomspace(1e-6,1,200001); v=f(T); i=np.where(np.sign(v[1:])!=np.sign(v[:-1]))[0]
        print('b',b,name,'late rate/k',v[-1]/k)
        for j in i:
            t=brentq(f,T[j],T[j+1]); aH=(1+b)/t
            print('   zero: x_G',k*t,'N_G %.4f N_q %.4f N_r %.4f'%tuple(np.log(p/aH) for p in (k,q,r)),'G rate/k',rate(nug,k*t),
              'slope d rate/dlntau /k',(f(t*1.001)-f(t/1.001))/(2*np.log(1.001))/k)
