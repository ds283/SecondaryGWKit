"""Orchestrator's own T (handover 29a review, item 6): QCD_Consistent, one k, T handed over at N = 1.5. T'' from production's
equation (ComputeTargets/TkNumericIntegration.RHS, coefficients from the background) is solved by Gauss-Legendre collocation of
order 6 in u = log(1+z), a fixed step in phase, written here; the consumer is c29a_row.T_side's objects."""
import sys; from pathlib import Path; from math import log,log1p,expm1,sqrt,pi
R=Path(__file__).resolve().parent; sys.path.insert(0,str(R.parent/'scripts'))
import json,glob,numpy as np, h29a_common as H, c29a_row as RW
model,kinv=sys.argv[1],float(sys.argv[2]); M=RW.bundle(model); S=RW.T_side(M,kinv,1.5)
import d28a_prod as A
from ComputeTargets.TkSourceFunctions import TkSourceFunctions
f=M['model'].functions; kx=S['kx']; k=kx.k; k=getattr(k,'k',k)
fns=TkSourceFunctions(M['model'],kx.k,S['num'],S['wkb'])
nn=sorted((float(z.z) for z in A.P.numeric_grid(M,kx)),reverse=True); zsw=fns.crossover_z; i=nn.index(zsw); ze6=kx.z_exit_subh_e6
down=[z for z in nn if z>=ze6]
mid=lambda a,b: expm1(.5*(log1p(a)+log1p(b)))
out=sorted(set(down)|{mid(a,b) for a,b in zip(down,down[1:])},reverse=True)
s=sqrt(15); c=np.array([.5-s/10,.5,.5+s/10])
Am=np.array([[5/36,2/9-s/15,5/36-s/30],[5/36+s/24,2/9,5/36-s/24],[5/36+s/30,2/9+s/15,5/36]]); b=np.array([5/18,4/9,5/18])
def J(u):
    z=expm1(u); w=f.wPerturbations(z); e=f.epsilon(z); h=f.Hubble(z); q=3*(1+w)
    return np.array([[0.,1.],[-((q-2*e)+w*((1+z)*k/h)**2),1-(e-q)]])   # y=(T,(1+z)T'); d/du
def solve(dph,du):
    y=np.array([1.,0.]); u=log1p(nn[0]); got={out[0]:y.copy()}; dens=[(u,y.copy())]
    for z in out[1:]:
        u1=log1p(z); dx=abs(k*(f.cs_tau(z)-f.cs_tau(expm1(u)))); n=max(1,int(np.ceil(max(dx/dph,(u-u1)/du)))); h=(u1-u)/n
        for j in range(n):
            a=u+h*j; Js=[J(a+h*x) for x in c]
            B=np.eye(6); rhs=np.zeros(6)
            for p in range(3):
                rhs[2*p:2*p+2]=Js[p]@y
                for q in range(3): B[2*p:2*p+2,2*q:2*q+2]-=h*Am[p,q]*Js[p]
            K=np.linalg.solve(B,rhs).reshape(3,2); y=y+h*(b@K); dens.append((a+h,y.copy()))
        u=u1; got[z]=y.copy()
    return got,dens
g1,d1=solve(.04,.01); g2,d2=solve(.02,.005)
print('k',kinv,'N(1.5) stop z',S['z_init'],'switch',zsw,'nodes',len(down)); print('my two resolutions differ by at most',max(abs(g1[z]-g2[z]).max() for z in out),'(absolute)')
X=np.array([k*f.cs_tau(expm1(u)) for u,_ in d2]); Y=np.array([abs(y) for _,y in d2])
W=float(A.P.ENV_HALF_WIDTH)
def env(z): x=k*f.cs_tau(z); return Y[abs(X-x)<=W].max(0)
b_=[];
for p,q in zip(nn[:i],nn[1:i+1]):
    z=mid(p,q); e=env(z); b_.append((abs(float(fns.T(z))-g2[z][0])/e[0],abs((1+z)*float(fns.dT_dz(z))-g2[z][1])/e[1]))
c_=[]
for z in out:
    if z<=zsw: Mz=abs(float(fns.M(z))); om=abs(float(fns.omega(z))); c_.append((abs(float(fns.T_WKB(z))-g2[z][0])/Mz,abs(float(fns.dT_WKB_dz(z))-g2[z][1]/(1+z))/(Mz*om)))
mine=[*np.max(b_,0),*np.max(c_,0)]
fn=[p for p in glob.glob(str(H.REPO/f'var/runs/handover-29a-t-depth-*/cells/{model}__*.json')) if abs(json.load(open(p))['k_inv_Mpc']/kinv-1)<1e-4][0]; d=json.load(open(fn)); print(Path(fn).name,d['k_inv_Mpc']==kinv)
p=[p for p in d['points'] if p.get('N_fixed')==1.5][0]; cc=p['tops']['1']['c']
th=[p['b']['consumer']['T']['value'],p['b']['consumer']['dT']['value'],cc['T']['value'],cc['dT']['value']]
for n,a,t in zip(('numerical side T','numerical side dT/dz','phase side T','phase side dT/dz'),mine,th): print(f'{n:22s} mine {a:.6e}  cell {t:.6e}  ratio {a/t:.6f}')
print('S: mine %.4e cell %.4e'%(max(mine),max(th)))
