"""Review: prompt 23's seeded anchors, three a model, by the undecorated production function called directly."""
import sys,json,glob,importlib,math
sys.path[:0]=['.','var/handover-29/scripts']
import g29_common as G
from CosmologyConcepts import redshift,redshift_array
from ComputeTargets.GkNumericIntegration import RHS,GkNumericIntegration
from ComputeTargets.WKB_Gk import Gk_omegaEff_sq
F=importlib.import_module("Quadrature.integrators.numeric_with_phase_cut").numeric_with_phase_cut._function
rec=[c for p in glob.glob('docs/handover/g-exact-phase/out/q123_reproduction_shard*of5.json') for c in json.load(open(p))['cells']]
for m in G.MODELS:
    M=G.bundle(m)
    for i in (3,24,44):
        c=next(c for c in rec if (c['model'],c['k_index'])==(m,i)); _,kx,_=G.exits(M,c['k_inv_Mpc'])
        zs=c['seeded']['z_source']; s=next(z for z in M['src'] if z.z==zs)
        g=redshift_array([z for z in M['resp'] if z.z<=zs]).truncate(0.85*kx.z_exit_subh_e6,keep='higher-include')
        o=F(G.p2._Proxy(M['model']),kx,s,g,initial_value=0.0,initial_deriv=1.0,RHS=RHS,omega_sq=Gk_omegaEff_sq,atol=1e-10,rtol=1e-8,delta_logz=None,task_label='r',object_label='G',warn_unresolved_osc=False,break_point_kind=GkNumericIntegration.BREAK_POINT_KIND,mode='stop',stop_search_window_z_begin=min(kx.z_exit_subh_e3,zs),stop_search_window_z_end=kx.z_exit_subh_e6)
        n=[v for k,v in o.items() if k.startswith('stop') and isinstance(v,(float,type(None)))or k=='stop_deltaz_subh']
        z=s.z-o['stop_deltaz_subh'] if 'stop_deltaz_subh' in o else None
        w=c['seeded']['z_init']; hit=[k for k,v in o.items() if isinstance(v,float) and (v==w or zs-v==w or kx.z_exit-v==w)]
        print(m,'%.4e'%c['k_inv_Mpc'],'recorded',w.hex(),'reproduced by',hit or {k:v for k,v in o.items() if k.startswith('stop')})
