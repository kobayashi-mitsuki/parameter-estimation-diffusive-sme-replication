"""Continue each archived N=4 estimate from its saved coordinates. No re-selection of starts."""
import numpy as np, math,sys,time,csv
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str((root/'code').resolve()))
import publication_experiment as ex
def batch(index):
    cfg=ex.Config()
    cfgMore=replace(cfg,max_refine_iter=160)
    with np.load(root/'code/results/discrete_mesh_replications.npz') as D:
        est=D['estimates'][50*index:50*(index+1),0].copy()
        V=D['vhats'][50*index:50*(index+1),0].copy()
    rng=np.random.default_rng(np.random.SeedSequence([cfg.seed,index]))
    x=np.zeros((50,4)); y=x.copy(); z=x.copy()+1
    a,b=cfg.alpha0,cfg.beta0
    T=cfg.T; dt=cfg.fine_dt; n=round(T/dt)
    coarse=[np.zeros((50,4,int(round(T/d)))) for d in ex.DT_VALUES]
    for k in range(n):
        dw=rng.normal(0.,math.sqrt(dt),size=(50,1000))[:,:4].copy()
        dy=2*b*z*dt+dw
        for j,d in enumerate(ex.DT_VALUES):
            coarse[j][:,:, k//int(round(d/dt))]+=dy
        y,z=y+(-2.*(b**2)*y-a*z)*dt-2.*b*z*y*dw,z+a*y*dt+2.*b*(1.-z*z)*dw
        ex.project_bloch_ball(x,y,z)
    res=[]
    for j,d in enumerate(ex.DT_VALUES):
        times=np.arange(coarse[j].shape[-1])*d
        for k,dy in enumerate(coarse[j]):
            old=est[k,j]
            v,_=ex.sandwich_covariance(old,dy,d,times)
            check= float('nan') if v is None else float(np.max(abs(v-V[k,j]))/max(1.,np.max(abs(V[k,j]))))
            assert (v is None)==np.isnan(V[k,j]).all()
            obs=dy.mean(axis=0)
            new,val,status,r=ex.refine(old,obs,d,times,cfgMore)
            gain=val-ex.contrast(old,obs,d,times)
            res.append([50*index+k,j,d,*old,*new,status,r['iterations'],gain,check])
    return res
if __name__=='__main__':
    start=time.time()
    with ProcessPoolExecutor(max_workers=5) as pool, open("continuation_n4_recomputed.csv","x",newline="") as f:
        w=csv.writer(f)
        w.writerow('replicate,grid,delta,alpha,beta,new_alpha,new_beta,new_status,iterations,gain,covariance_scaled_error'.split(','))
        for index,rows in enumerate(pool.map(batch,range(20))):
            w.writerows(rows)
            f.flush()
            print(index,round(time.time()-start,1),flush=True)
    from collections import Counter
    rows=list(csv.DictReader(open("continuation_n4_recomputed.csv")))
    for j,d in enumerate(ex.DT_VALUES):
        r=[a for a in rows if int(a['grid'])==j]
        orig=np.array([[float(a[k]) for k in ('alpha','beta')] for a in r])
        new=np.array([[float(a['new_'+k]) for k in ('alpha','beta')] for a in r])
        c=np.array([float(a['covariance_scaled_error']) for a in r])
        g=np.array([float(a['gain']) for a in r])
        print(d, len(r), Counter(a['new_status'] for a in r),'mean and std old/new',orig.mean(0),orig.std(0,ddof=1),new.mean(0),new.std(0,ddof=1),'mean shift',np.mean(new-orig,axis=0),'sd shift',new.std(0,ddof=1)-orig.std(0,ddof=1),'max abs',np.max(abs(new-orig),axis=0),'count >.01',sum(abs(new-orig).max(1)>.01),'gain',g.min(),g.max(),'covs',sum(np.isfinite(c)),np.nanmax(c),flush=True)
