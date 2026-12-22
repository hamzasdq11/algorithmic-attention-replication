"""POST HOC (22 December 2026, added in v1.2.0). The last two checks of Section 4.8: scarcity benchmark and tightness of the floor in Lemma 2.
Written after the main results of both samples were known; not part of the frozen analysis. Every check that was run is reported.
C1 floor: Lemma 2 implies that the worst-case turnover of any queue is at least half the largest pairwise turnover. Compare this floor
   with the exact minimax queue at six capacities for three panels, and for 40 random 15-model panels at 20% capacity.
C2 scarcity: chance-corrected agreement expected from each pair's Spearman rho under a Gaussian copula, compared with the observed agreement.
   Intervals: 1,000 resamples of complaints within product strata, model panel fixed."""
import json, math, os
import numpy as np
from common import ratings, complaints, outdir
import core
from scipy.interpolate import interp1d
df=ratings(); cp=complaints(); W={s:df[df['sample']==s].groupby(['complaint_id','model']).expected_score.mean().unstack() for s in('screening','held_out')}
W['screening12']=W['screening'][W['held_out'].columns]; C=[.05,.1,.2,.3,.4,.5]; out={}
grid=np.linspace(0,1,401)[:-1]; tab={}
def cop(rho,c):
    if c not in tab: tab[c]=interp1d(np.r_[grid,1],np.r_[[core.gaussian_copula_overlap(r,c) for r in grid],1])
    return tab[c](np.clip(rho,0,1))
def stats(X):
    N=len(X); rho=core.upper(core.spearman_matrix(X)); o={}
    for c in C[:3]:
        k=core.kcap(N,c); ov=core.upper(core.pair_overlap(core.topk(X,k),k)); g=cop(rho,k/N)
        o[c]=(np.median(core.chance_corrected(ov,k/N)),np.median(core.chance_corrected(g,k/N)),np.median(ov-g),np.mean(ov-g))
    ob=o[.2][0]-o[.05][0]; ex=o[.2][1]-o[.05][1]
    return dict(obs=ob,exp=ex,excess=ob-ex,resid5=o[.05][2],resid5mean=o[.05][3],resid10=o[.1][2],resid20=o[.2][2],k5=o[.05][0],k5exp=o[.05][1])
rng=np.random.default_rng(20261226)
for s,w in W.items():
    X=w.values; N,M=X.shape; fl=[]
    for c in C:
        k=core.kcap(N,c); mx=round((1-core.upper(core.pair_overlap(core.topk(X,k),k)).min())*k); _,t=core.q_minimax(X,k,True); fl.append(dict(c=c,k=k,max_pair=mx,floor=math.ceil(mx/2),minimax=k-t))
    g=cp.loc[w.index,'stratum'].values; idx=[np.where(g==u)[0] for u in np.unique(g)]
    B=[stats(X[np.concatenate([rng.choice(i,len(i)) for i in idx])]) for _ in range(1000)]
    e=stats(X); out[s]=dict(floor=fl,scarcity={q:dict(est=float(e[q]),ci90=np.percentile([b[q] for b in B],[5,95]).round(4).tolist(),ci95=np.percentile([b[q] for b in B],[2.5,97.5]).round(4).tolist(),gt0=float(np.mean([b[q]>0 for b in B]))) for q in e})
r1=np.random.default_rng(1); h=[]
for _ in range(40):
    X=W['screening'].values[:,r1.permutation(31)[:15]]; mx=50-round(core.upper(core.pair_overlap(core.topk(X,50),50)).min()*50); _x,t=core.q_minimax(X,50,True); h.append((50-t)-math.ceil(mx/2))
out['random_15_model_panels_20pct']=dict(panels=40,at_floor=int(sum(x==0 for x in h)),max_excess_places=int(max(h)))
z=[x for s in W for x in out[s]['floor']]; out['summary']=dict(combinations=len(z),at_floor=sum(x['minimax']==x['floor'] for x in z),max_excess_places=max(x['minimax']-x['floor'] for x in z))
json.dump(out,open(os.path.join(outdir(),'scarcity_floor.json'),'w'),indent=1); print('scarcity_floor.json written')
