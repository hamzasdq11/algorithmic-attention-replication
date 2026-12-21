"""POST HOC (22 December 2026, added in v1.1.0). Relief analysis of Section 4.8.
Written after the main results were known; not part of the frozen analysis. The tests were written down before this script
was first run, but relief rates by selection class were already part of the earlier output (results/*/results.json).
Capacity 20% (k=50); outcome: company-reported relief (monetary or non-monetary); both samples, all models in each.
P1 (primary) contested (0<A<1) vs consensus exclusion (A=0): stratum-adjusted relief difference, stratified permutation p (two-sided).
P2 is A_i associated with relief within stratum? stratified permutation on the within-stratum covariance; AUC.
P3 do model queues differ in relief rate more than chance? SD across models of queue relief rate; relief permuted within stratum.
P4 stakes: share of all relief complaints that are contested / never selected / always selected.
P5 relief rate of majority queue vs mean single model. Pooled = both samples, sample x stratum strata.
No multiplicity correction is applied; P1 is the only primary test. 20,000 permutations; 5,000 stratified bootstraps."""
import json, os
import numpy as np
from common import ratings, complaints, outdir
from core import topk
from scipy.stats import rankdata, norm
rng=np.random.default_rng(20261224)
d=ratings(); c=complaints()
P={}
for s in ['screening','held_out']:
    X=d[d['sample']==s].groupby(['complaint_id','model']).expected_score.mean().unstack()
    S=topk(X.values,50); P[s]=dict(S=S,A=S.mean(1),r=c.loc[X.index].relief.values.astype(float),g=(s+c.loc[X.index].stratum).values,ids=X.index)
P['pooled']=dict(A=np.r_[P['screening']['A'],P['held_out']['A']],r=np.r_[P['screening']['r'],P['held_out']['r']],g=np.r_[P['screening']['g'],P['held_out']['g']])
def perm(r,G):
    o=r.copy()
    for i in G: o[i]=rng.permutation(r[i])
    return o
def adj(r,a,b,G):
    n=w=0
    for i in G:
        x,y=r[i][a[i]],r[i][b[i]]
        if len(x) and len(y): t=len(x)*len(y)/(len(x)+len(y)); n+=t*(x.mean()-y.mean()); w+=t
    return n/w
def auc(r,A):
    k=rankdata(A); n1=r.sum(); return (k[r==1].sum()-n1*(n1+1)/2)/(n1*(len(r)-n1))
out={}
for s,q in P.items():
    A,r,g=q['A'],q['r'],q['g']; G=[np.where(g==h)[0] for h in np.unique(g)]
    con,ex,pri=(A>0)&(A<1),A==0,A==1; o={}
    o['class']={n:(int(m.sum()),int(r[m].sum()),round(100*r[m].mean(),1)) for n,m in [('exclusion',ex),('contested',con),('priority',pri)]}
    o['by_stratum']={h.replace('screening','').replace('held_out',''):(round(100*r[i].mean()),round(100*con[i].mean())) for h,i in zip(np.unique(g),G)} if s!='pooled' else None
    est=adj(r,con,ex,G); Ac=A.copy()
    for i in G: Ac[i]-=A[i].mean()
    cov=(Ac*r).sum(); pp=[];pc=[];sd=[]
    if 'S' in q: S=q['S']; qr=(S*r[:,None]).sum(0)/50; sd0=qr.std()
    for _ in range(20000):
        x=perm(r,G); pp.append(adj(x,con,ex,G)); pc.append((Ac*x).sum())
        if 'S' in q: sd.append(((S*x[:,None]).sum(0)/50).std())
    pp=np.array(pp);pc=np.array(pc)
    bs=[]
    for _ in range(5000):
        J=[rng.choice(i,len(i)) for i in G]; bs.append(adj(r,con,ex,J))
    o['P1']=dict(raw=r[con].mean()-r[ex].mean(),adj=est,ci95=np.percentile(bs,[2.5,97.5]).tolist(),p=float((abs(pp)>=abs(est)-1e-12).mean()),mde80=2.8*pp.std())
    o['P2']=dict(auc=auc(r,A),p=float((abs(pc)>=abs(cov)-1e-12).mean()),sign=float(np.sign(cov)))
    o['P4']={n:float(r[m].sum()/r.sum()) for n,m in [('exclusion',ex),('contested',con),('priority',pri)]}; o['n_relief']=int(r.sum()); o['base']=r.mean()
    if 'S' in q:
        o['P3']=dict(min=qr.min(),max=qr.max(),mean=qr.mean(),sd=sd0,sd_null=np.mean(sd),p=float((np.array(sd)>=sd0-1e-12).mean()))
        b=np.argsort(-(A*1000+rankdata(-np.arange(len(A)))/1000),kind='stable')[:50]; o['P5']=dict(majority=r[b].mean(),single_mean=qr.mean())
    out[s]=o
json.dump(out,open(os.path.join(outdir(),'relief.json'),'w'),indent=1,default=float); print('relief.json written')
