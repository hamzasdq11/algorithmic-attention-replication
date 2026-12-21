"""POST HOC (22 December 2026, added in v1.1.0). Robustness checks of Section 4.8: noise, near-ties, small panels, length.
Written after the main results of both samples were known; not part of the frozen analysis. Measures were written down
before this script was first run, and every check that was run is reported.
O1 noise floor: split the 16 stems into two random halves (both blocks kept, 16 prompts per half). Turnover of half-queues WITHIN a model vs BETWEEN two models on different halves (same prompt count). 200 splits. Excess = between - within. Complaint bootstrap (500) for the CI.
O2 depth: over ordered model pairs, share of a's queue that b ranks (i) outside top 30%, (ii) in the bottom half; share of complaints in some model's top 10% and another's bottom half; queue churn if a +-5 percentage-point band around the cutoff is forgiven.
O3 small panel: m random models; contested set within panel; recall and precision against the contested set of the models NOT in the panel; share of pool flagged. 500 draws.
O4 length: Spearman(score, tokens) per model; between-model turnover before/after residualising each model's rank on rank of length."""
import itertools, json, os
import numpy as np
from common import ratings, outdir
from core import topk
from scipy.stats import rankdata
rng=np.random.default_rng(20261225); d=ratings(); out={}
def T(Sa,Sb): return 1-(Sa.T.astype(float)@Sb)/Sa.sum(0)[0]
for s in ['screening','held_out']:
    q=d[d['sample']==s]; w=q.pivot_table(index=['complaint_id','model'],columns=['paraphrase','spec_level'],values='expected_score')
    N=250; M=w.index.levels[1].size; ids,mods=w.index.levels; X=w.values.reshape(N,M,16,2); F=X.mean((2,3)); o={}
    off=~np.eye(M,dtype=bool)
    halves=[]
    for _ in range(200):
        p=rng.permutation(16); halves.append((X[:,:,p[:8]].mean((2,3)),X[:,:,p[8:]].mean((2,3))))
    def o1(idx,hs):
        W=[];B=[];k=round(.2*len(idx))
        for a,b in hs:
            t=T(topk(a[idx],k),topk(b[idx],k)); W.append(np.diag(t)); B.append(t[off].mean())
        return np.mean(W,0),np.mean(B)
    W,B=o1(np.arange(N),halves); bs=[]
    for _ in range(500):
        i=rng.integers(0,N,N); a,b=o1(i,[halves[rng.integers(200)]]); bs.append((a.mean(),b,b-a.mean()))
    o['O1']=dict(within_mean=W.mean(),within_max_model=W.max(),between=B,excess=B-W.mean(),excess_ci=np.percentile([x[2] for x in bs],[2.5,97.5]).tolist(),ratio=B/W.mean())
    R=np.apply_along_axis(rankdata,0,-F); S=topk(F,50); r30=[];r50=[];band=[]
    for a,b in itertools.permutations(range(M),2):
        z=R[S[:,a],b]; r30.append((z>75).mean()); r50.append((z>125).mean()); band.append((z>62.5).mean())
    best=R.min(1);worst=R.max(1)
    o['O2']=dict(turnover=float(T(S,S)[off].mean()),beyond_25pct=np.mean(band),beyond_30pct=np.mean(r30),bottom_half=np.mean(r50),pool_top10_and_bottomhalf=((best<=25)&(worst>125)).mean(),of_ever_selected_bottomhalf=((best<=50)&(worst>125)).sum()/(best<=50).sum())
    o3={}
    for m in [2,3,5,7]:
        L=[]
        for _ in range(500):
            p=rng.permutation(M); a=S[:,p[:m]].mean(1); b=S[:,p[m:]].mean(1); fa=(a>0)&(a<1); fb=(b>0)&(b<1); un=a>0
            L.append((fa.mean(),(fa&fb).sum()/fb.sum(),(fa&fb).sum()/fa.sum(),fb.mean(),(un&(b>0)).sum()/(b>0).sum()))
        o3[m]=dict(zip(['flagged_share','recall','precision','base_rate','coverage_ever_selected'],np.mean(L,0)))
    o['O3']=o3
    tok=q.groupby(['complaint_id','model']).input_tokens.mean().unstack(); L=rankdata(tok.apply(rankdata).mean(axis=1).values)
    rho=np.array([np.corrcoef(rankdata(F[:,j]),L)[0,1] for j in range(M)])
    Z=np.apply_along_axis(rankdata,0,F); l=(L-L.mean())/L.std(); Zr=Z-Z.mean(0)-np.outer(l,(l[:,None]*(Z-Z.mean(0))).mean(0))
    A=S.mean(1)
    con=(A>0)&(A<1)
    o['O4']=dict(rho_median=np.median(rho),rho_min=rho.min(),rho_max=rho.max(),turnover_raw=float(T(S,S)[off].mean()),turnover_len_adj=float(T(topk(Zr,50),topk(Zr,50))[off].mean()),len_overlap_queue=float((topk(l[:,None],50)[:,0][:,None]&S).sum(0).mean()/50),median_len_rank_contested=np.median(L[con]),median_len_rank_excluded=np.median(L[A==0]))
    out[s]=o
json.dump(out,open(os.path.join(outdir(),'robustness_checks.json'),'w'),indent=1,default=float); print('robustness_checks.json written')
