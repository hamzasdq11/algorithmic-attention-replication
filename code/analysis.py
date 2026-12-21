"""Run Studies 1-5 on one sample. Usage: python3 analysis.py screening|held_out|screening12 OUTDIR"""
import sys, json, itertools, time
import numpy as np, pandas as pd
from core import *
from load import load

SAMPLE, OUT = sys.argv[1], sys.argv[2]
B = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
SPLITS = int(sys.argv[4]) if len(sys.argv) > 4 else 300
SEED = 20261221
CAPS = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
FINE = np.round(np.arange(0.02, 0.981, 0.02), 2)
import os; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(SEED)

df, fam, rel = load()
HELD12 = sorted(df[df["sample"] == "held_out"].model.unique())
samp = "screening" if SAMPLE.startswith("screening") else "held_out"
d = df[df["sample"] == samp]
if SAMPLE == "screening12": d = d[d.model.isin(HELD12)]
Xdf = d.groupby(["complaint_id", "model"]).expected_score.mean().unstack()
models = list(Xdf.columns); X = Xdf.values; N, M = X.shape
famd = dict(zip(fam.model, fam.family)); fams = np.array([famd[m] for m in models])
relief = rel.set_index("complaint_id").loc[Xdf.index]
R = {"sample": SAMPLE, "N": N, "M": M, "models": models, "developers": int(len(set(fams))),
     "ratings": int(len(d)), "prompts": int(d.prompt_id.nunique()), "seed": SEED, "B": B}
k20 = kcap(N, 0.2)

def summ(v):
    v = np.asarray(v, float)
    return {"median": float(np.median(v)), "mean": float(v.mean()), "q25": float(np.quantile(v, .25)),
            "q75": float(np.quantile(v, .75)), "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}

def core_stats(X, c, keep=None):
    """statistics that are bootstrapped: per capacity c"""
    N, M = X.shape; k = kcap(N, c); S = topk(X, k); A = S.mean(1)
    O = upper(pair_overlap(S, k), keep)
    cls = classify(A)
    return {"k": k,
            "median_shared": np.median(O), "median_turnover": 1 - np.median(O),
            "mean_turnover": 1 - O.mean(),
            "chance_corrected_shared": chance_corrected(np.median(O), k / N),
            "contested_share_pool": np.mean((A > 0) & (A < 1)),
            "consensus_priority_n": int((A == 1).sum()),
            "consensus_priority_share_of_k": (A == 1).sum() / k,
            "model_sensitive_n": int((cls == "model_sensitive_priority").sum()),
            "model_dependent_exclusion_n": int((cls == "model_dependent_exclusion").sum()),
            "consensus_exclusion_n": int((A == 0).sum()),
            "union_over_k": ((A > 0).sum()) / k,
            "exposure_sum_over_k": (A * (1 - A)).sum() / k}

def boot(fun, X, B, two_way=True):
    """two-way bootstrap: resample complaints and models; pairs of a model with
    its own copy are dropped from pairwise statistics."""
    N, M = X.shape; out = []
    for b in range(B):
        i = rng.integers(0, N, N)
        j = rng.integers(0, M, M) if two_way else np.arange(M)
        keep = (j[:, None] != j[None, :])
        out.append(fun(X[i][:, j], keep))
    return out

def ci(vals, lo=.05, hi=.95):
    v = np.asarray(vals, float); return [float(np.quantile(v, lo)), float(np.quantile(v, hi))]

t0 = time.time()
# ================= Study 1: the model lottery =================
S20 = topk(X, k20); A20 = S20.mean(1); cls20 = classify(A20)
cpx = pd.DataFrame({"complaint_id": Xdf.index, "A_20": A20, "class_20": cls20,
                    "stratum": relief.stratum.values, "relief": relief.relief.values,
                    "borda_rank": rankdata(ranks_desc(X).mean(1)),
                    "mean_score": X.mean(1), "sd_across_models_z": zcols(X).std(1)})
for c in CAPS: cpx[f"A_{int(c*100)}"] = topk(X, kcap(N, c)).mean(1)
tok = d.groupby("complaint_id").input_tokens.mean().loc[Xdf.index].values
cpx["input_tokens"] = tok
cpx.to_csv(f"{OUT}/complaint_selection_frequencies.csv", index=False)
R["study1"] = {"k": k20, "class_counts": pd.Series(cls20).value_counts().to_dict(),
               "contested_n": int(((A20 > 0) & (A20 < 1)).sum()),
               "contested_share_of_pool": float(((A20 > 0) & (A20 < 1)).mean()),
               "ever_selected_n": int((A20 > 0).sum()),
               "A_hist": np.histogram(A20, bins=np.linspace(0, 1, 11))[0].tolist(),
               "prop1_check": {"empirical_mean_turnover_distinct_pairs": float(1 - upper(pair_overlap(S20, k20)).mean()),
                               "identity": float((A20 * (1 - A20)).sum() / k20 * M / (M - 1))}}
# configuration level: model x prompt (each deployed configuration = 1 model + 1 prompt)
C = d.pivot_table(index="complaint_id", columns=["model", "prompt_id"], values="expected_score").loc[Xdf.index]
cm = np.array([m for m, p in C.columns]); Cx = C.values
Sc = topk(Cx, k20); Ac = Sc.mean(1)
p_im = np.stack([Sc[:, cm == m].mean(1) for m in models], 1)          # N x M
between = ((p_im - Ac[:, None]) ** 2).mean(1).sum() / k20
within = (p_im * (1 - p_im)).mean(1).sum() / k20
tot = (Ac * (1 - Ac)).sum() / k20
# prompt lottery within each model
within_contested = [np.mean((p_im[:, j] > 0) & (p_im[:, j] < 1)) for j in range(M)]
R["study1"]["configuration_level"] = {
    "configurations": int(Cx.shape[1]),
    "contested_share_of_pool": float(np.mean((Ac > 0) & (Ac < 1))),
    "consensus_priority_n": int((Ac == 1).sum()), "ever_selected_n": int((Ac > 0).sum()),
    "class_counts": pd.Series(classify(Ac)).value_counts().to_dict(),
    "expected_turnover_random_config_pair": float(tot),
    "decomposition": {"between_model": float(between), "within_model_prompt": float(within),
                      "share_between_model": float(between / tot)},
    "prompt_lottery_within_model_contested_share": summ(within_contested),
    "model_level_contested_share": float(np.mean((A20 > 0) & (A20 < 1)))}
# who is exposed: strata and relief (exploratory description)
grp = cpx.groupby("class_20").agg(n=("A_20", "size"), relief_rate=("relief", "mean"),
                                  mean_tokens=("input_tokens", "mean")).reset_index()
R["study1"]["by_class"] = grp.to_dict("records")
strat = cpx.stratum.values; st_names = sorted(set(strat))
qshare = {s: [S20[strat == s, j].sum() / k20 for j in range(M)] for s in st_names}
R["study1"]["stratum_share_of_queue_across_models"] = {s: summ(v) for s, v in qshare.items()}
R["study1"]["stratum_contested_share"] = {s: float(np.mean((A20[strat == s] > 0) & (A20[strat == s] < 1))) for s in st_names}
R["study1"]["relief_rate_of_queue_across_models"] = summ([relief.relief.values[S20[:, j]].mean() for j in range(M)])
R["study1"]["relief_rate_pool"] = float(relief.relief.mean())
pd.DataFrame(qshare, index=models).to_csv(f"{OUT}/stratum_share_by_model_k20.csv")
print("study1", time.time() - t0)

# ================= Study 2: capacity =================
cap_rows = []
for c in FINE:
    s = core_stats(X, c); s["c"] = float(c); cap_rows.append(s)
cap = pd.DataFrame(cap_rows); cap.to_csv(f"{OUT}/capacity_curve_point.csv", index=False)
# per-model distance to everyone else at each capacity
bs = boot(lambda Xb, keep: [core_stats(Xb, c, keep) for c in CAPS], X, B)
cap_ci = {}
for ci_i, c in enumerate(CAPS):
    pt = core_stats(X, c)
    cap_ci[str(c)] = {key: {"est": float(pt[key]), "ci90": ci([b[ci_i][key] for b in bs])}
                      for key in pt if key != "k"}
    cap_ci[str(c)]["k"] = pt["k"]
# contrasts in chance-corrected disagreement (1 - kappa)
def dis(b, c): return 1 - b[CAPS.index(c)]["chance_corrected_shared"]
contr = {}
for a, b_ in [(0.05, 0.20), (0.10, 0.20), (0.20, 0.50), (0.05, 0.50)]:
    pt = (1 - core_stats(X, a)["chance_corrected_shared"]) - (1 - core_stats(X, b_)["chance_corrected_shared"])
    contr[f"{a}_minus_{b_}"] = {"est": float(pt), "ci90": ci([dis(b, a) - dis(b, b_) for b in bs]),
                               "share_boot_gt0": float(np.mean([dis(b, a) - dis(b, b_) > 0 for b in bs]))}
R["study2"] = {"by_capacity": cap_ci, "chance_corrected_contrasts": contr,
               "peak_chance_corrected_disagreement_c": float(cap.c[np.argmax(1 - cap.chance_corrected_shared)])}
print("study2", time.time() - t0)

# ================= Study 3: agreement-decision paradox =================
Rho = spearman_matrix(X); iu = np.triu_indices(M, 1)
rows = []
for a, b_ in zip(*iu):
    r = {"model_a": models[a], "model_b": models[b_], "same_developer": fams[a] == fams[b_],
         "spearman": Rho[a, b_]}
    for c in CAPS:
        k = kcap(N, c); S = topk(X[:, [a, b_]], k)
        sh = (S[:, 0] & S[:, 1]).sum() / k
        r[f"shared_{int(c*100)}"] = sh
        r[f"copula_pred_{int(c*100)}"] = gaussian_copula_overlap(Rho[a, b_], c)
        r[f"max_turnover_bound_{int(c*100)}"] = max_turnover_given_rho(N, k, Rho[a, b_]) / k
    rows.append(r)
pairs = pd.DataFrame(rows); pairs.to_csv(f"{OUT}/model_pairs.csv", index=False)
x = pairs.spearman.values; y = 1 - pairs.shared_20.values
sl, ic = np.polyfit(x, y, 1); r2 = np.corrcoef(x, y)[0, 1] ** 2
resid = pairs.shared_20 - pairs.copula_pred_20
def s3_boot(Xb, keep):
    Mb = Xb.shape[1]; Rb = spearman_matrix(Xb); Sb = topk(Xb, k20); Ob = pair_overlap(Sb, k20)
    iu_ = np.triu_indices(Mb, 1); kp = keep[iu_]
    rho = Rb[iu_][kp]; sh = Ob[iu_][kp]
    return {"median_rho": np.median(rho), "median_turnover": 1 - np.median(sh),
            "median_copula_resid": np.median(sh - np.array([gaussian_copula_overlap(v, .2) for v in rho])) if len(rho) < 2000 else np.nan,
            "share_pairs_rho_ge_080_turnover_ge_025": np.mean((rho >= .8) & (1 - sh >= .25)) / max(np.mean(rho >= .8), 1e-9)}
bs3 = boot(s3_boot, X, min(B, 300))
R["study3"] = {
    "spearman": summ(x), "turnover_20": summ(y), "kendalls_w": None,
    "pairs_rho_ge_0.80": int((x >= .8).sum()),
    "turnover_20_among_rho_ge_0.80": summ(y[x >= .8]) if (x >= .8).any() else None,
    "share_of_rho_ge_0.80_pairs_with_turnover_ge_25pct": float(np.mean(y[x >= .8] >= .25)) if (x >= .8).any() else None,
    "ols_turnover_on_rho": {"slope": float(sl), "intercept": float(ic), "r2": float(r2)},
    "copula_residual_shared_20": summ(resid),
    "same_vs_diff_developer_turnover_20": {"same": summ(y[pairs.same_developer]) if pairs.same_developer.any() else None,
                                          "different": summ(y[~pairs.same_developer])},
    "bound": {"max_turnover_at_median_rho_20": float(max_turnover_given_rho(N, k20, np.median(x)) / k20),
              "rho_needed_for_turnover_le_10pct": float(1 - 12 * (0.1 * k20) ** 3 / (N * (N**2 - 1))),
              "rho_needed_for_turnover_le_25pct": float(1 - 12 * (0.25 * k20) ** 3 / (N * (N**2 - 1))),
              "min_rho_compatible_with_zero_turnover": float(min_rho_zero_turnover(N, k20)),
              "share_pairs_where_bound_allows_full_turnover": float(np.mean(pairs.max_turnover_bound_20 >= 1))},
    "boot": {k_: {"ci90": ci([b[k_] for b in bs3])} for k_ in bs3[0]}}
# Kendall's W
Rk = ranks_desc(X); Ssum = Rk.sum(1); W = 12 * ((Ssum - Ssum.mean()) ** 2).sum() / (M**2 * (N**3 - N))
R["study3"]["kendalls_w"] = float(W)
print("study3", time.time() - t0)

# ================= Studies 4 & 5: architectures, robust queue =================
def build(name, Xs, k):
    return ARCH[name](Xs, k)

def evaluate(k, n_splits):
    res = {}
    Sall = topk(X, k)
    # single models
    single_to_all = []
    for j in range(M):
        tv = turnover(Sall[:, j], np.delete(Sall, j, 1)); single_to_all.append((tv.max(), tv.mean()))
    res["single_model"] = {"worst_case_turnover_vs_other_models": summ([a for a, _ in single_to_all]),
                           "mean_turnover_vs_other_models": summ([b for _, b in single_to_all]),
                           "inference_calls_per_complaint": 32}
    queues = {}
    for name in ARCH:
        q = build(name, X, k); queues[name] = q
        tv = turnover(q, Sall)
        # leave-one-model-out
        loo = [1 - (q & build(name, np.delete(X, j, 1), k)).sum() / k for j in range(M)]
        res[name] = {"worst_case_turnover_vs_models": float(tv.max()), "mean_turnover_vs_models": float(tv.mean()),
                     "loo_turnover": summ(loo), "inference_calls_per_complaint": 32 * M}
    # splits: half A builds, half B evaluates
    sp = {name: {"split_half_turnover": [], "oos_worst": [], "oos_mean": []} for name in list(ARCH) + ["single_model"]}
    for s in range(n_splits):
        perm = rng.permutation(M); a, b_ = perm[: M // 2], perm[M // 2:]
        SB = Sall[:, b_]
        for name in ARCH:
            qa = build(name, X[:, a], k); qb = build(name, X[:, b_], k)
            sp[name]["split_half_turnover"].append(1 - (qa & qb).sum() / k)
            tv = turnover(qa, SB); sp[name]["oos_worst"].append(tv.max()); sp[name]["oos_mean"].append(tv.mean())
        ja, jb = a[0], b_[0]
        sp["single_model"]["split_half_turnover"].append(1 - (Sall[:, ja] & Sall[:, jb]).sum() / k)
        tv = turnover(Sall[:, ja], SB); sp["single_model"]["oos_worst"].append(tv.max()); sp["single_model"]["oos_mean"].append(tv.mean())
    for name, v in sp.items():
        res[name].update({kk: {"mean": float(np.mean(vv)), "ci90_of_splits": ci(vv)} for kk, vv in v.items()})
    # agreement among architectures
    names = list(ARCH)
    res["architecture_pairs_shared"] = {f"{p}|{q}": float((queues[p] & queues[q]).sum() / k) for p, q in itertools.combinations(names, 2)}
    q_mm, t_star = q_minimax(X, k, return_t=True)
    res["minimax_irreducible_worst_case_turnover"] = float(1 - t_star / k)
    return res, queues

arch = {}
for c in CAPS:
    arch[str(c)], qs = evaluate(kcap(N, c), SPLITS if c == 0.2 else max(SPLITS // 3, 50))
    if c == 0.2:
        pd.DataFrame({n: q for n, q in qs.items()}, index=Xdf.index).to_csv(f"{OUT}/architecture_queues_k20.csv")
    print("arch", c, time.time() - t0)
R["study4_5"] = arch

# ensemble size curve: two disjoint Borda ensembles of size m; random vs developer-diverse
def draw_diverse(pool, m):
    pool = list(pool); rng.shuffle(pool); out, seen = [], set()
    for j in pool:
        if fams[j] not in seen: out.append(j); seen.add(fams[j])
        if len(out) == m: return np.array(out)
    return None
size_rows = []
for m in range(1, M // 2 + 1):
    for kind in ["random", "diverse"]:
        vals = []
        for s in range(200):
            perm = rng.permutation(M)
            if kind == "random":
                a, b_ = perm[:m], perm[m:2 * m]
            else:
                a = draw_diverse(perm, m)
                if a is None: break
                rest = np.setdiff1d(perm, a); b_ = draw_diverse(rng.permutation(rest), m)
                if b_ is None: break
            qa, qb = q_borda(X[:, a], k20), q_borda(X[:, b_], k20)
            vals.append(1 - (qa & qb).sum() / k20)
        if len(vals) >= 50:
            size_rows.append({"ensemble_size": m, "kind": kind, "turnover_mean": float(np.mean(vals)),
                              "q05": float(np.quantile(vals, .05)), "q95": float(np.quantile(vals, .95)), "draws": len(vals)})
pd.DataFrame(size_rows).to_csv(f"{OUT}/ensemble_size_curve.csv", index=False)
R["ensemble_size_curve"] = size_rows
print("size", time.time() - t0)

json.dump(R, open(f"{OUT}/results.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("done", time.time() - t0)
