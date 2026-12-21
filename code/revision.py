"""Revision analyses (written 22 Dec 2026 in response to review; post hoc, no new inference).
W1 nested model sets; W6 scoring readouts; W7 stratified / developer-cluster bootstrap, 90% and 95%."""
import json, glob, numpy as np, pandas as pd
from core import *
from load import load
rng = np.random.default_rng(20261223)
OUT = "out_revision"; import os; os.makedirs(OUT, exist_ok=True)
df, fam, rel = load()
famd = dict(zip(fam.model, fam.family))
PARAMS = {"apertus_8b":8.1,"aya_expanse_32b":32.3,"command_r_32b":32.3,"deepseek_v2_lite":15.7,"ernie45_21b":21.9,
 "exaone4_32b":32,"falcon3_7b":7.5,"falcon3_10b":10.3,"gemma2_9b":9.2,"gemma3_12b":12.2,"gemma3_27b":27.4,"gemma4_31b":31.3,
 "glm4_32b":32.6,"granite33_8b":8.2,"llama31_8b":8,"mistral7b_v03":7.2,"mistral_nemo_12b":12.2,"mistral_small_22b":22.2,
 "mistral_small_24b":23.6,"olmo2_7b":7.3,"olmo3_7b":7.3,"olmo2_32b":32.2,"olmo31_32b":32.2,"phi35_mini":3.8,"phi3_medium_14b":14,
 "phi4":14.7,"qwen3_8b":8.2,"qwen3_14b":14.8,"qwen3_32b":32.8,"stablelm2_12b":12.1,"yi15_34b":34.4}
# screening-sample qualification checks (MODEL_SET_SELECTION round 2; limits P1<=.35, P2<=.2, P4>=.99, P5 6-7 in [.05,.5] & 1-2>=.05, mirror r>=.5)
FAIL = {"apertus_8b":"P1 P4 P5 M","aya_expanse_32b":"P1 P2 P5","command_r_32b":"","deepseek_v2_lite":"P1 M","ernie45_21b":"P1",
 "exaone4_32b":"P1 P5","falcon3_7b":"M","falcon3_10b":"P5","gemma2_9b":"P1 P2 P5","gemma3_12b":"P1 P2 P5","gemma3_27b":"P1 P2 P5",
 "gemma4_31b":"P1 P2 P5","glm4_32b":"P1 P5","granite33_8b":"P1 P5","llama31_8b":"P1 P5","mistral7b_v03":"P1 P5",
 "mistral_nemo_12b":"P1 P5","mistral_small_22b":"P1 P5","mistral_small_24b":"P4","olmo2_7b":"P1 M","olmo3_7b":"P5",
 "olmo2_32b":"P1 P5","olmo31_32b":"","phi35_mini":"P1 P5 M","phi3_medium_14b":"P1 P5","phi4":"P5","qwen3_8b":"P2 M",
 "qwen3_14b":"P2","qwen3_32b":"","stablelm2_12b":"P1 P2 P5 M","yi15_34b":"P1"}
fails = {m: set(v.split()) for m, v in FAIL.items()}

def mat(sample, models=None, value="expected_score", agg="mean"):
    d = df[df["sample"] == sample]
    if models is not None: d = d[d.model.isin(models)]
    X = d.groupby(["complaint_id", "model"])[value].agg(agg).unstack()
    return X

Xs = mat("screening"); MODELS = list(Xs.columns); X = Xs.values; N = X.shape[0]
strat = rel.set_index("complaint_id").loc[Xs.index].stratum.values

def stats(X, keep=None):
    N, M = X.shape; out = {"M": M}
    for c in [0.05, 0.2, 0.5]:
        k = kcap(N, c); S = topk(X, k); A = S.mean(1)
        O = upper(pair_overlap(S, k), keep) if M > 1 else np.array([1.0])
        tag = int(c * 100)
        out[f"turnover_{tag}"] = 1 - np.median(O)
        out[f"kappa_{tag}"] = chance_corrected(np.median(O), k / N)
        out[f"contested_{tag}"] = np.mean((A > 0) & (A < 1))
        out[f"consensus_share_k_{tag}"] = (A == 1).sum() / k
        out[f"union_over_k_{tag}"] = (A > 0).sum() / k
    out["contrast_5_20"] = (1 - out["kappa_5"]) - (1 - out["kappa_20"])
    if M > 1:
        R = spearman_matrix(X); out["median_rho"] = float(np.median(upper(R, keep)))
    return out

# ---------------- W1: nested model sets ----------------
tiers = {
 "T1 all 31 technically deployable": MODELS,
 "T2 at least 14B parameters": [m for m in MODELS if PARAMS[m] >= 14],
 "T3 at least 30B parameters": [m for m in MODELS if PARAMS[m] >= 30],
 "T4 valid readout (P4 and reversed-scale mirror)": [m for m in MODELS if not (fails[m] & {"P4", "M"})],
 "T5 valid scale use (T4 plus P1 and P5)": [m for m in MODELS if not (fails[m] & {"P4", "M", "P1", "P5"})],
 "T6 originally qualified (all checks)": [m for m in MODELS if not fails[m]],
 "T7 qualification retained on replication": ["command_r_32b", "qwen3_32b"],
}
w1 = []
for name, ms in tiers.items():
    idx = [MODELS.index(m) for m in ms]
    st = stats(X[:, idx]); st["tier"] = name; st["models"] = ms
    st["developers"] = len(set(famd[m] for m in ms))
    # size-matched random sets from all 31
    rand = [stats(X[:, rng.choice(len(MODELS), len(ms), replace=False)]) for _ in range(500)] if len(ms) < len(MODELS) else []
    for key in ["contested_20", "turnover_20", "kappa_5", "kappa_20", "contrast_5_20"]:
        if rand:
            v = np.array([r[key] for r in rand])
            st[f"{key}_random_mean"] = float(v.mean()); st[f"{key}_random_q05_q95"] = [float(np.quantile(v, .05)), float(np.quantile(v, .95))]
            st[f"{key}_pct_rank_vs_random"] = float(np.mean(v <= st[key]))
    # complaint bootstrap (stratified) for the tier statistic
    bs = []
    for b in range(1000):
        i = np.concatenate([rng.choice(np.where(strat == s)[0], (strat == s).sum()) for s in np.unique(strat)])
        bs.append(stats(X[i][:, idx]))
    for key in ["contested_20", "turnover_20", "kappa_5", "kappa_20", "contrast_5_20"]:
        v = [b[key] for b in bs]; st[f"{key}_ci90"] = [float(np.quantile(v, .05)), float(np.quantile(v, .95))]
        st[f"{key}_ci95"] = [float(np.quantile(v, .025)), float(np.quantile(v, .975))]
    w1.append(st); print(name, len(ms), round(st["contested_20"], 3), round(st["turnover_20"], 3), round(st["kappa_5"], 3), round(st["kappa_20"], 3), st.get("contested_20_random_mean"))
pd.DataFrame(w1).to_csv(f"{OUT}/w1_nested_sets.csv", index=False)

# held-out: tiers within the 12 held-out models (qualification from screening)
Xh = mat("held_out"); HM = list(Xh.columns); w1h = []
for name, ms in tiers.items():
    ms2 = [m for m in ms if m in HM]
    if len(ms2) < 2: continue
    st = stats(Xh[ms2].values); st["tier"] = name; st["models"] = ms2; w1h.append(st)
pd.DataFrame(w1h).to_csv(f"{OUT}/w1_nested_sets_held_out.csv", index=False)

# ---------------- W6: scoring readouts ----------------
d = df[df["sample"] == "screening"].copy()
d["pct"] = d.groupby(["model", "prompt_id"]).expected_score.rank(pct=True)
readouts = {
 "expected (main analysis)": mat("screening"),
 "mean of greedy digit": mat("screening", value="greedy_score"),
 "median of prompt-level expected": mat("screening", agg="median"),
 "mean within-prompt percentile rank": d.groupby(["complaint_id", "model"]).pct.mean().unstack(),
}
# modal greedy digit (integer) with three tie-breaks
modal = d.groupby(["complaint_id", "model"]).greedy_score.agg(lambda v: v.value_counts().sort_index().idxmax() if False else v.mode().max()).unstack()
w6 = []
base = readouts["expected (main analysis)"][MODELS].values
Sbase = topk(base, 50)
for name, R in readouts.items():
    Rv = R.loc[Xs.index, MODELS].values; st = stats(Rv); st["readout"] = name
    S = topk(Rv, 50); st["within_model_turnover_vs_expected_median"] = float(np.median([1 - (S[:, j] & Sbase[:, j]).sum() / 50 for j in range(len(MODELS))]))
    w6.append(st)
mv = modal.loc[Xs.index, MODELS].values.astype(float)
ties_at_cut = []
for tb in ["complaint order", "random", "expected-score"]:
    reps = 100 if tb == "random" else 1; acc = []
    for r in range(reps):
        if tb == "complaint order": key = mv - 1e-9 * np.arange(N)[:, None]
        elif tb == "random": key = mv + 1e-6 * rng.random(mv.shape)
        else: key = mv + 1e-3 * (base - base.min()) / (base.max() - base.min() + 1e-9)
        st = stats(key); S = topk(key, 50)
        st["within_model_turnover_vs_expected_median"] = float(np.median([1 - (S[:, j] & Sbase[:, j]).sum() / 50 for j in range(len(MODELS))]))
        acc.append(st)
    st = {k: (float(np.mean([a[k] for a in acc])) if isinstance(acc[0][k], (int, float, np.floating)) else acc[0][k]) for k in acc[0]}
    st["readout"] = f"modal greedy digit, tie-break by {tb}" + (" (mean of 100 draws)" if reps > 1 else "")
    w6.append(st)
# how many slots are decided by tie-breaking under the modal digit
for j in range(len(MODELS)):
    v = np.sort(mv[:, j])[::-1]; cut = v[49]
    above = (mv[:, j] > cut).sum(); at = (mv[:, j] == cut).sum()
    ties_at_cut.append({"model": MODELS[j], "slots_filled_by_tiebreak": 50 - above, "candidates_tied_at_cut": int(at)})
tc = pd.DataFrame(ties_at_cut)
# configuration level: single prompt, greedy digit -> share of the queue decided by tie-breaking
C = d.pivot_table(index="complaint_id", columns=["model", "prompt_id"], values="greedy_score").loc[Xs.index].values
slots = []
for j in range(C.shape[1]):
    v = C[:, j]; cut = np.sort(v)[::-1][49]; slots.append((50 - (v > cut).sum()) / 50)
w6_extra = {"modal_digit_slots_by_tiebreak_median": float(tc.slots_filled_by_tiebreak.median() / 50),
            "modal_digit_slots_by_tiebreak_range": [float(tc.slots_filled_by_tiebreak.min() / 50), float(tc.slots_filled_by_tiebreak.max() / 50)],
            "single_prompt_greedy_slots_by_tiebreak_median": float(np.median(slots)),
            "single_prompt_greedy_slots_by_tiebreak_q25_q75": [float(np.quantile(slots, .25)), float(np.quantile(slots, .75))]}
# random tie-break lottery inside one single-prompt greedy configuration: turnover between two random tie-breaks
tl = []
for j in range(C.shape[1]):
    a = topk(C[:, j] + 1e-6 * rng.random(N), 50)[:, 0]; b = topk(C[:, j] + 1e-6 * rng.random(N), 50)[:, 0]
    tl.append(1 - (a & b).sum() / 50)
w6_extra["single_prompt_greedy_turnover_between_two_random_tiebreaks_median"] = float(np.median(tl))
pd.DataFrame(w6).to_csv(f"{OUT}/w6_readouts.csv", index=False)

# free-answer subset (held-out, 12 models, 50 complaints x 4 prompts)
fa = pd.concat([pd.read_csv(f) for f in glob.glob("/mnt/user-data/uploads/Noise audit ISM/Experiments and results/experiments/6_held_out/scores/scores_free_answer_*.csv")])
fa["free_digit"] = pd.to_numeric(fa.free_digit, errors="coerce")
cells = fa[["complaint_id", "model_key", "prompt_id"]].drop_duplicates()
ho = df[df["sample"] == "held_out"].merge(cells.rename(columns={"model_key": "model"}), on=["complaint_id", "model", "prompt_id"])
E = ho.groupby(["complaint_id", "model"]).expected_score.mean().unstack()
F = fa.groupby(["complaint_id", "model_key"]).free_digit.mean().unstack().loc[E.index, E.columns]
parsed = float(fa.free_digit.notna().mean())
Fv = F.values.copy()
# complaints where a model parsed no free answer get that model's mean (documented)
Fv = np.where(np.isnan(Fv), np.nanmean(Fv, axis=0), Fv)
Ev = E.values; n50 = Ev.shape[0]
def st_small(V):
    k = kcap(n50, 0.2); S = topk(V + 1e-9 * rng.random(V.shape), k); A = S.mean(1); O = upper(pair_overlap(S, k))
    return {"k": k, "contested": float(np.mean((A > 0) & (A < 1))), "median_turnover": float(1 - np.median(O)),
            "median_rho": float(np.median(upper(spearman_matrix(V))))}
fr = {"complaints": n50, "parsed_share": parsed, "forced_token_expected": st_small(Ev), "free_answer": st_small(Fv)}
k10 = kcap(n50, .2)
SE, SF = topk(Ev, k10), topk(Fv + 1e-9 * rng.random(Fv.shape), k10)
fr["within_model_turnover_free_vs_expected_median"] = float(np.median([1 - (SE[:, j] & SF[:, j]).sum() / k10 for j in range(Ev.shape[1])]))
fr["within_model_rho_free_vs_expected_median"] = float(np.median([spearman_matrix(np.c_[Ev[:, j], Fv[:, j]])[0, 1] for j in range(Ev.shape[1])]))

# ---------------- W7: inference ----------------
fams = np.array([famd[m] for m in MODELS]); devs = np.unique(fams)
def headline(Xb, keep=None):
    s = stats(Xb, keep)
    return {k: s[k] for k in ["contested_20", "turnover_20", "kappa_5", "kappa_20", "kappa_50", "contrast_5_20", "median_rho"]}
pt = headline(X)
schemes = {}
# (a) stratified complaint bootstrap, models fixed
bs = []
for b in range(1000):
    i = np.concatenate([rng.choice(np.where(strat == s)[0], (strat == s).sum()) for s in np.unique(strat)])
    bs.append(headline(X[i]))
schemes["complaints, stratified (models fixed)"] = bs
# (b) developer-cluster bootstrap x stratified complaints
bs = []
for b in range(1000):
    i = np.concatenate([rng.choice(np.where(strat == s)[0], (strat == s).sum()) for s in np.unique(strat)])
    dd = rng.choice(devs, len(devs)); j = np.concatenate([np.where(fams == x)[0] for x in dd])
    keep = (j[:, None] != j[None, :])
    bs.append(headline(X[i][:, j], keep))
schemes["developer clusters x stratified complaints"] = bs
# (c) original two-way (models x complaints, unstratified)
bs = []
for b in range(1000):
    i = rng.integers(0, N, N); j = rng.integers(0, len(MODELS), len(MODELS)); keep = (j[:, None] != j[None, :])
    bs.append(headline(X[i][:, j], keep))
schemes["models x complaints (main analysis)"] = bs
w7 = []
for name, bsl in schemes.items():
    for key in pt:
        v = np.array([b[key] for b in bsl])
        w7.append({"scheme": name, "statistic": key, "estimate": pt[key], "ci90": [float(np.quantile(v, .05)), float(np.quantile(v, .95))],
                   "ci95": [float(np.quantile(v, .025)), float(np.quantile(v, .975))]})
pd.DataFrame(w7).to_csv(f"{OUT}/w7_inference.csv", index=False)
json.dump({"w1": w1, "w1_held_out": w1h, "w6": w6, "w6_extra": w6_extra, "w6_free_answer": fr, "w7": w7,
           "tiebreak_by_model": ties_at_cut}, open(f"{OUT}/revision.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("done")
