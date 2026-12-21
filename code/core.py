"""Core functions for 'Algorithmic attention under model uncertainty'.
X is an N x M array: rows = complaints, columns = models (or configurations);
higher score = higher priority (scale 1 = weakest ... 7 = strongest).
Ties are broken by row order (stable sort), identically for every column."""
import numpy as np
from scipy.stats import norm, multivariate_normal, rankdata
from scipy.optimize import milp, LinearConstraint, Bounds

def kcap(N, c):
    return int(round(c * N))

def topk(X, k):
    X = np.asarray(X)
    if X.ndim == 1: X = X[:, None]
    order = np.argsort(-X, axis=0, kind="stable")
    S = np.zeros(X.shape, bool)
    S[order[:k], np.arange(X.shape[1])] = True
    return S

def topk_vec(score, k, tiebreak=None):
    score = np.asarray(score, float)
    if tiebreak is None:
        order = np.argsort(-score, kind="stable")
    else:
        order = np.lexsort((-np.asarray(tiebreak, float), -score))
    s = np.zeros(len(score), bool); s[order[:k]] = True
    return s

def selection_freq(S):
    """A_i(k): share of columns whose top-k contains complaint i."""
    return S.mean(axis=1)

def classify(A, hi=0.5):
    """consensus priority (A=1), model-sensitive priority (hi<=A<1),
    model-dependent exclusion (0<A<hi), consensus exclusion (A=0)."""
    out = np.full(len(A), "", object)
    out[A == 1] = "consensus_priority"
    out[(A >= hi) & (A < 1)] = "model_sensitive_priority"
    out[(A > 0) & (A < hi)] = "model_dependent_exclusion"
    out[A == 0] = "consensus_exclusion"
    return out

def pair_overlap(S, k):
    """M x M matrix of shared share |S_a ∩ S_b| / k."""
    Si = S.astype(np.int32)
    return (Si.T @ Si) / k

def upper(Mx, keep=None):
    iu = np.triu_indices(Mx.shape[0], 1)
    v = Mx[iu]
    if keep is not None: v = v[keep[iu]]
    return v

def spearman_matrix(X):
    R = np.apply_along_axis(rankdata, 0, X)
    return np.corrcoef(R, rowvar=False)

def chance_corrected(overlap, c):
    """kappa-type overlap: 0 = what two random queues share, 1 = identical."""
    return (overlap - c) / (1 - c)

def gaussian_copula_overlap(rho_s, c):
    """Expected top-c share in common for a bivariate normal with Spearman rho_s."""
    r = 2 * np.sin(np.pi * rho_s / 6)
    z = norm.ppf(1 - c)
    # P(X>z, Y>z) = 1 - 2*Phi(z) + Phi2(z,z;r)
    p = 1 - 2 * norm.cdf(z) + multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([z, z])
    return p / c

def max_turnover_given_rho(N, k, rho_s):
    """Largest number of top-k swaps compatible with Spearman rho_s (tight bound).
    Swapping m items across the threshold needs sum d^2 >= 2 m^3 (Cauchy-Schwarz),
    attained by exchanging the blocks just above and below the threshold."""
    D = N * (N**2 - 1) * (1 - rho_s) / 6
    m = np.floor((D / 2) ** (1 / 3) + 1e-9)
    return np.minimum(np.minimum(m, k), N - k)

def min_rho_zero_turnover(N, k):
    """Lowest Spearman rho at which two rankings can still share the whole top-k."""
    D = k * (k**2 - 1) / 3 + (N - k) * ((N - k) ** 2 - 1) / 3
    return 1 - 6 * D / (N * (N**2 - 1))

# ---------- aggregation architectures ----------
def zcols(X):
    return (X - X.mean(0)) / X.std(0, ddof=0)

def ranks_desc(X):
    return np.apply_along_axis(lambda v: rankdata(-v), 0, X)  # 1 = highest priority

def q_mean(X, k):   return topk_vec(X.mean(1), k)
def q_meanz(X, k):  return topk_vec(zcols(X).mean(1), k)
def q_borda(X, k):  return topk_vec(-ranks_desc(X).mean(1), k)
def q_majority(X, k):
    A = topk(X, k).mean(1)
    return topk_vec(A, k, tiebreak=-ranks_desc(X).mean(1))

def q_minimax(X, k, return_t=False):
    """argmin_{|S|=k} max_m (1 - |S ∩ S_m|/k), ties broken by maximising sum_i A_i x_i
    (i.e. average agreement), then by Borda. Solved exactly as two MILPs (HiGHS)."""
    N, M = X.shape
    S = topk(X, k).astype(float)           # N x M
    A = S.mean(1)
    borda = -ranks_desc(X).mean(1)
    # stage 1: maximise t s.t. S_m' x >= t, sum x = k
    c = np.zeros(N + 1); c[-1] = -1
    A1 = np.hstack([S.T, -np.ones((M, 1))])
    cons = [LinearConstraint(A1, 0, np.inf),
            LinearConstraint(np.r_[np.ones(N), 0][None, :], k, k)]
    integ = np.r_[np.ones(N), 0]
    r1 = milp(c, constraints=cons, integrality=integ,
              bounds=Bounds(np.r_[np.zeros(N), 0], np.r_[np.ones(N), k]))
    t = int(round(-r1.fun))
    # stage 2: keep worst-case overlap >= t, maximise average agreement (+tiny Borda)
    b = (borda - borda.min()) / (borda.max() - borda.min() + 1e-12)
    c2 = -(A * M + 1e-3 * b)
    cons2 = [LinearConstraint(S.T, t, np.inf), LinearConstraint(np.ones(N)[None, :], k, k)]
    r2 = milp(c2, constraints=cons2, integrality=np.ones(N), bounds=Bounds(0, 1))
    x = np.round(r2.x).astype(bool)
    return (x, t) if return_t else x

ARCH = {"borda": q_borda, "mean_score": q_mean, "mean_z": q_meanz,
        "majority": q_majority, "minimax": q_minimax}

def turnover(s, S):
    """1 - |s ∩ S_m|/k for each column of S."""
    k = s.sum()
    return 1 - (S[s].sum(0)) / k
