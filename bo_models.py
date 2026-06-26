"""
bo_models.py
------------
Part 2 functions: cost model, prediction models with measured noise, the blended
score (growth and cost), the recommendation engine, and the comparison and
benchmark plots.

Correction applied: the second output column is the per recipe measurement
variance, not a second objective. So this is a single objective problem (growth)
plus cost, and the variance is fed to the Gaussian process as each point's known
noise (heteroscedastic noise).

Everything is built on scikit-learn so each step can be explained.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.ensemble import RandomForestRegressor

import media_opt as mo

sns.set_theme(style="whitegrid", context="notebook")
COMP = mo.COMPONENT_NAMES
PRIMARY = mo.PRIMARY_OUTCOME
VAR = mo.MEAS_VARIANCE
C_HI, C_LO = "#1D9E75", "#D85A30"

# ----------------------------------------------------------------------
# 1. Cost model  (approximate, FBS dominant; replace with real quotes later)
# ----------------------------------------------------------------------
COST_VECTOR = {
    "FBS": 14.0, "Albumin": 5.0, "Transferrin": 3.0, "Insulin": 2.5,
    "Progesterone": 2.0, "Estradiol": 2.0, "Hydrocortisone": 1.5,
    "Dexamethasone": 1.5, "Glutathione": 1.2, "Ascorbic_acid": 1.0,
    "Glutamine": 0.8, "Na_selenite": 0.7, "Ethanolamine": 0.5, "Glucose": 0.3,
}
COST_ARR = np.array([COST_VECTOR[c] for c in COMP])


def cost_of(X: np.ndarray) -> np.ndarray:
    """Total relative cost of each recipe (rows of X are recipes in [0,1]^14)."""
    return np.atleast_2d(X) @ COST_ARR


# ----------------------------------------------------------------------
# 2. Prediction models (with each point's measured noise)
# ----------------------------------------------------------------------
def _base_kernel(p):
    return C(1.0, (1e-2, 1e2)) * RBF([1.0] * p, (5e-2, 2e1))


def fit_gp(X, y, noise=None, restarts=3):
    """A Gaussian process: predicts a value and how unsure it is.

    If `noise` (the per point measurement variance) is given, it is passed to the
    model as each point's known noise level, so noisy recipes are trusted less.
    """
    X = np.asarray(X, float); y = np.asarray(y, float)
    if noise is None:
        kernel = _base_kernel(X.shape[1]) + WhiteKernel(0.1, (1e-3, 2.0))
        alpha = 1e-10
    else:
        kernel = _base_kernel(X.shape[1])
        vy = max(float(np.var(y)), 1e-6)
        alpha = np.clip(np.asarray(noise, float) / vy, 1e-4, None)
    gp = GaussianProcessRegressor(kernel=kernel, alpha=alpha, normalize_y=True,
                                  n_restarts_optimizer=restarts, random_state=0)
    return gp.fit(X, y)


def fit_gp_fast(X, y):
    """A lighter GP (single length, no restarts) for inner search loops."""
    k = C(1.0) * RBF(0.5, (0.1, 5.0)) + WhiteKernel(0.1, (1e-3, 1.0))
    return GaussianProcessRegressor(kernel=k, normalize_y=True,
                                    n_restarts_optimizer=0, random_state=0).fit(X, y)


class MultiISModel:
    """Combines the cheap and expensive assays into one prediction of growth.

    First learn the cheap assay everywhere, then learn how the expensive assay
    differs from it, then add the two together. Each sub model uses the measured
    per point noise.
    """
    def __init__(self):
        self.gp_cheap = None
        self.gp_delta = None
        self.rho = 1.0
        self.b = 0.0

    def fit(self, df):
        lo = df[df.fidelity == "low"]
        hi = df[df.fidelity == "high"]
        self.gp_cheap = fit_gp(lo[COMP].values, lo[PRIMARY].values,
                               noise=lo[VAR].values, restarts=2)
        cheap_at_hi = self.gp_cheap.predict(hi[COMP].values)
        A = np.vstack([cheap_at_hi, np.ones_like(cheap_at_hi)]).T
        self.rho, self.b = np.linalg.lstsq(A, hi[PRIMARY].values, rcond=None)[0]
        resid = hi[PRIMARY].values - (self.rho * cheap_at_hi + self.b)
        self.gp_delta = fit_gp(hi[COMP].values, resid, noise=hi[VAR].values, restarts=3)
        return self

    def predict(self, X, return_std=True):
        mc, sc = self.gp_cheap.predict(X, return_std=True)
        md, sd = self.gp_delta.predict(X, return_std=True)
        mean = self.rho * mc + self.b + md
        std = np.sqrt((self.rho ** 2) * sc ** 2 + sd ** 2)
        return (mean, std) if return_std else mean


class RFModel:
    """A random forest. Flexible, but its spread across trees is a far less
    reliable uncertainty than a GP, which we show."""
    def __init__(self, n=400):
        self.rf = RandomForestRegressor(n_estimators=n, random_state=0)

    def fit(self, X, y):
        self.rf.fit(X, y); return self

    def predict(self, X, return_std=True):
        preds = np.stack([t.predict(X) for t in self.rf.estimators_])
        mean, std = preds.mean(0), preds.std(0)
        return (mean, std) if return_std else mean


# ----------------------------------------------------------------------
# 3. Accuracy comparison (leave one out on the expensive data)
# ----------------------------------------------------------------------
def loo_accuracy(df):
    """Leave one out test: hide one expensive result, predict it, repeat.
    Lower error is better. Returns a tidy table.

    For a fair comparison between model classes, each model uses its own natural
    noise handling here. The deployed growth model additionally uses the measured
    per point noise (see MultiISModel), which is the paper's approach.
    """
    hi = df[df.fidelity == "high"].reset_index(drop=True)
    lo = df[df.fidelity == "low"]
    Xh, yh = hi[COMP].values, hi[PRIMARY].values
    rmse = lambda p: float(np.sqrt(np.mean((p - yh) ** 2)))

    # cheap model is the same on every fold (we only drop expensive points)
    cheap = fit_gp(lo[COMP].values, lo[PRIMARY].values, restarts=2)
    cheap_hi = cheap.predict(Xh)

    rows = []
    p_gp = np.array([fit_gp(np.delete(Xh, i, 0), np.delete(yh, i), restarts=0)
                     .predict(Xh[i:i+1])[0] for i in range(len(yh))])
    rows.append(("GP (expensive only)", rmse(p_gp)))

    p_rf = np.array([RFModel().fit(np.delete(Xh, i, 0), np.delete(yh, i))
                     .predict(Xh[i:i+1], return_std=False)[0] for i in range(len(yh))])
    rows.append(("Random forest", rmse(p_rf)))

    p_mi = []
    for i in range(len(yh)):
        idx = [j for j in range(len(yh)) if j != i]
        ch = cheap_hi[idx]
        A = np.vstack([ch, np.ones_like(ch)]).T
        rho, b = np.linalg.lstsq(A, yh[idx], rcond=None)[0]
        gd = fit_gp(Xh[idx], yh[idx] - (rho * ch + b), restarts=0)
        p_mi.append(rho * cheap_hi[i] + b + gd.predict(Xh[i:i+1])[0])
    rows.append(("Multi information source GP", rmse(np.array(p_mi))))

    rows.append(("Mean baseline (just the average)", rmse(np.full_like(yh, yh.mean()))))
    return (pd.DataFrame(rows, columns=["model", "prediction error (RMSE)"])
            .sort_values("prediction error (RMSE)"))


# ----------------------------------------------------------------------
# 4. The blended score (growth and cost) and references
# ----------------------------------------------------------------------
def _scale(v, lo, hi):
    return np.clip((v - lo) / (hi - lo + 1e-9), 0, 1)


def blended_score(growth, cost, ref):
    """One number from 0 to 1. Up when growth is high and cost is low. Zero if a
    recipe is too weak or too expensive."""
    g = _scale(growth, ref["g_lo"], ref["g_hi"])
    c = _scale(ref["c_hi"] - cost, 0, ref["c_hi"] - ref["c_lo"])
    feasible = (growth >= ref["g_min"]) & (cost <= ref["c_ceiling"])
    return feasible * (g * c) ** 0.5


def soft_score(growth, cost, ref):
    """Same blend without the hard cut offs, used only for the benchmark."""
    g = _scale(growth, ref["g_lo"], ref["g_hi"])
    c = _scale(ref["c_hi"] - cost, 0, ref["c_hi"] - ref["c_lo"])
    return (g * c) ** 0.5


def make_reference(df):
    hi = df[df.fidelity == "high"]
    costs = cost_of(df[COMP].values)
    best_recipe = hi.loc[hi[PRIMARY].idxmax(), COMP].values
    return {
        "g_lo": hi[PRIMARY].min(), "g_hi": hi[PRIMARY].max(),
        "c_lo": costs.min(), "c_hi": costs.max(),
        "g_min": hi[PRIMARY].median(),
        "c_ceiling": float(cost_of([best_recipe])[0]),
    }


# ----------------------------------------------------------------------
# 5. Recommendation engine
# ----------------------------------------------------------------------
def candidate_pool(df, n=30000, seed=0):
    rng = np.random.default_rng(seed)
    rand = rng.random((n, 14))
    hi = df[df.fidelity == "high"].nlargest(10, PRIMARY)[COMP].values
    jit = np.clip(hi[rng.integers(0, len(hi), 6000)] + rng.normal(0, 0.08, (6000, 14)), 0, 1)
    return np.vstack([rand, jit])


def recommend_batch(df, growth_model, k=5, seed=0):
    """Pick k varied recipes that all pass our rules. The split between safe bets
    and gambles comes from how confident we are, not from recommending recipes we
    expect to fail."""
    ref = make_reference(df)
    X = candidate_pool(df, seed=seed)
    gm, gs = growth_model.predict(X)
    cst = cost_of(X)

    D = blended_score(gm, cst, ref)
    feasible = np.where(D > 0)[0]
    by_score = feasible[np.argsort(-D[feasible])]
    good = feasible[D[feasible] >= np.quantile(D[feasible], 0.6)]
    by_uncert = good[np.argsort(-gs[good])]

    chosen, labels = [], []
    def far(idx):
        return all(np.linalg.norm(X[idx] - X[c]) > 0.6 for c in chosen)

    n_safe = max(3, k - 2)
    for idx in by_score:
        if far(idx):
            chosen.append(int(idx)); labels.append("safe bet (exploit)")
        if len(chosen) == n_safe: break
    for idx in by_uncert:
        if idx not in chosen and far(idx):
            chosen.append(int(idx)); labels.append("worth a gamble (explore)")
        if len(chosen) == k: break
    for idx in by_score:
        if len(chosen) == k: break
        if idx not in chosen:
            chosen.append(int(idx)); labels.append("safe bet (exploit)")

    out = pd.DataFrame(X[chosen], columns=COMP).round(2)
    out.insert(0, "type", labels)
    out["pred_growth"] = gm[chosen].round(2)
    out["growth_uncertainty"] = gs[chosen].round(2)
    out["cost"] = cst[chosen].round(1)
    out["blended_score"] = D[chosen].round(3)
    return out, ref


# ----------------------------------------------------------------------
# 6. Does smart picking beat random picking? (in silico benchmark)
# ----------------------------------------------------------------------
def benchmark(df, n_seed=3, n_iter=18, n_runs=10):
    """Replay the search using the fused model as a stand in lab, and compare
    smart picking (Bayesian optimisation) with random picking at finding high
    growth recipes. Tracks the best growth found so far."""
    from scipy.stats import norm
    oracle = MultiISModel().fit(df)
    pool = candidate_pool(df, n=2500)
    truth = oracle.predict(pool, return_std=False)

    bo_curves, rnd_curves = [], []
    for run in range(n_runs):
        rng = np.random.default_rng(run)
        seed = list(rng.choice(len(pool), n_seed, replace=False))

        coll = seed.copy(); best = [truth[coll].max()]
        for _ in range(n_iter):
            g = fit_gp_fast(pool[coll], truth[coll])
            mu, sd = g.predict(pool, return_std=True)
            fstar = truth[coll].max()
            z = (mu - fstar) / (sd + 1e-9)
            ei = (mu - fstar) * norm.cdf(z) + sd * norm.pdf(z)
            ei[coll] = -1e9
            coll.append(int(np.argmax(ei)))
            best.append(max(best[-1], truth[coll[-1]]))
        bo_curves.append(best)

        coll = seed.copy(); best = [truth[coll].max()]
        for _ in range(n_iter):
            coll.append(int(rng.integers(len(pool))))
            best.append(max(best[-1], truth[coll[-1]]))
        rnd_curves.append(best)
    return np.array(bo_curves), np.array(rnd_curves)


# ----------------------------------------------------------------------
# 7. Plots
# ----------------------------------------------------------------------
def plot_accuracy(tbl):
    fig, ax = plt.subplots(figsize=(7, 3))
    colors = [C_HI if "Multi" in m else "#6c7a89" for m in tbl["model"]]
    ax.barh(tbl["model"], tbl["prediction error (RMSE)"], color=colors)
    ax.invert_yaxis(); ax.set_xlabel("prediction error (lower is better)")
    ax.set_title("Which model predicts the expensive result best?")
    fig.tight_layout(); return fig


def plot_benchmark(bo, rnd):
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(bo.shape[1])
    for curve, col, lab in [(bo, C_HI, "smart picking (BO)"), (rnd, C_LO, "random picking")]:
        m, s = curve.mean(0), curve.std(0)
        ax.plot(x, m, color=col, label=lab, lw=2)
        ax.fill_between(x, m - s, m + s, color=col, alpha=0.15)
    ax.set_xlabel("experiments run"); ax.set_ylabel("best growth found so far")
    ax.set_title("In silico benchmark: smart picking reaches high growth in fewer experiments")
    ax.legend(); fig.tight_layout(); return fig


def plot_tradeoff_map(df, batch):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    hi = df[df.fidelity == "high"]
    ax.scatter(cost_of(hi[COMP].values), hi[PRIMARY], s=28, color="#9aa0a6",
               alpha=0.7, label="past experiments")
    ax.scatter(batch["cost"], batch["pred_growth"], s=140, marker="*",
               edgecolor="k", linewidth=0.6,
               color=[C_HI if "exploit" in t else C_LO for t in batch["type"]],
               zorder=5, label="recommended")
    for _, r in batch.iterrows():
        ax.annotate(r["type"].split()[0], (r["cost"], r["pred_growth"]),
                    fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("cost (relative)"); ax.set_ylabel("growth")
    ax.set_title("Growth vs cost: where the recommended recipes sit")
    ax.legend(); fig.tight_layout(); return fig
