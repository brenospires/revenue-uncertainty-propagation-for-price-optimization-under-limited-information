"""Reproduces the notebook example and generates the extra evidence used in the
LinkedIn article (article_linkedin.md). All figures are saved to img/.

Run:  python article_figures.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

IMG = Path(__file__).parent / "img"
IMG.mkdir(exist_ok=True)

A_TRUE, B_TRUE = np.log(1350), -0.05
P_TRUE = -1 / B_TRUE  # true revenue-maximizing price = 20

plt.rcParams.update({
    "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "font.size": 10,
})
C_MAIN, C_TRUE, C_ALT, C_GREY = "#1f5fa8", "#c0392b", "#e08a1e", "#9aa5b1"


def true_demand(p):
    return 1350 * np.exp(-0.05 * p)


def simulate(rng, n_levels=6, n_periods=15, noise_scale=0.5):
    """Same data-generating process as the notebook."""
    levels = rng.choice(30 - 10, size=n_levels, replace=False) + 10
    prices = np.repeat(levels.astype(int), n_periods)
    demand = rng.poisson(true_demand(prices) * noise_scale) / noise_scale
    return prices, demand


def fit(prices, demand, scale=None):
    X = sm.add_constant(prices.astype(float))
    model = sm.GLM(demand, X, family=sm.families.Poisson(link=sm.families.links.Log()))
    return model.fit(scale=scale) if scale else model.fit()


def draw_params(rng, res, n_curves=500, truncate=True):
    ci = np.asarray(res.conf_int())
    mean, cov = np.asarray(res.params), np.asarray(res.cov_params())
    if not truncate:
        return rng.multivariate_normal(mean, cov, size=n_curves)
    out = []
    while len(out) < n_curves:
        d = rng.multivariate_normal(mean, cov, size=n_curves)
        ok = ((d[:, 0] >= ci[0, 0]) & (d[:, 0] <= ci[0, 1])
              & (d[:, 1] >= ci[1, 0]) & (d[:, 1] <= ci[1, 1]))
        out.extend(d[ok].tolist())
    return np.asarray(out[:n_curves])


def propagate(params, grid):
    demand = np.exp(params[:, [0]] + params[:, [1]] * grid[None, :])
    revenue = demand * grid[None, :]
    p_star = grid[np.argmax(revenue, axis=1)]
    return demand, revenue, p_star


# ---------------------------------------------------------------------------
# 1. Exact notebook reproduction (same seed, same call order)
# ---------------------------------------------------------------------------
rng = np.random.default_rng(42)
prices, demand = simulate(rng)
res = fit(prices, demand)
params = draw_params(rng, res)
grid_nb = np.linspace(1, 100, 500)
_, rev_nb, pstar_nb = propagate(params, grid_nb)
central_nb = grid_nb[np.argmax(rev_nb.mean(axis=0))]

# Finer grid (step 0.01) removes the discretization visible in the notebook histogram
grid = np.round(np.arange(1, 100.0001, 0.01), 2)
dem, rev, pstar = propagate(params, grid)
exp_rev = rev.mean(axis=0)
central = grid[np.argmax(exp_rev)]

# Quasi-Poisson: same point estimates, SEs rescaled by Pearson chi2 / df
dispersion = res.pearson_chi2 / res.df_resid
res_q = fit(prices, demand, scale="X2")
params_q = draw_params(np.random.default_rng(7), res_q)
_, rev_q, pstar_q = propagate(params_q, grid)

true_rev = grid * true_demand(grid)
r_true_max = true_rev.max()


def true_revenue_at(p):
    return p * true_demand(p)


results = {
    "n_obs": int(len(prices)),
    "observed_price_levels": sorted(set(int(p) for p in prices)),
    "a_hat": float(res.params[0]), "b_hat": float(res.params[1]),
    "se_a": float(res.bse[0]), "se_b": float(res.bse[1]),
    "b_ci": [float(x) for x in np.asarray(res.conf_int())[1]],
    "pearson_dispersion": float(dispersion),
    "nb_central_price": float(central_nb),
    "nb_mean_opt_price": float(pstar_nb.mean()),
    "nb_p2.5": float(np.quantile(pstar_nb, .025)),
    "nb_p97.5": float(np.quantile(pstar_nb, .975)),
    "fine_central_price": float(central),
    "fine_p2.5": float(np.quantile(pstar, .025)),
    "fine_p97.5": float(np.quantile(pstar, .975)),
    "analytic_p_hat": float(-1 / res.params[1]),
    "quasi_p2.5": float(np.quantile(pstar_q, .025)),
    "quasi_p97.5": float(np.quantile(pstar_q, .975)),
    "true_p": P_TRUE,
    "true_max_revenue": float(r_true_max),
    "revenue_at_central_vs_true_max_pct": float(100 * true_revenue_at(central) / r_true_max),
    "revenue_at_quasi_band_edges_pct": [
        float(100 * true_revenue_at(np.quantile(pstar_q, q)) / r_true_max) for q in (.025, .975)],
}

# ---------------------------------------------------------------------------
# Figure 1 — limited observations, true vs fitted demand
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.8))
jitter = np.random.default_rng(0).uniform(-0.25, 0.25, len(prices))
ax.scatter(prices + jitter, demand, s=14, alpha=0.55, color=C_GREY, label="Observed sales (90 periods)")
pg = np.linspace(0, 60, 300)
ax.plot(pg, true_demand(pg), color=C_TRUE, lw=2, ls="--", label=r"True demand $1350e^{-0.05p}$")
ax.plot(pg, np.exp(res.params[0] + res.params[1] * pg), color=C_MAIN, lw=2, label="Fitted Poisson GLM")
ax.axvspan(prices.min(), prices.max(), color=C_MAIN, alpha=0.06, label="Observed price range")
ax.set(xlabel="Price", ylabel="Units sold per period",
       title="Only six price points observed: the curve outside them is extrapolation")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(IMG / "01_observed_data_and_fit.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 2 — plausible revenue curves, band, true curve, optima
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.8))
lo, hi = np.quantile(rev_q, [.025, .975], axis=0)
ax.fill_between(grid, lo, hi, color=C_MAIN, alpha=0.18, label="95% band of plausible revenue")
for c in rev_q[::25]:
    ax.plot(grid, c, color=C_MAIN, alpha=0.15, lw=0.8)
ax.plot(grid, rev_q.mean(axis=0), color=C_MAIN, lw=2, label="Expected revenue")
ax.plot(grid, true_rev, color=C_TRUE, lw=1.8, ls="--", label="True revenue (unknown in practice)")
ax.axvline(P_TRUE, color=C_TRUE, lw=1, ls=":")
ax.axvline(central, color=C_MAIN, lw=1, ls=":")
ax.set(xlim=(1, 60), xlabel="Price", ylabel="Revenue per period",
       title="Demand uncertainty propagated to revenue")
ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(IMG / "04_revenue_band_vs_truth.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 3 — optimal price distribution: Poisson vs quasi-Poisson, fine grid
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.8))
bins = np.linspace(min(pstar_q.min(), pstar.min()) - .05, max(pstar_q.max(), pstar.max()) + .05, 40)
ax.hist(pstar_q, bins=bins, color=C_ALT, alpha=0.55,
        label=f"Quasi-Poisson (overdispersion corrected)  95%: [{results['quasi_p2.5']:.2f}, {results['quasi_p97.5']:.2f}]")
ax.hist(pstar, bins=bins, color=C_MAIN, alpha=0.6,
        label=f"Poisson (as in notebook)  95%: [{results['fine_p2.5']:.2f}, {results['fine_p97.5']:.2f}]")
ax.axvline(P_TRUE, color=C_TRUE, lw=2, ls="--", label=f"True optimum = {P_TRUE:.0f}")
ax.axvline(central, color="black", lw=1.2, ls=":", label=f"Max expected revenue = {central:.2f}")
ax.set(xlabel="Revenue-maximizing price", ylabel="Number of plausible models",
       title="Distribution of optimal prices across 500 plausible demand models")
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(IMG / "06_optimal_price_distribution_refined.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 4 — flat top: how much revenue is at stake inside the price band
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.8))
pct = 100 * true_rev / r_true_max
ax.plot(grid, pct, color=C_TRUE, lw=2)
ax.axvspan(results["quasi_p2.5"], results["quasi_p97.5"], color=C_ALT, alpha=0.25,
           label="95% range of optimal prices (quasi-Poisson)")
for p in (10, 30):
    ax.annotate(f"p={p}: {100*true_revenue_at(p)/r_true_max:.1f}%", (p, 100*true_revenue_at(p)/r_true_max),
                textcoords="offset points", xytext=(5, -15), fontsize=8)
ax.set(xlim=(5, 40), ylim=(70, 101), xlabel="Price", ylabel="% of maximum achievable revenue",
       title="Near the optimum the revenue curve is flat: the whole band costs < 0.2% of revenue")
ax.legend(frameon=False, loc="lower center")
fig.tight_layout(); fig.savefig(IMG / "07_revenue_at_stake.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# 2. Monte Carlo: how reliable is the band as data gets scarcer?
#    Repeat the whole pipeline on fresh datasets and check whether the
#    95% range of optimal prices contains the true optimum (20).
# ---------------------------------------------------------------------------
mc_grid = np.round(np.arange(5, 60.0001, 0.01), 2)
designs = [(2, 3), (3, 5), (6, 5), (6, 15)]  # (price levels, periods per level)
n_rep = 300
mc_rows = []
mc_rng = np.random.default_rng(2026)
for n_levels, n_periods in designs:
    for _ in range(n_rep):
        pr, dm = simulate(mc_rng, n_levels, n_periods)
        for label, scale in (("Poisson", None), ("Quasi-Poisson", "X2")):
            r = fit(pr, dm, scale)
            th = draw_params(mc_rng, r, n_curves=300, truncate=False)
            _, rv, ps = propagate(th, mc_grid)
            lo_, hi_ = np.quantile(ps, [.025, .975])
            p_dec = mc_grid[np.argmax(rv.mean(axis=0))]
            mc_rows.append({
                "design": f"{n_levels}x{n_periods}", "n_obs": n_levels * n_periods, "model": label,
                "covered": lo_ <= P_TRUE <= hi_, "width": hi_ - lo_,
                "abs_err": abs(p_dec - P_TRUE),
                "rev_pct": 100 * true_revenue_at(p_dec) / r_true_max,
            })
mc = pd.DataFrame(mc_rows)
mc_sum = (mc.groupby(["design", "n_obs", "model"])
            .agg(coverage=("covered", "mean"), band_width=("width", "median"),
                 median_abs_err=("abs_err", "median"), p5_rev_pct=("rev_pct", lambda s: np.quantile(s, .05)))
            .reset_index().sort_values(["n_obs", "model"]))
mc_sum.to_csv(IMG / "monte_carlo_summary.csv", index=False)
results["monte_carlo"] = mc_sum.to_dict(orient="records")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
order = [f"{a}x{b}" for a, b in designs]
xl = [f"{a} prices\n× {b} periods\n(n={a*b})" for a, b in designs]
x = np.arange(len(order))
for k, (model, col) in enumerate((("Poisson", C_MAIN), ("Quasi-Poisson", C_ALT))):
    s = mc_sum[mc_sum.model == model].set_index("design").loc[order]
    axes[0].bar(x + (k - .5) * .38, 100 * s.coverage, .38, color=col, label=model)
    axes[1].bar(x + (k - .5) * .38, s.band_width, .38, color=col, label=model)
axes[0].axhline(95, color="black", ls="--", lw=1)
axes[0].text(len(order) - .5, 96, "nominal 95%", ha="right", fontsize=8)
axes[0].set(xticks=x, xticklabels=xl, ylim=(0, 105), ylabel="% of runs where band contains true optimum",
            title="Coverage of the optimal-price band")
axes[1].set(xticks=x, xticklabels=xl, ylabel="Median width of 95% band (price units)",
            title="Band width shrinks as data accumulates")
axes[0].legend(frameon=False, loc="lower right", fontsize=8)
for a in axes:
    a.tick_params(axis="x", labelsize=8)
fig.suptitle(f"Monte Carlo: {n_rep} simulated datasets per design", fontsize=10)
fig.tight_layout(); fig.savefig(IMG / "08_monte_carlo_coverage.png"); plt.close(fig)

(IMG / "results.json").write_text(json.dumps(results, indent=2, default=float))
print(json.dumps({k: v for k, v in results.items() if k != "monte_carlo"}, indent=2, default=float))
print(mc_sum.to_string(index=False))
