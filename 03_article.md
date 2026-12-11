# Revenue Uncertainty Propagation for Price Optimization under Limited Information

*A lightweight, model-agnostic way to choose a price when you barely know your demand curve, and to know how much to trust that choice.*

---

## Abstract

Price optimization needs observed prices that vary enough to estimate parameters such as price elasticity reliably. When demand information is scarce, as with a new product or after a structural shock that makes historical data less relevant, estimating the optimal price becomes much harder.

This article proposes a lightweight statistical method for price optimization with little data. The framework is model-agnostic. It starts from an estimated demand function and the uncertainty in its parameters, generates a set of plausible demand functions, and carries that uncertainty through to the corresponding revenue functions. As a worked example, I use a Poisson demand model, apply the full method and estimate the expected revenue curve to find the price that maximizes expected revenue.

**Key results from the numerical experiment:**

- With **90 observations at only 6 price levels**, the method recommends a price of **19.63**, against a true optimum of **20**. That price captures **99.98%** of the maximum achievable revenue.
- The method also returns a **95% range of optimal prices, [18.88, 20.35]**, that contains the true optimum. Every price in that range earns at least **99.84%** of the maximum revenue.
- In a Monte Carlo study (300 simulated datasets per scenario), a naive Poisson model gives optimal-price ranges that are **too narrow**: they contain the true optimum only **78–85%** of the time. A one-line overdispersion correction (quasi-Poisson) brings this to **92–94%**, close to the nominal 95%.

---

## Introduction

Price optimization depends on estimating how demand reacts to price. When there is enough historical variation, this relationship can be estimated from observed price–demand pairs or learned through sequential price experiments. It becomes difficult when information about the current demand function is scarce, as when a new product is introduced or after structural changes that make historical observations less relevant.

Several dynamic pricing approaches address this problem through sequential learning, including multi-armed bandits, Thompson sampling, Bayesian methods and adaptive demand estimation (TEHRANI; ZHAI; ZHAO, 2012; GANTI et al., 2018). These methods work well when pricing decisions can be updated repeatedly as new observations arrive. They may, however, require more complex modeling or operational structures than are practical when data is scarce.

This article proposes a lightweight, model-agnostic framework for price optimization with limited demand information. Instead of relying only on a single estimated demand curve, the method generates a set of plausible demand functions from the uncertainty in the estimated parameters and carries this uncertainty into the corresponding revenue functions. The price decision is then based on the expected revenue across these demand scenarios.

A Poisson demand model is used as a simple example, but the framework is not tied to it. As more information becomes available, the same procedure can be applied with richer demand models and re-estimated periodically to improve the pricing decision.

---

## Related Literature

**Demand learning.** In microeconomic terms, the demand curve represents the relationship between price and quantity demanded, holding other relevant factors constant (MANKIW, 2018). In practice, this curve is not known and must be learned from data.

**Why experimentation matters.** An unknown demand function can only be learned by trying different prices. This creates a tradeoff between *exploration*, testing different prices to gather information about demand, and *exploitation*, charging the price expected to generate the most revenue given the sales history so far (TEHRANI; ZHAI; ZHAO, 2012). With little data, every decision is made at an early, high-uncertainty point in this tradeoff.

**Demand uncertainty.** Tehrani, Zhai and Zhao (2012) frame dynamic pricing under demand uncertainty as a multi-armed bandit with dependent arms: the demand function belongs to a finite set of candidates, and observing sales at one price is informative about all prices.

**Bayesian methods.** Ganti et al. (2018) apply Thompson sampling to dynamic pricing. They keep a posterior distribution over demand parameters, sample a demand model from it, price optimally for that sample, and update the posterior as sales are observed.

**Positioning of this work.** The framework proposed here borrows the central idea of these approaches, which is to **act on a distribution of plausible demand models rather than on a single estimate**. It removes the sequential and Bayesian machinery so the method can be used with one fitted regression and a few lines of code.

For the demonstration, demand is simplified as a function of price only, $D(p) = Q$, where $Q$ is the quantity demanded and $p$ is the product price. In real applications, the demand function can include other explanatory variables such as consumer income, seasonality, competitors' prices, product characteristics and other market conditions.

---

## Problem Formulation and Applicability

A firm must choose a price $p$ from a feasible set $\mathcal{P}$ to maximize revenue $R(p) = p \cdot D(p)$. The true demand $D(\cdot)$ is unknown. Only a small sample of price–sales observations is available, often concentrated on a few price levels.

Two problems arise:

1. **Estimation risk.** With few observations, the estimated parameters, and therefore the estimated optimal price, can be far from the truth.
2. **Extrapolation risk.** The optimal price may lie outside the range of prices actually observed.

The framework applies whenever a parametric (or semi-parametric) demand model can be fitted and its parameter uncertainty can be quantified, for example through a covariance matrix, bootstrap or posterior samples.

![Observed data and fitted demand](img/01_observed_data_and_fit.png)
*Figure 1: The experiment's data. Ninety periods of sales observed at only six price levels (11, 17, 18, 21, 22 and 27). Everything outside the shaded region is extrapolation.*

---

## Proposed Pricing Framework

**Step 1: Define the feasible price domain** $\mathcal{P}$ (business limits, cost floors, competitive ceilings).

**Step 2: Estimate the initial demand model** $\hat{D}(p;\hat{\theta})$ from the available data.

**Step 3: Quantify parameter uncertainty**, for example $\hat{\theta}$ and its covariance $\widehat{\Sigma}$.

**Step 4: Generate plausible demand functions** by sampling $\theta^{(j)} \sim \mathcal{N}(\hat{\theta}, \widehat{\Sigma})$, $j = 1,\dots,J$.

**Step 5: Evaluate revenue over prices** for each plausible model, $R^{(j)}(p) = p \cdot D(p;\theta^{(j)})$, and the expected revenue $\bar{R}(p) = \frac{1}{J}\sum_j R^{(j)}(p)$.

**Step 6: Select the price** according to the decision criterion. In this article the criterion is $p^* = \arg\max_{p\in\mathcal{P}} \bar{R}(p)$, reported together with the distribution of the per-model optima $p_j^*$.

```
limited observations → parameter uncertainty → plausible demand curves
                     → plausible revenue curves → distribution of optimal prices
```

---

## Initial Demand Model under Scarce Information

For the example, the true (unknown) expected demand is

$$\lambda(p) = 1350\, e^{-0.05p},$$

whose revenue-maximizing price is $p^* = -1/b = 20$.

Six price levels between 10 and 30 were observed for 15 periods each (90 observations). Demand is modeled with a Poisson GLM with log link:

$$Q_t \mid p_t \sim \text{Poisson}(\lambda_t), \qquad \log \lambda_t = a + b\,p_t.$$

| Parameter | True value | Estimate | Std. error | 95% CI |
|---|---|---|---|---|
| $a$ (intercept) | 7.208 | 7.220 | 0.017 | [7.186, 7.254] |
| $b$ (price coefficient) | −0.0500 | −0.0509 | 0.0009 | [−0.0528, −0.0491] |

The point estimates are close to the truth, but the residuals show **overdispersion**: the Pearson χ² divided by its degrees of freedom is **1.85**, while a well-specified Poisson model would give ≈ 1. Real sales data is very often overdispersed. This matters for the next step, because it means the Poisson standard errors are too small.

---

## Representing Demand-Model Uncertainty

From $(\hat{a}, \hat{b})$ and their covariance matrix, 500 plausible parameter vectors are drawn jointly. Each defines a plausible demand curve $\lambda^{(j)}(p) = \exp(a^{(j)} + b^{(j)}p)$.

![Plausible demand curves](img/02_plausible_demand_curves_nb.png)
*Figure 2: A sample of the plausible demand curves generated from parameter uncertainty (from the notebook).*

Each plausible demand curve maps to a plausible revenue curve $R^{(j)}(p) = p\,\lambda^{(j)}(p)$:

![Plausible revenue curves](img/03_plausible_revenue_curves_nb.png)
*Figure 3: The corresponding plausible revenue curves and their mean (from the notebook).*

**Model improvement: correcting for overdispersion.** Because the data is overdispersed, I re-ran the propagation with a **quasi-Poisson** model, which keeps the same point estimates but scales the covariance matrix by the estimated dispersion (`fit(scale="X2")` in statsmodels). Figure 4 shows the resulting 95% revenue band against the true revenue curve, which is unknown in practice.

![Revenue band versus truth](img/04_revenue_band_vs_truth.png)
*Figure 4: Expected revenue, 95% band of plausible revenue (quasi-Poisson) and the true revenue curve. The dotted lines mark the recommended price (blue) and the true optimum (red).*

---

## Price Optimization under Model Uncertainty

Each plausible revenue curve is maximized on the price grid, which gives a **distribution of optimal prices** $p_j^*$. The central decision maximizes expected revenue across all plausible models.

![Distribution of optimal prices, notebook](img/05_optimal_price_distribution_nb.png)
*Figure 5: Distribution of optimal prices from the original notebook. The gaps between bars come from the price grid (500 points between 1 and 100, a step of about 0.2), not from the method.*

Refining the grid to a step of 0.01 and adding the overdispersion correction gives the full picture:

![Distribution of optimal prices, refined](img/06_optimal_price_distribution_refined.png)
*Figure 6: Optimal price distribution on a fine grid, Poisson vs quasi-Poisson, with the true optimum.*

| Quantity | Value |
|---|---|
| Price maximizing expected revenue | **19.63** |
| Analytical check, $-1/\hat{b}$ | 19.63 ✔ (numerical optimizer validated) |
| 95% range of optimal prices, Poisson | [19.07, 20.22] |
| 95% range of optimal prices, quasi-Poisson | **[18.88, 20.35]** |
| True optimal price | 20.00 (inside both ranges) |
| True revenue at recommended price | **99.98%** of maximum |
| True revenue anywhere inside the quasi-Poisson range | ≥ **99.84%** of maximum |

**How much revenue is at stake?** Near its maximum the revenue curve is flat, so a small error in price costs very little revenue. Errors outside the range cost much more: charging 10 instead of 20 would capture only 82.4% of the maximum revenue, and charging 30 would capture 91.0%.

![Revenue at stake](img/07_revenue_at_stake.png)
*Figure 7: True revenue as a percentage of its maximum. The 95% range of optimal prices sits on the flat top of the curve.*

This shows the method's practical value. It recommends a price, and it also gives a **defensible price range together with the revenue risk of choosing anywhere inside it**.

---

## Simulation Study / Numerical Experiment

A single dataset cannot show whether the uncertainty bands are reliable. To check, I repeated the **entire pipeline** (simulate data → fit → sample 300 plausible models → compute the 95% range of optimal prices) on **300 independent datasets** for each of four data-availability scenarios. I then counted how often the range contained the true optimum (*coverage*).

![Monte Carlo coverage](img/08_monte_carlo_coverage.png)
*Figure 8: Coverage and width of the 95% optimal-price range for different amounts of data.*

| Design | n | Model | Coverage | Median range width | Median abs. price error | Revenue captured (worst 5% of runs) |
|---|---|---|---|---|---|---|
| 2 prices × 3 periods | 6 | Poisson | 80.7% | 9.56 | 2.66 | 40.6% |
| | | Quasi-Poisson | 86.0% | 12.52 | 2.68 | 40.6% |
| 3 prices × 5 periods | 15 | Poisson | 84.7% | 3.94 | 0.91 | 96.9% |
| | | Quasi-Poisson | **94.3%** | 5.62 | 0.96 | 96.9% |
| 6 prices × 5 periods | 30 | Poisson | 83.0% | 2.36 | 0.54 | 99.6% |
| | | Quasi-Poisson | **92.3%** | 3.34 | 0.54 | 99.6% |
| 6 prices × 15 periods | 90 | Poisson | 78.0% | 1.35 | 0.39 | 99.8% |
| | | Quasi-Poisson | **93.3%** | 1.93 | 0.39 | 99.8% |

**Takeaways**

1. **Uncertainty must be measured correctly before it is propagated.** The naive Poisson model is overconfident at every sample size. More data does not fix this: its coverage is lowest (78%) with the most data, because the range keeps narrowing around a covariance that is wrong. A one-line dispersion correction restores coverage close to the nominal level.
2. **The range is informative.** Its width shrinks from about 12 price units with 6 observations to under 2 with 90. That makes it a practical signal for **when you know enough to commit to a price** and when you should keep experimenting.
3. **With 15 observations at 3 prices, the recommended price already captures at least 96.9% of the maximum revenue in 95% of runs.** With 30 observations this rises to 99.6%.
4. **With 2 price levels and 6 observations, the point decision can be badly wrong** (the worst 5% of runs capture only about 40% of revenue). The range correctly flags this by being very wide. In that situation the right decision is to explore more prices, not to optimize.

---

## Extensions to Richer Demand Models

Only Steps 2 and 3 depend on the demand model. Anything that produces **samples of plausible demand functions** fits into the framework:

- **Negative binomial or quasi-Poisson GLMs** for overdispersed counts, as shown above.
- **Additional covariates** (seasonality, competitor prices, promotions, income) in the linear predictor.
- **Bootstrap resampling** when asymptotic normality of the estimates is doubtful, as with very small samples.
- **Bayesian posteriors** (for example from PyMC or Stan), replacing $\mathcal{N}(\hat{\theta}, \widehat{\Sigma})$ with posterior draws and adding prior knowledge from similar products.
- **Profit instead of revenue**, $(p - c)\,D(p)$, together with business constraints on the feasible price set.
- **Risk-aware decision criteria**, for example maximizing a lower quantile of revenue instead of its mean.

---

## Sequential Re-estimation and Dynamic Pricing

The framework can be applied repeatedly. After each pricing period, new observations are added, the model is re-estimated, and the plausible demand set and the optimal-price range are recomputed. The Monte Carlo results show the expected behavior: the range narrows as information accumulates. Its width can serve as a **stopping rule for experimentation**. If the range is wide, test prices at its edges, which is where new data is most informative. If it is narrow, and the revenue curve is flat across it, commit to the price. This gives a lightweight way to manage the exploration–exploitation tradeoff without a full bandit or Bayesian system.

---

## Limitations

- **Model misspecification.** The method propagates *parameter* uncertainty, not uncertainty about the *functional form*. If the true demand is not log-linear, the ranges can be confidently wrong, especially when extrapolating outside the observed prices.
- **Uncertainty must be estimated correctly.** As the simulation shows, ignoring overdispersion leads to overconfident decisions. Diagnostics such as the Pearson dispersion should always be checked.
- **Asymptotic normality.** Sampling from $\mathcal{N}(\hat{\theta}, \widehat{\Sigma})$ relies on large-sample approximations that are weakest exactly when data is scarcest. Coverage stays below 95% with 6 observations even after the correction.
- **Admissibility rule.** The notebook keeps only draws inside the marginal 95% confidence intervals of each coefficient. This is a transparent rule for the demonstration, not an exact joint confidence region, and it further narrows the resulting range. The Monte Carlo study uses untruncated draws.
- **Static setting.** Competitor reactions, inventory constraints and changes in demand over time are outside the scope of this example.

---

## Conclusion

When demand data is scarce, a single "optimal price" from a single fitted curve gives a false sense of precision. Propagating parameter uncertainty through plausible demand curves into revenue curves turns one point estimate into **a recommended price, a range of plausible optimal prices and the revenue at stake inside that range**.

In the numerical experiment, the method recovered the true optimum within its 95% range, and its recommended price captured 99.98% of the maximum revenue from only six observed price levels. The Monte Carlo study showed that the approach is only as good as its uncertainty estimate: correcting for overdispersion raised coverage from about 80% to about 93%. It also showed that the width of the range is a useful signal for deciding when to stop experimenting and commit to a price.

The approach requires only a fitted model, its covariance matrix and a few lines of code, so it is accessible exactly where more sophisticated dynamic pricing systems are impractical.

---

**Full code and notebook:**
[github.com/brenospires/revenue-uncertainty-propagation-for-price-optimization-under-limited-information](https://github.com/brenospires/revenue-uncertainty-propagation-for-price-optimization-under-limited-information/blob/main/0_pricingu_under_limited_information.ipynb)

The extra figures and the Monte Carlo study are reproducible with `python article_figures.py`.

---

## References

GANTI, Ravi; SUSTIK, Matyas; TRAN, Quoc; SEAMAN, Brian. Thompson sampling for dynamic pricing. *arXiv preprint*, arXiv:1802.03050, 2018.

MANKIW, N. Gregory. *Principles of economics*. 8. ed. Boston: Cengage Learning, 2018.

TEHRANI, Pouya; ZHAI, Yixuan; ZHAO, Qing. Dynamic pricing under finite space demand uncertainty: a multi-armed bandit with dependent arms. *arXiv preprint*, arXiv:1206.5345, 2012.

---

#PricingStrategy #DataScience #RevenueManagement #UncertaintyQuantification #Statistics #DynamicPricing
