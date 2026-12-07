# Person 3 — MCMC Convergence Diagnostics and Posterior Analysis

## 1. Objective and relationship to the existing group work

This section evaluates the convergence and mixing of the Metropolis-within-Gibbs sampler used to estimate the Bayesian Student-t model for GLD daily log returns. It complements Person 2's model and sampler methodology and supplies the posterior parameter summaries used to interpret the fitted model.

The convergence analysis uses an independent four-chain rerun of the group's Bayesian Student-t model. The rerun follows the same likelihood, prior distributions, and Metropolis-within-Gibbs update scheme, while retaining all post-burn-in draws without thinning. This allows convergence and mixing to be assessed across multiple independently initialized chains.

## 2. Model and sampling setup

The return model is

\[
r_t \mid \mu,\sigma,\nu \overset{iid}{\sim} t_\nu(\mu,\sigma),
\]

where \(\mu\) is the location, \(\sigma>0\) is the Student-t scale, and \(\nu>2\) is the degrees of freedom. The baseline priors follow Person 2:

\[
\mu\sim N(0,10^2),\qquad
\sigma\sim\operatorname{HalfNormal}(10),\qquad
\nu=2+\operatorname{Exponential}(\lambda=0.10).
\]

The sampler uses a Metropolis-within-Gibbs scheme, updating \(\mu\), \(\sigma\), and \(\nu\) sequentially. Each parameter is updated using a Metropolis-Hastings step conditional on the current values of the other parameters. The \(\sigma\) and shifted-\(\nu\) proposals are made on log scales, with their corresponding Jacobian terms included in the acceptance ratios. The \(\sigma\) and shifted-\(\nu\) proposals are made on log scales, with their corresponding Jacobian terms included in the acceptance ratios. Proposal step sizes are adapted every 50 iterations during burn-in toward an acceptance target of 0.44; adaptation is stopped after burn-in.

For each prior configuration, four independent chains were run from dispersed starting values. Each chain used 15,000 sweeps, with the first 3,000 discarded as burn-in, leaving 12,000 retained draws per chain (48,000 draws per configuration). No thinning was applied to the new diagnostic runs; autocorrelation is instead reflected in the ESS estimates. The same setup was used for \(\lambda=0.05,0.10,0.20\).

A further prior check used a more concentrated but still weakly informative pair of priors, \(\mu\sim N(0,0.02^2)\) and \(\sigma\sim\operatorname{HalfNormal}(0.03)\), with \(\lambda=0.10\) unchanged. This provides a direct check that the posterior is not an artifact of the extremely diffuse location and scale prior scales in the baseline specification.

## 3. Convergence diagnostics

### 3.1 Trace plots

The baseline trace plots for \(\mu\), \(\sigma\), and \(\nu\) overlay all four independent chains. The chains overlap and fluctuate around stable posterior regions, with no sustained drift or separation between chains visible in the retained draws.

![Trace plot for mu](../figures/person3/trace_mu_lambda_0.10_rebuilt.png)

![Trace plot for sigma](../figures/person3/trace_sigma_lambda_0.10_rebuilt.png)

![Trace plot for nu](../figures/person3/trace_nu_lambda_0.10_rebuilt.png)

### 3.2 Autocorrelation

The baseline autocorrelation functions show that successive retained iterations are still correlated, especially for \(\sigma\) and \(\nu\). Average within-chain ACF values are:

| Parameter | Lag 1 | Lag 5 | Lag 20 |
|---|---:|---:|---:|
| \(\mu\) | 0.639 | 0.107 | 0.001 |
| \(\sigma\) | 0.811 | 0.430 | 0.055 |
| \(\nu\) | 0.805 | 0.421 | 0.060 |

This is consistent with the group's earlier observation that random-walk Metropolis draws remain autocorrelated and that thinning by 20 does not necessarily remove all dependence. The new analysis retains all draws and accounts for dependence through effective sample size instead of treating the 48,000 draws as independent.

![ACF plot for mu](../figures/person3/acf_mu_lambda_0.10_rebuilt.png)

![ACF plot for sigma](../figures/person3/acf_sigma_lambda_0.10_rebuilt.png)

![ACF plot for nu](../figures/person3/acf_nu_lambda_0.10_rebuilt.png)

### 3.3 Split-R-hat and effective sample size

Split-\(\hat R\) compares within-chain and between-chain variation after splitting each chain into two halves. Values close to 1 indicate that the chains have mixed to similar distributions. The ESS values below use an autocorrelation-based initial-positive-sequence estimate; they are estimates of the number of independent draws represented by the correlated samples, not the raw number of saved iterations.

**Baseline configuration (\(\lambda=0.10\)):**

| Parameter | Split-\(\hat R\) | ESS | Retained draws |
|---|---:|---:|---:|
| \(\mu\) | 1.0001 | 10921 | 48,000 |
| \(\sigma\) | 1.0010 | 4097 | 48,000 |
| \(\nu\) | 1.0006 | 4169 | 48,000 |

All baseline split-\(\hat R\) values are below 1.01, indicating good agreement between the four chains. The ESS values are lower than the raw draw count, particularly for \(\sigma\) and \(\nu\), confirming that autocorrelation reduces the amount of independent information in the samples.

Across all four prior configurations (three \(\lambda\) settings and the tighter location/scale priors), split-\(\hat R\) values were also below 1.01. The minimum and maximum split-\(\hat R\) values across these configurations were 1.0001 and 1.0026, respectively.

### 3.4 Acceptance rates and convergence issues

Acceptance rates are recorded separately for each parameter, chain, and prior configuration. The target of 0.44 is used as a burn-in tuning heuristic rather than a strict convergence criterion. The retained-period acceptance rates are examined to assess the efficiency of the random-walk proposals. Acceptance rates alone do not establish convergence. The main efficiency limitation is autocorrelation in the \(\sigma\) and \(\nu\) random walks, rather than evidence of between-chain non-convergence.

The diagnostics therefore support using the retained draws for posterior summaries. They do not prove that the model is correctly specified, that the return observations are independent, or that the sampler explores every possible posterior feature. In particular, convergence of the parameter sampler is distinct from the iid and constant-volatility assumptions of the return model.

## 4. Posterior distributions and credible intervals

The following table reports the baseline posterior mean, median, standard deviation, and equal-tailed 95% credible interval. The interval is the 2.5th to 97.5th percentile of the pooled retained draws.

| Parameter | Mean | Median | Posterior SD | 95% credible interval |
|---|---:|---:|---:|---:|
| \(\mu\) | 0.001586 | 0.001587 | 0.000426 | [0.000751, 0.002415] |
| \(\sigma\) | 0.009891 | 0.009879 | 0.000475 | [0.008975, 0.010843] |
| \(\nu\) | 4.0247 | 3.9375 | 0.6725 | [2.9498, 5.5646] |

### Interpretation

- **Location (\(\mu\)).** The posterior median is approximately 0.001587, or about 0.159% in daily log-return units. Its 95% credible interval is positive. This is the model's location parameter, not a guarantee of a positive future return on any particular day.
- **Scale (\(\sigma\)).** The posterior median is approximately 0.009879. This is the Student-t scale parameter, not the standard deviation. Since \(\nu>2\), the Student-t standard deviation is \(\sigma\sqrt{\nu/(\nu-2)}\); at the posterior medians this is approximately 0.01408 (about 1.41% per day).
- **Degrees of freedom (\(\nu\)).** The posterior median is approximately 3.94, and the 95% interval is well below values associated with a near-Normal tail in most of its range. This supports substantial heavy-tailed behavior. Since the interval includes values both below and above 4, the data leave uncertainty about whether the Student-t distribution's theoretical fourth moment (which exists only when \(\nu>4\)) is finite.

The posterior density plots for each parameter across prior settings are saved in ![Posterior sensitivity for mu](../figures/person3/posterior_mu_sensitivity_rebuilt.png)

![Posterior sensitivity for sigma](../figures/person3/posterior_sigma_sensitivity_rebuilt.png)

![Posterior sensitivity for nu](../figures/person3/posterior_nu_sensitivity_rebuilt.png).

## 5. Prior sensitivity analysis

### 5.1 Alternative exponential rates for \(\nu\)

The group already proposed three values for the shifted-exponential prior rate: \(\lambda=0.05,0.10,0.20\). The four-chain reruns give the following posterior medians and 95% credible intervals:

| Prior rate | Parameter | Median | 95% credible interval |
|---:|---|---:|---:|
| 0.05 | mu | 0.001590 | [0.000756, 0.002424] |
| 0.05 | sigma | 0.009882 | [0.009001, 0.010819] |
| 0.05 | nu | 3.9547 | [2.9817, 5.5064] |
| 0.10 | mu | 0.001590 | [0.000729, 0.002423] |
| 0.10 | sigma | 0.009890 | [0.008981, 0.010843] |
| 0.10 | nu | 3.9545 | [2.9701, 5.5174] |
| 0.20 | mu | 0.001592 | [0.000739, 0.002440] |
| 0.20 | sigma | 0.009844 | [0.008960, 0.010807] |
| 0.20 | nu | 3.8855 | [2.9360, 5.4087] |

The posterior distributions overlap substantially across the three rate settings. The posterior median of \(\nu\) moves only from 3.885 to 3.955. The conclusion that the fitted returns are heavy-tailed is therefore not sensitive to this tested range of the exponential rate.

### 5.2 More concentrated location and scale priors

The baseline priors for \(\mu\) and \(\sigma\) use scale 10, which is extremely diffuse relative to daily returns. As an additional check, we used \(\mu\sim N(0,0.02^2)\) and \(\sigma\sim\operatorname{HalfNormal}(0.03)\), retaining the baseline \(\nu\) prior. The baseline prior for \(\mu\), \(N(0,10^2)\), is deliberately diffuse relative to the observed daily return scale. To assess whether this choice affects the posterior, an additional analysis uses a more concentrated prior, \(N(0,0.02^2)\). The resulting posterior distributions are very similar, suggesting that the main conclusions are robust to this change in prior scale. The alternative-prior results were:

| Parameter | Median under baseline priors | Median under tighter priors | Tighter-prior 95% credible interval |
|---|---:|---:|---:|
| mu | 0.001587 | 0.001574 | [0.000737, 0.002423] |
| sigma | 0.009879 | 0.009884 | [0.008979, 0.010806] |
| nu | 3.9375 | 3.9376 | [2.9641, 5.4463] |

The posterior medians and intervals remain very similar under the more concentrated priors. This indicates that the likelihood is informative enough for these data to dominate the tested prior scales. This is a limited sensitivity analysis: it tests the stated prior families and scales, not every possible prior family or model specification.

### 5.3 Additional Analysis: Comparison of Posterior Risk Estimates Across MCMC Runs

As an additional validation exercise, VaR and ES were independently calculated using the four-chain posterior samples generated in Person 3's analysis.

The same Student-t risk formulas and positive-loss convention used in Person 4's analysis were applied. For each prior configuration (\(\lambda=0.05, 0.10, 0.20\)), the four chains were pooled, providing 48,000 retained draws per configuration. The resulting posterior risk estimates were compared with Person 4's results, which were calculated using 9,000 retained draws from Person 2's original MCMC implementation.

**Comparison of posterior mean risk estimates (%)**

| Prior | Risk Measure | Person 3 | Person 4 |
|---|---|---:|---:|
| 0.05 | VaR 95% | 1.961 | 1.963 |
| 0.05 | ES 95% | 3.048 | 3.052 |
| 0.05 | VaR 99% | 3.592 | 3.596 |
| 0.05 | ES 99% | 5.120 | 5.127 |
| 0.10 | VaR 95% | 1.963 | 1.963 |
| 0.10 | ES 95% | 3.053 | 3.053 |
| 0.10 | VaR 99% | 3.597 | 3.597 |
| 0.10 | ES 99% | 5.129 | 5.131 |
| 0.20 | VaR 95% | 1.963 | 1.965 |
| 0.20 | ES 95% | 3.068 | 3.067 |
| 0.20 | VaR 99% | 3.616 | 3.614 |
| 0.20 | ES 99% | 5.183 | 5.172 |

The results show close agreement between the two independent sampling runs. The largest absolute difference in posterior mean estimates is approximately 0.011 percentage points, observed for 99% ES under \(\lambda=0.20\).

The corresponding 95% Bayesian credible intervals also overlap substantially across all prior configurations and risk measures. This indicates that the two sampling runs produce similar posterior risk distributions, despite differences in the number of retained draws and sampling implementation.

Overall, this comparison provides additional evidence of numerical consistency between the independently generated posterior samples. It complements the convergence diagnostics by examining whether separate MCMC runs targeting the same model lead to similar financial risk estimates. However, agreement between the estimates does not independently establish convergence of Person 4's original samples or validate the model assumptions.

## 6. Overall conclusion

The four-chain diagnostics show good agreement between chains: split-\(\hat R\) is below 1.01 for all reported configurations. The posterior draws nevertheless exhibit autocorrelation, particularly for \(\sigma\) and \(\nu\), so effective sample size is materially lower than the raw number of retained iterations.

Under the baseline model, the posterior places the location near 0.00159, the Student-t scale near 0.00988, and the degrees of freedom near 3.94. The estimated degrees of freedom support a heavy-tailed return distribution. The posterior conclusions are stable across the three tested exponential rates for \(\nu\) and the additional more concentrated priors for \(\mu\) and \(\sigma\).

These diagnostics assess numerical sampling convergence, not the adequacy of the iid Student-t model. Person 1's EDA identified negative skewness and autocorrelation in squared returns, suggesting volatility clustering. The symmetric, constant-scale Student-t model does not explicitly capture these features. Person 3 conducts an independent four-chain rerun of the Student-t model to assess convergence, mixing, and prior sensitivity. These diagnostic chains are stored separately from the original MCMC outputs used by Person 4 for the VaR and ES calculations. The two analyses use the same model specification but different sampling configurations.

## 7. Files and reproducibility

- `person3_methodology.md` — this report section.
- `src/person3_run_chains.py` — generates four independent chains for each prior configuration and records retained-period acceptance rates.
- `src/person3_diagnostics.py` — calculates posterior summaries, classical split-R-hat, autocorrelation-based ESS, and generates trace, ACF, and posterior sensitivity plots.
- `data/GLD_returns.csv` — the 753-observation return series.
- `results/person3/` — retained chain draws, posterior summaries, diagnostic summaries, and acceptance-rate results.
- `figures/person3/` — trace plots, autocorrelation plots, and posterior sensitivity plots.

Each configuration uses four independent chains, with 15,000 iterations per chain and 3,000 burn-in iterations, leaving 12,000 retained draws per chain. No thinning is applied. The Person 3 outputs are stored separately to avoid overwriting other group members' results.
