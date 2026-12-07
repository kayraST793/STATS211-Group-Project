# Person 3 — MCMC Convergence Diagnostics and Posterior Analysis

## 1. Objective and Relationship to the Group Project

The objective of this section is to assess the convergence and mixing of the Bayesian Student-t model used to analyze GLD daily log returns. It complements Person 2's model and sampler implementation by independently rerunning the model with multiple MCMC chains, evaluating convergence diagnostics, summarizing posterior parameter estimates, and examining prior sensitivity.

Person 3's analysis consists of four independent chains for each prior configuration. The chains target the same marginal Student-t posterior distribution as Person 2's implementation but are run separately and stored in their own output directory. This allows the convergence and mixing of the independently generated samples to be evaluated without overwriting the original MCMC results used in Person 4's risk analysis.

The analysis also includes an additional comparison of Value at Risk (VaR) and Expected Shortfall (ES) estimates calculated from Person 3's posterior draws against Person 4's existing results.

## 2. Model and Sampling Methodology

### 2.1 Student-t Return Model

The daily log returns are modeled as independent and identically distributed observations from a Student-t location-scale distribution:

$$
r_t \mid \mu,\sigma,\nu \overset{iid}{\sim} t_\nu(\mu,\sigma),
$$

where:

- $\mu$ is the location parameter;
- $\sigma>0$ is the scale parameter;
- $\nu>2$ is the degrees-of-freedom parameter.

The likelihood is:

$$
L(\mu,\sigma,\nu) = \prod_{t=1}^{n} \frac{\Gamma\left(\frac{\nu+1}{2}\right)}{\Gamma\left(\frac{\nu}{2}\right)\sqrt{\nu\pi}\sigma} \left[ 1+\frac{1}{\nu}\left(\frac{r_t-\mu}{\sigma}\right)^2 \right]^{-\frac{\nu+1}{2}}.
$$

Equivalently, the log-likelihood is:

$$
\log L(\mu,\sigma,\nu) = n\left[ \log\Gamma\left(\frac{\nu+1}{2}\right) - \log\Gamma\left(\frac{\nu}{2}\right) - \frac{1}{2}\log(\nu\pi) - \log\sigma \right] - \frac{\nu+1}{2} \sum_{t=1}^{n} \log\left[ 1+\frac{1}{\nu}\left(\frac{r_t-\mu}{\sigma}\right)^2 \right].
$$

The model uses the same baseline prior specifications as Person 2:

$$
\mu\sim N(0,10^2),
$$

$$
\sigma\sim\operatorname{HalfNormal}(10),
$$

$$
\nu=2+\operatorname{Exponential}(\lambda=0.10).
$$

The prior for $\nu$ is shifted by 2 to ensure that the degrees of freedom remain greater than 2, giving the Student-t distribution a finite variance.

The prior sensitivity analysis also considers $\lambda=0.05$ and $\lambda=0.20$. An additional configuration uses more concentrated priors for the location and scale parameters:

$$
\mu\sim N(0,0.02^2), \qquad \sigma\sim\operatorname{HalfNormal}(0.03),
$$

while retaining $\lambda=0.10$ for the degrees-of-freedom prior.

### 2.2 Relationship to the Normal-Gamma Representation

The Student-t distribution can also be represented as a Normal-Gamma scale mixture:

$$
r_t\mid\mu,\sigma,w_t \sim N\left(\mu,\frac{\sigma^2}{w_t}\right),
$$

$$
w_t\sim \operatorname{Gamma}\left(\frac{\nu}{2},\frac{\nu}{2}\right),
$$

where the Gamma distribution uses the shape-rate parameterization.

Integrating out the latent precision variable $w_t$ produces the marginal Student-t distribution used in this analysis.

The implementation evaluates the marginal Student-t likelihood directly. It does not explicitly sample the latent precision variables. Thus, the model uses the marginal form of the Normal-Gamma representation rather than implementing an augmented sampler with additional latent-variable updates.

### 2.3 Metropolis-within-Gibbs Sampling

The posterior distribution is proportional to the likelihood multiplied by the three prior densities:

$$
p(\mu,\sigma,\nu\mid r) \propto L(\mu,\sigma,\nu) p(\mu)p(\sigma)p(\nu).
$$

The posterior conditionals do not have convenient standard forms for direct sampling. Therefore, the sampler uses Metropolis-within-Gibbs, performing three sequential Metropolis-Hastings updates in each iteration:

1. Update $\mu$ conditional on the current values of $\sigma$ and $\nu$.
2. Update $\sigma$ conditional on the newly updated $\mu$ and current $\nu$.
3. Update $\nu$ conditional on the newly updated $\mu$ and $\sigma$.

The proposal mechanisms are:

**Location parameter ($\mu$):**

A symmetric random-walk proposal is used:

$$
\mu'=\mu+\epsilon_\mu, \qquad \epsilon_\mu\sim N(0,s_\mu^2).
$$

Because the proposal is symmetric, no proposal-density correction is required.

**Scale parameter ($\sigma$):**

A log-scale random-walk proposal is used:

$$
\sigma'=\sigma\exp(\epsilon_\sigma), \qquad \epsilon_\sigma\sim N(0,s_\sigma^2).
$$

This transformation ensures that the proposed scale remains positive. The acceptance ratio includes the Jacobian correction:

$$
\log\left(\frac{\sigma'}{\sigma}\right).
$$

**Degrees-of-freedom parameter ($\nu$):**

A shifted-log random-walk proposal is used:

$$
\nu'=2+(\nu-2)\exp(\epsilon_\nu), \qquad \epsilon_\nu\sim N(0,s_\nu^2).
$$

This ensures that the proposed degrees of freedom remain greater than 2. The corresponding Jacobian correction is:

$$
\log\left(\frac{\nu'-2}{\nu-2}\right).
$$

Proposal step sizes are adapted every 50 iterations during burn-in. The adaptation procedure increases or decreases the step sizes according to whether the observed acceptance rate in the preceding window is above or below the target of 0.44. Adaptation stops after burn-in, so the retained posterior sampling uses fixed proposal step sizes.

### 2.4 Chain Configuration

Four independent chains were run for each of the following configurations:

- $\lambda=0.05$
- $\lambda=0.10$ (baseline)
- $\lambda=0.20$
- Tighter priors for $\mu$ and $\sigma$, with $\lambda=0.10$

Each chain used:

| Setting | Value |
|---|---:|
| Total iterations | 15,000 |
| Burn-in iterations | 3,000 |
| Retained iterations per chain | 12,000 |
| Number of chains per configuration | 4 |
| Total retained draws per configuration | 48,000 |
| Thinning | None |

The chains were initialized using dispersed starting values and different random-number generator seeds. No thinning was applied. Dependence between successive retained draws is instead accounted for through autocorrelation and effective sample size diagnostics.

## 3. MCMC Convergence Diagnostics

### 3.1 Trace Plots

Trace plots were generated for the baseline configuration ($\lambda=0.10$), overlaying the four independently initialized chains for each parameter.

The chains fluctuate around similar posterior regions, without sustained drift or clear separation between chains in the retained samples. This provides visual evidence that the chains explore similar regions of the posterior distribution.

**Figure 1. Baseline trace plots**

![Trace plot for mu](../figures/person3/trace_mu_lambda_0.10_rebuilt.png)

![Trace plot for sigma](../figures/person3/trace_sigma_lambda_0.10_rebuilt.png)

![Trace plot for nu](../figures/person3/trace_nu_lambda_0.10_rebuilt.png)

### 3.2 Autocorrelation Analysis

Although the chains explore similar posterior regions, successive retained draws are not independent. Autocorrelation is particularly noticeable for $\sigma$ and $\nu$.

The following table reports the average within-chain autocorrelation across the four baseline chains:

| Parameter | Lag 1 | Lag 5 | Lag 20 |
|---|---:|---:|---:|
| $\mu$ | 0.6313 | 0.0972 | -0.0069 |
| $\sigma$ | 0.8119 | 0.4328 | 0.0502 |
| $\nu$ | 0.8068 | 0.4272 | 0.0483 |

The location parameter exhibits faster autocorrelation decay than the scale and degrees-of-freedom parameters. The latter two retain more dependence between successive iterations.

This demonstrates why the 48,000 retained draws should not be treated as 48,000 independent observations. Effective sample size is used to account for the dependence between MCMC draws.

**Figure 2. Baseline autocorrelation plots**

![ACF plot for mu](../figures/person3/acf_mu_lambda_0.10_rebuilt.png)

![ACF plot for sigma](../figures/person3/acf_sigma_lambda_0.10_rebuilt.png)

![ACF plot for nu](../figures/person3/acf_nu_lambda_0.10_rebuilt.png)

### 3.3 Split-R-hat and Effective Sample Size

Split-$\hat R$ compares within-chain variation with between-chain variation after splitting each chain into two halves. Values close to 1 indicate that the split chains have similar distributions.

Effective sample size (ESS) estimates the number of independent draws represented by the autocorrelated samples.

For the baseline configuration ($\lambda=0.10$), the results are:

| Parameter | Split-$\hat R$ | ESS | Retained draws |
|---|---:|---:|---:|
| $\mu$ | 1.00023 | 11,042 | 48,000 |
| $\sigma$ | 1.00092 | 3,849 | 48,000 |
| $\nu$ | 1.00041 | 3,908 | 48,000 |

All baseline split-$\hat R$ values are below 1.01, indicating strong agreement between the four chains under this diagnostic.

The ESS values are substantially lower than the raw number of retained draws, particularly for $\sigma$ and $\nu$. This is consistent with the autocorrelation analysis.

Across all four configurations, the maximum split-$\hat R$ was approximately 1.00164. All reported values were below 1.01.

The implementation uses classical split-$\hat R$ and a custom autocorrelation-based initial-positive-sequence ESS approximation. These are not rank-normalized split-$\hat R$ or ArviZ bulk and tail ESS estimates.

### 3.4 Acceptance Rates

Acceptance rates were recorded separately for each parameter, chain, and prior configuration.

Across the retained sampling periods, the observed acceptance rates ranged from approximately 35.18% to 53.73%.

The target acceptance rate of 0.44 was used as a tuning heuristic during burn-in, rather than as a strict convergence criterion. Acceptance rates provide information about proposal efficiency, but they do not independently establish convergence.

The main efficiency limitation is the remaining autocorrelation in the scale and degrees-of-freedom parameters. The low split-$\hat R$ values indicate good agreement between chains, while the ESS results show that the effective amount of independent information is smaller than the raw draw count.

### 3.5 Interpretation of Convergence Results

Taken together, the trace plots, autocorrelation analysis, split-$\hat R$ values, and ESS estimates support the use of the retained Person 3 draws for posterior summaries.

However, these diagnostics assess numerical sampling behavior. They do not prove that the statistical model is correctly specified, that the return observations are independent, or that the sampler explores every possible feature of the posterior distribution.

## 4. Posterior Parameter Estimates

The following table reports the posterior mean, median, standard deviation, and equal-tailed 95% credible interval for the baseline configuration ($\lambda=0.10$).

All statistics are calculated from the pooled 48,000 retained draws across the four chains.

| Parameter | Mean | Median | Posterior SD | 95% Credible Interval |
|---|---:|---:|---:|---:|
| $\mu$ | 0.001585 | 0.001590 | 0.000431 | [0.000729, 0.002423] |
| $\sigma$ | 0.009897 | 0.009890 | 0.000472 | [0.008981, 0.010843] |
| $\nu$ | 4.0324 | 3.9545 | 0.6566 | [2.9701, 5.5174] |

The credible intervals are calculated from the 2.5th and 97.5th percentiles of the pooled posterior draws.

### 4.1 Location Parameter ($\mu$)

The posterior median of $\mu$ is approximately 0.001590, equivalent to about 0.159% in daily log-return units.

The 95% credible interval is entirely positive:

$$
[0.000729,\ 0.002423].
$$

Under the fitted model, this indicates that the posterior location is positive. It does not imply that every future daily return will be positive.

### 4.2 Scale Parameter ($\sigma$)

The posterior median of the Student-t scale parameter is approximately 0.009890, or about 0.989% in daily return units.

Importantly, $\sigma$ is the scale parameter, not the standard deviation of the Student-t distribution.

Since $\nu>2$, the theoretical standard deviation is:

$$
\operatorname{SD}(r_t\mid\mu,\sigma,\nu) = \sigma\sqrt{\frac{\nu}{\nu-2}}.
$$

Substituting the posterior medians of $\sigma$ and $\nu$ gives an approximate model-implied standard deviation of 0.01407, or 1.407% per day.

This is a plug-in calculation using the posterior medians, rather than a separate posterior summary of the standard deviation.

### 4.3 Degrees of Freedom ($\nu$)

The posterior median of $\nu$ is approximately 3.9545, with a 95% credible interval of:

$$
[2.9701,\ 5.5174].
$$

The relatively low degrees-of-freedom estimate indicates substantial heavy-tailed behavior compared with a Normal distribution.

The interval includes values both below and above 4. For a Student-t distribution, the fourth moment is finite only when $\nu>4$. Therefore, the posterior still reflects uncertainty about whether the theoretical fourth moment exists.

**Figure 3. Posterior distributions under alternative prior configurations**

![Posterior sensitivity for mu](../figures/person3/posterior_mu_sensitivity_rebuilt.png)

![Posterior sensitivity for sigma](../figures/person3/posterior_sigma_sensitivity_rebuilt.png)

![Posterior sensitivity for nu](../figures/person3/posterior_nu_sensitivity_rebuilt.png)

## 5. Prior Sensitivity Analysis

### 5.1 Alternative Exponential Rates for $\nu$

The first sensitivity analysis examines three values of the shifted-exponential prior rate:

$$
\lambda\in\{0.05,\ 0.10,\ 0.20\}.
$$

Each configuration contains four chains and 48,000 retained draws.

The resulting posterior medians and 95% credible intervals are:

| Prior rate | Parameter | Median | 95% Credible Interval |
|---:|---|---:|---:|
| 0.05 | $\mu$ | 0.001588 | [0.000740, 0.002423] |
| 0.05 | $\sigma$ | 0.009891 | [0.008988, 0.010842] |
| 0.05 | $\nu$ | 3.9605 | [2.9770, 5.5590] |
| 0.10 | $\mu$ | 0.001590 | [0.000729, 0.002423] |
| 0.10 | $\sigma$ | 0.009890 | [0.008981, 0.010843] |
| 0.10 | $\nu$ | 3.9545 | [2.9701, 5.5174] |
| 0.20 | $\mu$ | 0.001594 | [0.000753, 0.002430] |
| 0.20 | $\sigma$ | 0.009841 | [0.008951, 0.010798] |
| 0.20 | $\nu$ | 3.8843 | [2.9345, 5.3753] |

The posterior distributions overlap substantially across the three prior-rate settings.

The posterior median of $\nu$ changes only modestly, from approximately 3.8843 to 3.9605. The location and scale estimates also remain similar.

These results suggest that the conclusion of heavy-tailed behavior is robust to the three tested values of the exponential prior rate. This conclusion is limited to the prior configurations examined and does not establish robustness to every possible prior specification.

### 5.2 More Concentrated Priors for $\mu$ and $\sigma$

The baseline location and scale priors have standard deviation and scale parameters of 10, respectively. These are extremely diffuse relative to the observed daily return scale.

For comparison, a more concentrated prior configuration was tested:

$$
\mu\sim N(0,0.02^2),
$$

$$
\sigma\sim\operatorname{HalfNormal}(0.03),
$$

with the baseline $\nu$ prior unchanged.

The resulting posterior medians and credible intervals are:

| Parameter | Baseline Median | Tighter-Prior Median | Tighter-Prior 95% Credible Interval |
|---|---:|---:|---:|
| $\mu$ | 0.001590 | 0.001574 | [0.000737, 0.002423] |
| $\sigma$ | 0.009890 | 0.009884 | [0.008979, 0.010806] |
| $\nu$ | 3.9545 | 3.9376 | [2.9641, 5.4463] |

The posterior medians and intervals remain very similar under the more concentrated priors.

This suggests that the posterior estimates are not materially affected by the tested changes in the location and scale prior scales. However, this is a limited sensitivity analysis and does not rule out sensitivity to alternative prior families or model specifications.

### 5.3 Additional Analysis: Comparison of Posterior Risk Estimates

As an additional numerical consistency check, Person 3 independently calculated VaR and ES using the four-chain posterior samples generated in this analysis.

The same Student-t risk formulas and positive-loss convention used by Person 4 were applied.

For each prior-rate configuration, Person 3 pooled 48,000 retained draws from four independent chains. Person 4's existing analysis used 9,000 retained draws per configuration from the original MCMC implementation.

The comparison of posterior mean risk estimates is:

**Table: Comparison of posterior mean VaR and ES estimates (%)**

| Prior rate | Risk Measure | Person 3 | Person 4 |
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

The two analyses produce very similar posterior mean risk estimates.

The largest absolute difference is approximately 0.0111 percentage points, observed for 99% ES under $\lambda=0.20$. The largest relative difference is approximately 0.215%.

The corresponding 95% credible intervals also overlap substantially across all three prior configurations and both risk confidence levels.

This agreement provides additional evidence of numerical consistency between the independently generated posterior samples. It is useful as a cross-check because the two analyses use separate sampling runs and different numbers of retained draws.

However, agreement between the two sets of estimates does not independently establish convergence of Person 4's original chain or validate the statistical model itself. The convergence diagnostics reported in this section apply to Person 3's four-chain samples.

## 6. Overall Conclusion and Model Limitations

The four-chain analysis provides evidence of good numerical agreement between chains. All reported split-$\hat R$ values are below 1.01, with a maximum of approximately 1.00164 across the four prior configurations.

Nevertheless, the retained samples exhibit autocorrelation, particularly for $\sigma$ and $\nu$. The effective sample sizes are therefore considerably smaller than the raw number of retained iterations.

Under the baseline configuration, the posterior medians are approximately:

- $\mu=0.001590$
- $\sigma=0.009890$
- $\nu=3.9545$

The estimated degrees of freedom support a heavy-tailed return distribution. The posterior conclusions remain similar across the three tested exponential prior rates and the additional more concentrated location and scale priors.

The independent VaR and ES calculations also produce results close to Person 4's estimates, providing an additional numerical consistency check.

Several model limitations remain important:

1. **Symmetry:** The Student-t distribution used here is symmetric, whereas Person 1's exploratory analysis identified negative skewness in the observed returns. The model therefore does not explicitly capture asymmetric tail behavior.

2. **Constant volatility:** The model assumes a single scale parameter throughout the observation period. Person 1's analysis found positive autocorrelation in squared returns, suggesting volatility clustering that is not explicitly represented by the iid Student-t specification.

3. **Independence:** The model assumes that daily returns are independent and identically distributed. Low autocorrelation in raw returns alone does not establish independence.

4. **Model uncertainty:** Convergence diagnostics evaluate the numerical behavior of the MCMC sampler, not whether the Student-t model is the best description of the underlying financial return process.

Overall, the diagnostics support using Person 3's retained posterior samples for parameter summaries and the additional risk comparison. The conclusions should still be interpreted conditional on the assumptions and limitations of the fitted Student-t model.

## 7. Files and Reproducibility

The Person 3 analysis is implemented in the following files:

**Source code**

- `src/person3_run_chains.py` — runs the four independent chains for each prior configuration and records retained-period acceptance rates.
- `src/person3_diagnostics.py` — calculates posterior summaries, classical split-$\hat R$, autocorrelation-based ESS, and generates trace, ACF, and posterior sensitivity plots.
- `src/person3_risk_comparison.py` — calculates VaR and ES from Person 3's posterior draws and compares the results with Person 4's existing risk summaries.

**Input data**

- `data/GLD_returns.csv` — contains 753 daily log-return observations.

**Posterior chain outputs**

The four-chain samples are stored in `results/person3/`:

- `lambda_0.05_chain_1.csv` through `lambda_0.05_chain_4.csv`
- `lambda_0.10_chain_1.csv` through `lambda_0.10_chain_4.csv`
- `lambda_0.20_chain_1.csv` through `lambda_0.20_chain_4.csv`
- `tighter_prior_chain_1.csv` through `tighter_prior_chain_4.csv`

Each chain file contains 12,000 retained posterior draws with columns `mu`, `sigma`, and `nu`.

**Diagnostic and posterior summary outputs**

- `results/person3/person3_acceptance_rates.csv`
- `results/person3/person3_diagnostics_rebuilt.csv`
- `results/person3/person3_posterior_summary_rebuilt.csv`

**Risk comparison outputs**

- `results/risk_analysis/person3_risk_summary.csv`
- `results/risk_analysis/person3_vs_person4_risk_comparison.csv`

**Figures**

The trace plots, autocorrelation plots, and posterior sensitivity plots are stored in `figures/person3/`.

To reproduce the Person 3 analysis from the repository root, please run:

```bash
python3 src/person3_run_chains.py
python3 src/person3_diagnostics.py
python3 src/person3_risk_comparison.py