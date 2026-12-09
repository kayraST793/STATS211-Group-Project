# Bayesian Estimation of Value at Risk and Expected Shortfall for GLD Using Metropolis-within-Gibbs Sampling

**STATS 211 — Introduction to Stochastic Processes**  
**Fall 2026, Session 2**

**Team Members:** Kayra Seike Tanrikulu, Binderiya Enkhtuvshin, Enkhjargal Bavuugarid, & Ly Minh Ngoc Tran

---

## 1. Introduction

This project investigates the financial risk associated with the SPDR Gold Shares ETF (GLD) using two risk measures: Value at Risk (VaR) and Expected Shortfall (ES) [1]. Daily log returns are modeled using a Student-t distribution to accommodate the heavy tails commonly observed in financial returns [2].

The model parameters are estimated using Bayesian inference and a Metropolis-within-Gibbs sampler. The resulting posterior samples are used to estimate VaR and ES while accounting for parameter uncertainty. Convergence diagnostics, prior sensitivity analysis, and model validation are conducted to assess the reliability and limitations of the results.

---

## 2. Data Preparation and Exploratory Data Analysis

### 2.1 Data Collection and Preparation

Historical daily price data for the SPDR Gold Shares ETF (GLD) were obtained from Yahoo Finance using the `yfinance` package in Python. Approximately three years of daily price data were collected, covering November 2023 to November 2026.

GLD was selected to investigate the financial risk associated with gold market returns.

![GLD adjusted closing prices](figures/eda/prices_time_series.png)

*Figure 1. GLD adjusted closing price time series.*

Rather than modeling absolute prices, daily log returns are used to analyze relative price changes and estimate financial risk.

Daily log returns were calculated as

$$
r_t = \log\left(\frac{P_t}{P_{t-1}}\right),
$$

where $P_t$ denotes the adjusted closing price on trading day $t$. The first observation was removed because it has no preceding price.

The resulting dataset contains 753 daily log returns.

### 2.2 Descriptive Statistics

**Table 1. Descriptive statistics of GLD daily log returns.**

| Statistic | Value |
|---|---:|
| Observations | 753 |
| Mean | 0.000900 |
| Standard deviation | 0.013890 |
| Minimum | -0.108412 |
| Maximum | 0.061647 |
| Skewness | -0.9490 |
| Excess kurtosis | 6.5216 |

The negative skewness indicates asymmetry toward negative returns, while the positive excess kurtosis suggests that extreme returns occur more frequently than expected under a Normal distribution. These findings suggest that a heavy-tailed distribution may be more appropriate than a normal distribution.

The most extreme negative log return occurred on January 30, 2026, with a value of approximately -0.1084. This coincided with a sharp decline in gold prices following the nomination of Kevin Warsh as the next Federal Reserve Chair [3]. This observation was retained because it reflects an actual market event, and extreme returns are especially relevant to financial risk estimation.

### 2.3 Return Time Series and Distribution

![Daily log returns](figures/eda/returns_time_series.png)

*Figure 2. GLD daily log-return time series.*

Daily returns generally fluctuate around zero. However, larger fluctuations appear more frequently in 2025 and 2026. Periods of large fluctuations suggest potential volatility clustering, a common characteristic of financial returns [2]. This is relevant because the proposed Student-t model assumes a constant scale parameter throughout the observation period.

![Return histogram](figures/eda/returns_histogram.png)

*Figure 3. Histogram of GLD daily log returns with a fitted Normal density.*

The histogram compares the distribution of observed daily log returns with a fitted Normal distribution. Returns are concentrated near the center, with extreme observations in both tails, especially the negative tail.

The Student-t distribution can accommodate heavier tails than the Normal distribution. However, its symmetry remains a potential limitation given the negative skewness observed in the data.

### 2.4 Serial Dependence and Volatility Clustering

Autocorrelation measures the linear association between observations separated by a given number of trading days.

![ACF of returns](figures/eda/returns_acf.png)

*Figure 4. Autocorrelation of daily log returns.*

The lag-one sample autocorrelation of daily log returns is -0.0433, suggesting weak linear dependence between consecutive returns. However, low autocorrelation does not necessarily imply independence [2].

![ACF of squared returns](figures/eda/squared_returns_acf.png)

*Figure 5. Autocorrelation of squared daily log returns.*

In contrast, squared returns exhibit positive autocorrelation across several lags. The lag-one sample autocorrelation is 0.1381. This provides further evidence of the volatility clustering observed in the return time series.

These findings suggest that the Student-t model cannot fully capture volatility clustering. Nevertheless, the Student-t distribution provides a framework for modeling the heavy-tailed behavior of daily returns.

---

## 3. Bayesian Student-t Model

### 3.1 Model Specification

Daily GLD log returns are assumed to be independent and identically distributed (iid) observations from a Student-t distribution:

$$
r_t \overset{\mathrm{iid}}{\sim} t_\nu(\mu,\sigma),
\qquad t=1,\ldots,n.
$$

The three unknown parameters are:

- $\mu$: Location parameter, representing the expected return when the mean exists.
- $\sigma$: Scale parameter, controlling the dispersion of returns.
- $\nu$: Degrees of freedom, controlling the heaviness of the distribution's tails.

The probability density function of the Student-t distribution with location parameter $\mu$, scale parameter $\sigma$, and degrees of freedom $\nu$ is given by [4, AI2]:

$$
f(r\mid\mu,\sigma,\nu)
=
\frac{
\Gamma\left(\frac{\nu+1}{2}\right)
}{
\Gamma\left(\frac{\nu}{2}\right)
\sqrt{\nu\pi}\sigma
}
\left[
1+\frac{(r-\mu)^2}{\nu\sigma^2}
\right]^{-\frac{\nu+1}{2}}.
$$

Assuming independence, the likelihood function for the observed returns is [AI3]:

$$
L(\mu,\sigma,\nu\mid\mathbf{r})
=
\prod_{t=1}^{n}
f(r_t\mid\mu,\sigma,\nu),
$$

where $n=753$.

Smaller values of $\nu$ correspond to heavier tails, while larger values cause the Student-t distribution to approach a Normal distribution.

The scale parameter $\sigma$ differs from the standard deviation. For $\nu>2$, the variance is:

$$
\operatorname{Var}(R)
=
\sigma^2\frac{\nu}{\nu-2}.
$$

We restrict $\nu>2$ to ensure that the variance is finite, allowing for a meaningful interpretation of return volatility. [AI1]

### 3.2 Prior Distributions

We assign independent prior distributions to each of the three unknown parameters.

#### Location Parameter

A Normal prior centered at zero with a standard deviation of 10 is used:

$$
\mu \sim N(0,10^2).
$$

#### Scale Parameter

A Half-Normal prior with a scale parameter of 10 is used:

$$
\sigma \sim \operatorname{HalfNormal}(10).
$$

The Half-Normal distribution ensures that the scale parameter remains positive.

#### Degrees of Freedom

A shifted Exponential prior is used:

$$
\nu-2 \sim \operatorname{Exponential}(\lambda).
$$

The expected value of the degrees of freedom under this prior is [AI1]:

$$
E(\nu)=2+\frac{1}{\lambda}.
$$

Three different rate parameters are considered to assess prior sensitivity.

**Table 2. Prior specifications for the degrees of freedom.**

| Prior rate $\lambda$ | Prior expected value of $\nu$ |
|---:|---:|
| 0.05 | 22 |
| 0.10 (baseline) | 12 |
| 0.20 | 7 |

We use $\lambda=0.10$ for the baseline model and the other two values for sensitivity analysis.

### 3.3 Posterior Distribution

Using Bayes' theorem and assuming independent priors, the joint posterior distribution is proportional to the product of the likelihood and prior distributions:

$$
p(\mu,\sigma,\nu\mid\mathbf{r})
\propto
L(\mu,\sigma,\nu\mid\mathbf{r})
p(\mu)p(\sigma)p(\nu).
$$

Since the posterior distribution is difficult to sample from directly, we use a Metropolis-within-Gibbs sampler to obtain posterior samples.

Although the Student-t distribution has a Normal-Gamma representation, we evaluate the Student-t likelihood directly without introducing latent variables.

---

## 4. Metropolis-within-Gibbs Sampling

### 4.1 Sampling Methodology

The Metropolis-within-Gibbs algorithm combines Gibbs sampling with Metropolis-Hastings updates. Each parameter is updated individually while conditioning on the current values of the remaining parameters [5, Section 11.3].

Each iteration consists of 3 steps:

1. Update $\mu$ conditional on the current values of $\sigma$ and $\nu$.
2. Update $\sigma$ conditional on the updated value of $\mu$ and the current value of $\nu$.
3. Update $\nu$ conditional on the updated values of $\mu$ and $\sigma$.

For each parameter, a new value is generated using a random-walk proposal and is accepted or rejected according to the Metropolis-Hastings acceptance probability [5, Section 11.2]:

$$
a(\theta,\theta^*)
=
\min\left\{
1,
\frac{
\pi(\theta^*)q(\theta\mid\theta^*)
}{
\pi(\theta)q(\theta^*\mid\theta)
}
\right\},
$$

where

- $\theta$ is the current parameter value.
- $\theta^*$ is the proposed parameter value.
- $\pi$ is the relevant conditional posterior density.
- $q$ is the proposal density.

While $\mu$ is updated on its original scale, $\sigma$ and $\nu$ are updated using the logarithmic transformations

$$
\eta_\sigma = \log(\sigma),
\qquad
\eta_\nu = \log(\nu-2).
$$

These transformations ensure that $\sigma>0$ and $\nu>2$. The acceptance probabilities account for the corresponding Jacobian adjustments.

### 4.2 Implementation and Proposal Tuning

The initial values of $\mu$ and $\sigma$ were set to the sample mean and standard deviation of the observed returns, respectively, with $\nu$ initialized at 8.

**Table 3. MCMC configuration.**

| Setting | Value |
|---|---:|
| Initial $\mu$ | 0.0009 |
| Initial $\sigma$ | 0.0139 |
| Initial $\nu$ | 8 |
| Total iterations | 200,000 |
| Burn-in iterations | 20,000 |
| Thinning interval | 20 |
| Retained posterior draws | 9,000 |
| Target acceptance rate | 0.44 |
| Random seed | 1 |

During burn-in, proposal step sizes were adjusted every 50 iterations. Step sizes were multiplied by $e^{0.1}$ if the acceptance rate exceeded 0.44 and by $e^{-0.1}$ otherwise. After burn-in, the step sizes remained fixed.

After discarding the burn-in iterations, every twentieth iteration was kept, resulting in 9,000 posterior draws for each prior specification.

The observed acceptance rates ranged from 0.417 to 0.510 across all parameters and prior specifications, indicating that the proposal distributions were reasonably tuned.

---

## 5. Convergence Diagnostics and Posterior Results

### 5.1 Convergence Diagnostics

Convergence and mixing were assessed using trace plots and autocorrelation plots [5].

![Burn-in trace plots](../figures/mcmc/burnin_trace_lambda_0.10.png)

*Figure 6. Burn-in trace plots for the baseline prior specification.*

The parameters move from their initial values toward their posterior regions during the early iterations. The degrees of freedom decrease from the initial value of 8 toward approximately 4, while the scale parameter decreases toward approximately 0.0099.

![Posterior trace plot](../figures/mcmc/trace_nu_lambda_0.10.png)<!-- Insert retained posterior trace plots. -->

*Figure 7. Posterior trace plots for the baseline prior specification.*

The retained trace plots help evaluate how well the sampler explores the posterior distribution and whether any persistent trends are present.

![MCMC autocorrelation comparison](../figures/mcmc/acf_comparison_lambda_0.10.png)

*Figure 8. Autocorrelation of posterior samples.*

Autocorrelation decreases as the lag increases for all three parameters. The location parameter exhibits faster mixing than the scale and degrees-of-freedom parameters.

**Table 4. Autocorrelation of the unthinned post-burn-in chain.**

| Parameter | ACF at lag 20 |
|---|---:|
| $\mu$ | Approximately 0.00 |
| $\sigma$ | Approximately 0.04 |
| $\nu$ | Approximately 0.05 |

The thinning interval of 20 reduces autocorrelation among retained observations but does not guarantee independence.

Overall, the diagnostics suggest reasonable mixing and stabilization of the sampler. However, since only one chain was run for each prior specification, convergence across independently initialized chains was not assessed.

### 5.2 Posterior Parameter Estimates

The posterior means, standard deviations, and 95% credible intervals obtained under the baseline prior specification ($\lambda=0.10$) are presented in Table 5.

**Table 5. Baseline posterior parameter estimates.**

| Parameter | Posterior mean | Posterior SD | 95% credible interval |
|---|---:|---:|---|
| $\mu$ | 0.001573 | 0.000426 | [0.000736, 0.002410] |
| $\sigma$ | 0.009888 | 0.000464 | [0.008998, 0.010829] |
| $\nu$ | 4.024927 | 0.650985 | [2.976273, 5.495432] |

![Prior and posterior distributions](../figures/mcmc/prior_vs_posterior.png)

*Figure 9. Comparison of prior and posterior distributions for the three model parameters under the baseline prior specification.*

The posterior mean of $\mu$ indicates a positive location parameter for daily GLD log returns. The posterior mean of $\sigma$ is approximately 0.0099.

The posterior mean of $\nu$ is approximately 4.02, indicating that the fitted Student-t distribution has substantially heavier tails than the Normal distribution. This is consistent with the findings of the exploratory data analysis.

The posterior distributions are more concentrated than their corresponding prior distributions, reflecting the information provided by the observed returns.

### 5.3 Prior Sensitivity Analysis

To assess whether the posterior estimates depend strongly on the selected prior for the degrees of freedom, the sampler was implemented under three Exponential prior rates:

$$
\lambda\in\{0.05,0.10,0.20\}.
$$

![Posterior sensitivity comparison](../figures/mcmc/nu_posterior_by_lambda.png)

*Figure 10. Posterior distributions of the degrees of freedom under different prior specifications.*

**Table 6. Posterior sensitivity of the degrees of freedom.**

| Prior rate ($\lambda$) | Prior mean | Posterior mean | Posterior SD | 95% credible interval |
|---:|---:|---:|---:|---|
| 0.05 | 22 | 4.032 | 0.657 | [2.97, 5.51] |
| 0.10 | 12 | 4.025 | 0.651 | [2.98, 5.50] |
| 0.20 | 7 | 3.976 | 0.635 | [2.95, 5.42] |


Despite differences in the prior expected values of the degrees of freedom, the resulting posterior distributions are highly similar. The posterior means remain close to 4, and the credible intervals overlap substantially.

These results suggest that the estimated tail heaviness is relatively insensitive to the tested prior rates and is primarily influenced by the observed return data.

---

## 6. Fitted Model Assessment

### 6.1 Residual Analysis

Posterior mean estimates from the baseline model were used to calculate residuals and assess the assumptions of the fitted Student-t distribution.

Because the model assumes a constant conditional mean, raw residuals are calculated as

$$
e_t=r_t-\hat{\mu}.
$$

The scale-standardized residuals are then calculated as

$$
z_t=\frac{r_t-\hat{\mu}}{\hat{\sigma}}.
$$

Under the fitted model, these residuals should approximately follow a standard Student-t distribution with $\hat{\nu}$ degrees of freedom [4].

![Scale-standardized residual time series](../figures/eda/residual_time_series.png)

*Figure 11. Scale-standardized residual time series.*

The residuals generally fluctuate around zero without an obvious persistent trend. However, their magnitude varies over time, particularly during 2026.

Extreme negative residuals are also more pronounced than positive residuals, consistent with the negative skewness observed during exploratory data analysis.

The residual time series closely resembles the original return time series shown in Figure 2. Because the fitted location and scale parameters are constant, standardization only shifts and rescales the returns without altering their temporal structure. Consequently, the volatility clustering observed during exploratory data analysis remains present in the residuals.

These findings highlight limitations of the fitted model's assumptions of independence, constant scale, and symmetry.

### 6.2 Tail Probability Comparison

To assess the fitted model's representation of extreme returns, theoretical lower and upper quantiles were calculated using the posterior mean parameter estimates.

For a tail probability $\alpha$, the theoretical thresholds are [4]:

$$
q_L = \hat{\mu} + \hat{\sigma} t_{\hat{\nu}}^{-1}(\alpha)
$$

$$
q_U = \hat{\mu} + \hat{\sigma} t_{\hat{\nu}}^{-1}(1-\alpha)
$$

Under the fitted model, the expected number of observations in each tail is

$$
n\alpha=753\alpha.
$$

**Table 7. Observed and expected tail frequencies.**

| Tail probability | Expected per tail | Observed lower tail | Observed upper tail |
|---:|---:|---:|---:|
| 5% | 37.65 | 47 (6.24%) | 31 (4.12%) |
| 1% | 7.53 | 11 (1.46%) | 2 (0.27%) |

At both probability levels, more observations fall below the fitted lower threshold than expected, while fewer observations exceed the upper threshold.

These findings are consistent with the negative skewness observed during exploratory data analysis and suggest that the symmetric Student-t model may underestimate the frequency of extreme negative returns.

This comparison is descriptive and conducted using the same observations used to estimate the model. It is not formal out-of-sample VaR backtesting and does not establish the accuracy of ES.

### 6.3 Model Assumptions and Limitations

**Table 8. Assessment of model assumptions.**

| Assumption | Observed evidence | Implication |
|---|---|---|
| Constant location | No obvious persistent trend | No clear visual evidence of changing location |
| Constant scale | Changing return and residual magnitudes | A single scale parameter may be inadequate |
| Independence | Positive autocorrelation of squared returns | Evidence of dependence in return magnitudes |
| Symmetry | Negative skewness and unequal tail frequencies | The model cannot explicitly represent negative skewness |
| Student-t distributional form | Heavy-tailed observations | Heavy tails are accommodated, but overall fit is not established |

Although the Student-t distribution accommodates heavy-tailed observations, its symmetric form cannot explicitly capture negative skewness [4]. Furthermore, the assumption of a constant scale parameter prevents the fitted model from accounting for time-varying volatility.

These limitations should be considered when interpreting the estimated financial risk measures.

---

## 7. Value at Risk and Expected Shortfall

### 7.1 Value at Risk

Value at Risk (VaR) measures a loss threshold associated with a specified confidence level over a given time horizon.

Let $R$ represent the daily log return and define the log-return loss as

$$
L=-R.
$$

For a confidence level $c$, VaR is defined as the $c$-quantile of the loss distribution [1]:

$$
\operatorname{VaR}_c=F_L^{-1}(c).
$$

Under the Student-t return model, this can be expressed as [1, 4]:

$$
\operatorname{VaR}_c
=
-\left[
\mu+\sigma t_\nu^{-1}(1-c)
\right].
$$

VaR estimates a loss threshold that is exceeded with probability $1-c$ under the fitted model.

However, VaR does not provide information about the magnitude of losses once this threshold is exceeded.

### 7.2 Expected Shortfall

Expected Shortfall (ES) addresses this limitation by measuring the expected loss conditional on exceeding the VaR threshold.

For a continuous loss distribution,  Expected Shortfall is defined as [1]:

$$
\operatorname{ES}_c
=
E[L\mid L\geq\operatorname{VaR}_c].
$$

Let

$$
q=t_\nu^{-1}(1-c),
$$

and let $f_\nu(q)$ denote the probability density of the standard Student-t distribution evaluated at $q$.

The Expected Shortfall for the Student-t model is

$$
\operatorname{ES}_c
=
-\mu+
\sigma
\frac{\nu+q^2}{\nu-1}
\frac{f_\nu(q)}{1-c}.
$$

Unlike VaR, ES accounts for the severity of losses beyond the specified quantile.

### 7.3 Bayesian Risk Estimation

Rather than calculating VaR and ES using only posterior mean parameter estimates, both risk measures were calculated for every retained joint posterior draw:

$$
\left(
\mu^{(i)},\sigma^{(i)},\nu^{(i)}
\right),
\qquad i=1,\ldots,9000.
$$

Each parameter combination produces a corresponding VaR and ES estimate:

$$
\operatorname{VaR}_c^{(i)} = -\left[\mu^{(i)} + \sigma^{(i)} t_{\nu^{(i)}}^{-1}(1-c)\right]
$$

Similarly, defining

$$
q^{(i)} = t_{\nu^{(i)}}^{-1}(1-c)
$$

the corresponding ES estimate is

$$
\operatorname{ES}_c^{(i)} = -\mu^{(i)} + \sigma^{(i)} \frac{\nu^{(i)}+(q^{(i)})^2}{\nu^{(i)}-1} \frac{f_{\nu^{(i)}}(q^{(i)})}{1-c}
$$

This procedure produces posterior distributions for both risk measures, allowing parameter uncertainty to be incorporated into the analysis [5].

Posterior means, standard deviations, and 95% credible intervals were calculated from these distributions. The credible intervals were obtained using the 2.5th and 97.5th percentiles of the posterior risk estimates.

Daily VaR and ES were estimated at the 95% and 99% confidence levels.

### 7.4 Risk Estimation Results

The posterior risk estimates obtained under the baseline prior specification are presented in Table 9.

**Table 9. Posterior VaR and ES estimates.**

| Risk measure | Posterior mean | Posterior SD | 95% credible interval |
|---|---:|---:|---|
| 95% VaR | 1.963% | 0.089% | [1.795%, 2.144%] |
| 95% ES | 3.053% | 0.210% | [2.703%, 3.527%] |
| 99% VaR | 3.597% | 0.251% | [3.173%, 4.156%] |
| 99% ES | 5.131% | 0.578% | [4.222%, 6.464%] |

All estimates are expressed in percentage log-return loss units.

![Posterior distributions of VaR and ES](../figures/risk_analysis/var_es_distributions.png)

*Figure 12. Posterior distributions of VaR and ES.*

Both VaR and ES increase as the confidence level increases. Furthermore, ES exceeds VaR at both confidence levels because ES accounts for the magnitude of losses beyond the VaR threshold.

The posterior uncertainty is greater at the 99% confidence level, particularly for ES. This reflects the greater uncertainty associated with estimating more extreme losses.

### 7.5 Sensitivity of Risk Estimates

VaR and ES were also calculated under the alternative prior specifications to assess the sensitivity of the financial risk estimates to the prior distribution of the degrees of freedom.

**Table 10. Risk estimates across prior specifications.**

| Prior rate | 95% VaR | 95% ES | 99% VaR | 99% ES |
|---:|---:|---:|---:|---:|
| 0.05 | 1.963% | 3.052% | 3.596% | 5.127% |
| 0.10 | 1.963% | 3.053% | 3.597% | 5.131% |
| 0.20 | 1.965% | 3.067% | 3.614% | 5.172% |

![Comparison of VaR and ES estimates](../figures/risk_analysis/risk_comparison.png)

*Figure 13. Risk estimates across prior specifications.*

The estimated risk measures remain similar across the three prior specifications. This is consistent with the posterior sensitivity analysis, which showed that the estimated degrees of freedom were relatively insensitive to the tested prior rates.

### 7.6 Financial Interpretation

The posterior mean 95% daily VaR is approximately 1.96%. Under the conditional Student-t model, this represents an estimated daily log-return loss threshold associated with a 5% exceedance probability.

The corresponding 95% ES is approximately 3.05%, indicating that the estimated average loss in the worst 5% of daily outcomes is substantially greater than the VaR threshold.

At the 99% confidence level, the posterior mean VaR increases to approximately 3.60%, while ES increases to approximately 5.13%.

The 95% credible interval for the 99% ES ranges from approximately 4.22% to 6.46%, demonstrating considerable uncertainty in the severity of extreme losses.

These values summarize the posterior distributions of the conditional risk measures rather than risk measures calculated from the full posterior predictive distribution.

Furthermore, because the fitted model does not account for negative skewness or volatility clustering, the estimated risk measures should be interpreted with caution, particularly during periods of elevated market volatility.

---

## 8. Conclusion

This project estimated the Value at Risk and Expected Shortfall of GLD daily log returns using a Bayesian Student-t model and Metropolis-within-Gibbs sampling.

Exploratory data analysis identified heavy tails, negative skewness, and evidence of volatility clustering. These findings motivated the use of a heavy-tailed distribution while also highlighting potential violations of the model assumptions.

The Bayesian estimation procedure produced a posterior mean degrees-of-freedom estimate of approximately 4.02, indicating substantially heavier tails than those of a Normal distribution. Sensitivity analysis demonstrated that the posterior parameter estimates and financial risk measures remained relatively stable across the three tested prior specifications.

Under the baseline model, the estimated 95% daily VaR and ES were approximately 1.96% and 3.05%, respectively, while the corresponding 99% estimates were approximately 3.60% and 5.13%. Posterior credible intervals quantified the uncertainty associated with these estimates.

Although the Student-t distribution accommodates heavy-tailed observations, its symmetry and constant scale assumptions limit its ability to capture the negative skewness and time-varying volatility observed in GLD returns.

Overall, the project demonstrates how Bayesian estimation and MCMC methods can be applied to financial risk assessment while explicitly accounting for parameter uncertainty and acknowledging model limitations.

---

## 9. Individual Contributions

| Team Member | Contribution |
|---|---|
| Kayra Seike Tanrikulu| Historical data collection, data preparation, exploratory data analysis, residual analysis, tail probability comparison,  model assumption assessment, & final report. |
| Binderiya Enkhtuvshin| Bayesian model specification, prior selection, posterior formulation, Metropolis-within-Gibbs sampler implementation, and proposal tuning. |
| Enkhjargal Bavuugarid | MCMC convergence diagnostics, posterior parameter analysis, and prior sensitivity assessment. |
| Ly Minh Ngoc Tran| VaR and ES methodology, implementation, posterior uncertainty estimation, risk sensitivity analysis, and financial interpretation. |

---

## 10. References

[1] Acerbi, C., & Tasche, D. (2002).
*Expected Shortfall: A Natural Coherent Alternative to Value at Risk.*
Economic Notes, 31(2), 379–388.
https://onlinelibrary.wiley.com/doi/abs/10.1111/1468-0300.00091

[2] Cont, R. (2001).
*Empirical properties of asset returns: Stylized facts and statistical issues.*
Quantitative Finance, 1(2), 223–236.
https://www.researchgate.net/publication/313727065_Empirical_properties_of_asset_returns_Stylized_facts_and_statistical_issues

[3] Associated Press. (2026, January 30).
*US stocks fall while a break in gold fever sends metals prices plunging.*
https://apnews.com/article/7f0eadba91bc2e550945eb49bc1085f3

[4] SciPy. (n.d.).
*Student's t continuous random variable (scipy.stats.t).*
https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html#scipy.stats.t

[5] Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B. (2013). *Bayesian Data Analysis* (3rd ed.). Chapman and Hall/CRC.

[6] Robert, C. P., & Casella, G. (1999). *Monte Carlo Statistical Methods*. Springer.

[7] Angelidis, T., & Degiannakis, S. (2009). *Econometric Modeling of Value-at-Risk*. Nova Science Publishers.

### AI Usage

[AI1] Chat-GPT-6.2. (2026, November 14). "how many dof do we need?"
Generated using OpenAI. https://chatgpt.com/

[AI2] ChatGPT (GPT-6.2). (2026, November 15). "based on this scipy doc, what does our pdf look like?"
Generated using OpenAI. https://chat.openai.com/

[AI3] ChatGPT (GPT-6.2). (2026, November 15). "and our likelihood?"
Generated using OpenAI. https://chat.openai.com/

---

## 11. AI Usage Declaration

Artificial intelligence tools were used to assist with understanding statistical concepts, reviewing mathematical formulations, debugging Python implementations, interpreting statistical results, and improving the organization and clarity of the project documentation, including drafting the report.
