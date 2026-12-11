# Bayesian Estimation of Value at Risk and Expected Shortfall for GLD Using Metropolis-within-Gibbs Sampling

**STATS 211 — Introduction to Stochastic Processes**  
**Fall 2026, Session 2**

**Team Members:** Kayra Seike Tanrikulu, Binderiya Enkhtuvshin, Enkhjargal Bavuugarid, & Ly Minh Ngoc Tran

---

## 1. Introduction

This project investigates the financial risk associated with the SPDR Gold Shares ETF (GLD) using two risk measures: Value at Risk (VaR) and Expected Shortfall (ES). Daily log returns are modeled using a Student-t distribution.

The model parameters are estimated using Bayesian inference and a Metropolis-within-Gibbs sampler. The resulting posterior samples are used to estimate VaR and ES while accounting for parameter uncertainty. Convergence diagnostics and model validation are conducted to assess the reliability and limitations of the results.

---

## 2. Data Preparation and Exploratory Data Analysis

### 2.1 Data Collection and Preparation

Historical daily price data for the SPDR Gold Shares ETF (GLD) were sourced from Yahoo Finance using the `yfinance` package in Python. Approximately three years of daily price data were collected, covering November 2023 to November 2026.

GLD was selected to investigate the financial risk associated with gold market returns.

![GLD adjusted closing prices](../figures/eda/prices_time_series.png)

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

The most extreme negative log return occurred on January 30, 2026, with a value of approximately -0.1084. This coincided with a sharp decline in gold prices following the nomination of Kevin Warsh as the next Federal Reserve Chair [1]. This observation was retained because it reflects an actual market event.

### 2.3 Return Time Series and Distribution

![Daily log returns](../figures/eda/returns_time_series.png)

*Figure 2. GLD daily log-return time series.*

Daily returns generally fluctuate around zero. However, larger fluctuations appear more frequently in 2025 and 2026. Periods of large fluctuations suggest potential volatility clustering, a common characteristic of financial returns [2]. This is relevant because the proposed Student-t model assumes a constant scale parameter throughout the observation period.

![Return histogram](../figures/eda/returns_histogram.png)

*Figure 3. Histogram of GLD daily log returns with a fitted Normal density.*

The histogram compares the distribution of observed daily log returns with a fitted Normal distribution. Returns are concentrated near the center, with extreme observations in both tails, especially the negative tail.

The Student-t distribution can accommodate heavier tails than the Normal distribution. However, the symmetry of the Student-t distribution limits its ability to capture the negative skewness observed in the data.

### 2.4 Serial Dependence and Volatility Clustering

Autocorrelation measures the linear association between observations separated by a given number of trading days.

![ACF of returns](../figures/eda/returns_acf.png)

*Figure 4. Autocorrelation of daily log returns.*

The lag-one sample autocorrelation of daily log returns is -0.0433, suggesting weak linear dependence between consecutive returns. However, low autocorrelation does not necessarily imply independence [2].

![ACF of squared returns](../figures/eda/squared_returns_acf.png)

*Figure 5. Autocorrelation of squared daily log returns.*

In contrast, squared returns exhibit positive autocorrelation across several lags. The lag-one sample autocorrelation is 0.1381. This provides further evidence of volatility clustering, which the proposed iid Student-t model cannot capture.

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

The probability density function of the Student-t distribution with location parameter $\mu$, scale parameter $\sigma$, and degrees of freedom $\nu$ is given by [3, AI2]:

$$
f(r\mid\mu,\sigma,\nu)=\frac{\Gamma\left(\frac{\nu+1}{2}\right)}{\Gamma\left(\frac{\nu}{2}\right)\sqrt{\nu\pi}\sigma}\left[1+\frac{(r-\mu)^2}{\nu\sigma^2}\right]^{-\frac{\nu+1}{2}}
$$

Assuming independence, the likelihood function for the observed returns is [AI3]:

$$
L(\mu,\sigma,\nu\mid\mathbf{r})=\prod_{t=1}^{n}f(r_t\mid\mu,\sigma,\nu)
$$

where $n=753$.

### 3.2 Prior Distributions

#### Location Parameter

A Normal prior centered at zero with a standard deviation of 10 is used:

$$
\mu \sim N(0,10^2).
$$

#### Scale Parameter

A Half-Normal prior with a scale parameter of 10 is used:

$$
\sigma \sim \mathrm{HalfNormal}(10)
$$

The Half-Normal distribution ensures that the scale parameter remains positive.

#### Degrees of Freedom

A shifted Exponential prior with a rate parameter of $\lambda=0.10$ is used:

$$
\nu-2 \sim \mathrm{Exponential}(0.10).
$$

We restrict $\nu>2$ to ensure finite variance, allowing for a meaningful interpretation of return volatility [AI1].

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

The Metropolis-within-Gibbs sampler updates each parameter individually while conditioning on the current values of the remaining parameters [4, Section 11.3].

Each iteration consists of three steps:

1. Update $\mu$ conditional on the current values of $\sigma$ and $\nu$.
2. Update $\sigma$ conditional on the updated value of $\mu$ and the current value of $\nu$.
3. Update $\nu$ conditional on the updated values of $\mu$ and $\sigma$.

For each parameter, a new value is generated using a random-walk proposal and is accepted or rejected according to the Metropolis-Hastings acceptance probability [4, Section 11.2].

While $\mu$ is updated on its original scale, $\sigma$ and $\nu$ are updated using the logarithmic transformations:

$$
\eta_\sigma = \log(\sigma), \qquad \eta_\nu = \log(\nu-2).
$$

These transformations ensure that $\sigma>0$ and $\nu>2$.

### 4.2 Implementation and Proposal Tuning

The initial values of $\mu$ and $\sigma$ were set to the sample mean and standard deviation of the observed returns, respectively, with $\nu$ initialized at 8.

**Table 2. MCMC configuration.**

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
Convergence and mixing were assessed using trace plots, autocorrelation plots, effective sample size (ESS), and Monte Carlo standard error (MCSE).

![Trace plot of mu](../figures/person3/trace_mu_lambda_0.10.png)

![Trace plot of sigma](../figures/person3/trace_sigma_lambda_0.10.png)

![Trace plot of nu](../figures/person3/trace_nu_lambda_0.10.png)

*Figure 6. Posterior trace plots.*

The retained trace plots help evaluate how well the sampler explores the posterior distribution and whether any persistent trends are present.

![MCMC autocorrelation comparison](../figures/mcmc/acf_comparison_lambda_0.10.png)

*Figure 7. Autocorrelation of the raw MCMC chains before thinning, with the selected thinning interval marked.*

Autocorrelation decreases as the lag increases for all three parameters. The location parameter exhibits faster mixing than the scale and degrees-of-freedom parameters.

**Table 3a. Effective sample size and Monte Carlo standard error.**

| Parameter | Estimated ESS | MCSE |
|---|---:|---:|
| $\mu$ | 8,448.65 | 0.0000046 |
| $\sigma$ | 8,095.82 | 0.0000052 |
| $\nu$ | 7,907.04 | 0.007321 |

ESS was estimated using an initial-positive-sequence approximation based on the autocorrelation of posterior samples. MCSE was approximated as the posterior standard deviation divided by the square root of ESS:

$$
\mathrm{MCSE} \approx \frac{\mathrm{SD}(\theta\mid\mathbf{r})}{\sqrt{\mathrm{ESS}}}.
$$

The estimated ESS values range from approximately 87.86% to 93.87% of the 9,000 retained draws. These estimates suggest relatively efficient sampling, although ESS measures sampling efficiency rather than independently establishing convergence. Since the ESS estimator is approximate, the resulting ESS and MCSE values should also be interpreted as approximate. The relatively small MCSE values indicate limited estimated Monte Carlo error in the posterior mean estimates. Convergence across independently initialized chains was not assessed.

**Table 3b. Within-chain stability: first half versus second half of the baseline chain.**

| Parameter | First-half mean | Second-half mean | Difference |
|---|---:|---:|---:|
| $\mu$ | 0.001568 | 0.001579 | 0.000011 |
| $\sigma$ | 0.009889 | 0.009886 | -0.000003 |
| $\nu$ | 4.037695 | 4.012160 | -0.025536 |

The posterior means from the first and second halves of the retained chain are similar for all three parameters. This provides additional evidence of within-chain stability, although agreement between the two halves alone does not prove convergence.

**Table 3c. Posterior correlations between model parameters under the baseline prior specification.**

| Parameter pair | Posterior correlation |
|---|---:|
| $\mu,\sigma$ | -0.107 |
| $\mu,\nu$ | -0.110 |
| $\sigma,\nu$ | 0.683 |

The strongest posterior association is between $\sigma$ and $\nu$, with a positive correlation of approximately 0.683. This indicates that the scale and degrees-of-freedom parameters are positively associated in the posterior distribution. Accounting for these relationships is important when interpreting joint parameter uncertainty.

### 5.2 Posterior Parameter Estimates

The posterior means, standard deviations, and 95% credible intervals obtained under the baseline prior specification ($\lambda=0.10$) are presented in Table 4a.

**Table 4a. Baseline posterior parameter estimates.**

| Parameter | Posterior mean | Posterior SD | 95% credible interval |
|---|---:|---:|---|
| $\mu$ | 0.001573 | 0.000426 | [0.000736, 0.002410] |
| $\sigma$ | 0.009888 | 0.000464 | [0.008998, 0.010829] |
| $\nu$ | 4.024927 | 0.650985 | [2.976273, 5.495432] |

![Prior and posterior distributions](../figures/mcmc/prior_vs_posterior.png)

*Figure 8. Comparison of prior and posterior distributions for the three model parameters under the baseline prior specification.*

The posterior mean of $\nu$ is approximately 4.02, indicating that the fitted Student-t distribution has substantially heavier tails than the Normal distribution. This is consistent with the findings of the exploratory data analysis.

The posterior distributions are more concentrated than their corresponding prior distributions, reflecting the information provided by the observed returns.

### 5.3 Prior Sensitivity Analysis

To examine the sensitivity of the posterior estimates to the prior specification, three values of the exponential prior rate parameter were considered: λ = 0.05, 0.10, and 0.20. The posterior means under each specification are presented in Table 4b.

**Table 4b. Posterior parameter means under different prior specifications.**

| Parameter | λ = 0.05 | λ = 0.10 | λ = 0.20 |
|---|---:|---:|---:|
| μ | 0.001571 | 0.001573 | 0.001578 |
| σ | 0.009892 | 0.009888 | 0.009869 |
| ν | 4.031554 | 4.024927 | 3.976494 |

The posterior estimates remain similar across the three prior specifications. In particular, the estimated degrees of freedom remain close to 4, suggesting that the conclusion of heavy-tailed return behavior is relatively insensitive to the tested prior values. However, this analysis only examines sensitivity to the selected values of the prior rate parameter.

**Table 4c. Within-chain stability: first half versus second half of the baseline chain.**

| Parameter | First-half mean | Second-half mean | Difference |
|---|---:|---:|---:|
| $\mu$ | 0.001568 | 0.001579 | 0.000011 |
| $\sigma$ | 0.009889 | 0.009886 | -0.000003 |
| $\nu$ | 4.037695 | 4.012160 | -0.025536 |

The posterior means from the first and second halves of the retained chain are similar for all three parameters. This provides additional evidence of within-chain stability, although agreement between the two halves alone does not prove convergence.

**Table 4d. Posterior correlations between model parameters under the baseline prior specification.**

| Parameter pair | Posterior correlation |
|---|---:|
| $\mu,\sigma$ | -0.107 |
| $\mu,\nu$ | -0.110 |
| $\sigma,\nu$ | 0.683 |

The strongest posterior association is between $\sigma$ and $\nu$, with a positive correlation of approximately 0.683. This indicates that the scale and degrees-of-freedom parameters are positively associated in the posterior distribution. Accounting for these relationships is important when interpreting joint parameter uncertainty.
---

## 6. Fitted Model Assessment

### 6.1 Residual Analysis

Scale-standardized residuals were calculated using the posterior mean estimates:

$$
z_t=\frac{r_t-\hat{\mu}}{\hat{\sigma}}.
$$

Under the fitted model, these residuals should approximately follow a standard Student-t distribution with $\hat{\nu}$ degrees of freedom [3].

![Scale-standardized residual time series](../figures/eda/residual_time_series.png)

*Figure 9. Scale-standardized residual time series.*

Since the fitted location and scale parameters are constant, standardization only shifts and rescales the returns. The negative skewness and volatility clustering identified during exploratory data analysis therefore remain present in the residuals.

### 6.2 Tail Probability Comparison

The observed and expected tail frequencies were compared using quantiles calculated from the posterior mean estimates [3].

**Table 5. Observed and expected tail frequencies.**

| Tail probability | Expected per tail | Observed lower tail | Observed upper tail |
|---:|---:|---:|---:|
| 5% | 37.65 | 47 (6.24%) | 31 (4.12%) |
| 1% | 7.53 | 11 (1.46%) | 2 (0.27%) |

At both probability levels, more observations fall in the lower tail than expected, while fewer fall in the upper tail. This suggests that the fitted model may underestimate the frequency of extreme negative returns.

This comparison evaluates the model using the same data used to estimate its parameters.

---

## 7. Value at Risk and Expected Shortfall

### 7.1 Value at Risk

Value at Risk (VaR) measures the loss threshold associated with a specified confidence level [5].

For a confidence level $c$, the lower-tail probability is $\alpha=1-c$.

For each posterior parameter draw $i$, the lower-tail return quantile is:

$$
q_{\alpha,i}=\mu_i+\sigma_i t_{\nu_i}^{-1}(\alpha).
$$

Using a positive loss convention, VaR is calculated as:

$$
\mathrm{VaR}_{c,i}=-q_{\alpha,i}
$$

### 7.2 Expected Shortfall

Expected Shortfall (ES) measures the expected loss beyond the VaR threshold [5].

For each posterior parameter draw $i$, ES is calculated as:

$$
\mathrm{ES}_{c,i}=-\mu_i+\sigma_i\left(\frac{\nu_i+a_i^2}{\nu_i-1}\right)\frac{f_{\nu_i}(a_i)}{\alpha}.
$$

where:

- $a_i=t_{\nu_i}^{-1}(\alpha)$.
- $f_{\nu_i}(a_i)$ is the standard Student-t probability density evaluated at $a_i$.
- $\alpha=1-c$.

### 7.3 Posterior Uncertainty

VaR and ES were calculated for each of the 9,000 retained posterior parameter draws at the 95% and 99% confidence levels.

The resulting posterior distributions were used to calculate posterior means and 95% credible intervals. The credible intervals were obtained using the 2.5th and 97.5th percentiles of the corresponding distributions.

### 7.4 Risk Estimation Results

All estimates are expressed as percentages of daily log-return losses.

**Table 6. Posterior VaR and ES estimates.**

| Risk measure | Posterior mean | 95% credible interval |
|---|---:|---|
| 95% VaR | 1.963% | [1.795%, 2.144%] |
| 95% ES | 3.053% | [2.703%, 3.527%] |
| 99% VaR | 3.597% | [3.173%, 4.156%] |
| 99% ES | 5.131% | [4.222%, 6.464%] |

![Posterior distributions of VaR and ES](../figures/risk_analysis/var_es_distributions.png)

*Figure 10. Posterior distributions of VaR and ES.*

The posterior distributions are wider at the 99% confidence level, particularly for ES, indicating greater uncertainty when estimating more extreme losses.

![Comparison of risk measures](../figures/risk_analysis/risk_comparison.png)

*Figure 11. Posterior means and 95% credible intervals of VaR and ES.*

Both risk measures increase with the confidence level, with ES consistently exceeding VaR.

### 7.5 Financial Interpretation

The estimated 95% VaR of 1.963% indicates that daily log-return losses are expected to exceed this threshold with a probability of 5%. The corresponding ES of 3.053% represents the average loss in the worst 5% of outcomes under the model.

At the 99% confidence level, VaR and ES increase to 3.597% and 5.131%, respectively.

ES is higher than VaR at both confidence levels, showing that losses beyond the VaR threshold can be substantially larger.

The wider credible intervals at the 99% confidence level indicate greater uncertainty when estimating extreme losses. These intervals reflect uncertainty in the estimated parameters but do not account for model limitations or changes in market conditions.

---

## 8. Conclusion

This project estimated the Value at Risk (VaR) and Expected Shortfall (ES) of GLD daily log returns using a Bayesian Student-t model and Metropolis-within-Gibbs sampling.

Exploratory data analysis identified heavy tails, negative skewness, and volatility clustering. The posterior mean estimate of the degrees of freedom was approximately 4.02, supporting the use of a heavy-tailed distribution. The MCMC diagnostics indicated relatively high estimated effective sample sizes, small Monte Carlo standard errors, and broadly stable sampling behavior. However, these diagnostics do not establish convergence across independently initialized chains.

The prior sensitivity analysis showed that posterior parameter estimates remained similar across the three tested prior specifications, suggesting limited sensitivity to the selected values of the exponential prior rate parameter.

The estimated 95% daily VaR and ES were approximately 1.96% and 3.05%, respectively, while the corresponding 99% estimates were approximately 3.60% and 5.13%. The credible intervals showed greater uncertainty when estimating more extreme losses.

Although the Student-t model captures heavy-tailed behavior, its symmetry and constant-scale assumptions prevent it from fully capturing the negative skewness and volatility clustering observed in the data.

Overall, considering both VaR and ES provides a more complete assessment of financial risk than relying on VaR alone. However, the results should be interpreted with consideration of the model's limitations.

---

## 9. Individual Contributions

| Team Member | Contribution |
|---|---|
| Kayra Seike Tanrikulu | Data collection and preparation, exploratory data analysis, model assumption assessment, and final report preparation. |
| Binderiya Enkhtuvshin | Bayesian model specification, prior selection, posterior formulation, Metropolis-within-Gibbs sampler implementation, and proposal tuning. |
| Enkhjargal Bavuugarid | MCMC convergence diagnostics and sampling stability analysis, posterior parameter analysis, and presentation design. |
| Ly Minh Ngoc Tran | VaR and ES estimation, uncertainty quantification, and financial interpretation. |

---

## 10. References

[1] Associated Press. (2026, January 30).
*US stocks fall while a break in gold fever sends metals prices plunging.*
https://apnews.com/article/7f0eadba91bc2e550945eb49bc1085f3

[2] Cont, R. (2001).
*Empirical properties of asset returns: Stylized facts and statistical issues.*
Quantitative Finance, 1(2), 223–236.
https://doi.org/10.1080/713665670

[3] SciPy. (n.d.).
*Student's t continuous random variable (scipy.stats.t).*
https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html

[4] Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B. (2013).
*Bayesian Data Analysis* (3rd ed.).
Chapman and Hall/CRC.

[5] Acerbi, C., & Tasche, D. (2002).
*Expected Shortfall: A Natural Coherent Alternative to Value at Risk.*
Economic Notes, 31(2), 379–388.
https://onlinelibrary.wiley.com/doi/abs/10.1111/1468-0300.00091

### AI Usage

[AI1] Chat-GPT-6.2. (2026, November 14). "how many dof do we need?"
Generated using OpenAI. https://chatgpt.com/

[AI2] Chat-GPT-6.2. (2026, November 15). "based on this scipy doc, what does our pdf look like?"
Generated using OpenAI. https://chat.openai.com/

[AI3] Chat-GPT-6.2. (2026, November 15). "and our likelihood?"
Generated using OpenAI. https://chat.openai.com/

[AI4] Claude Sonnet 5.5, Anthropic. (2026, December 8). "how is our project? grade and suggest improvement"
Generated using Anthropic Claude. https://claude.ai/

[AI5] Claude Sonnet 5.5, Anthropic. (2026, December 8). "check it now"
Generated using Anthropic Claude. https://claude.ai/

[AI6] Claude Sonnet 5.5, Anthropic. (2026, December 11). "access github again and check"
Generated using Anthropic Claude. https://claude.ai/

---

## 11. AI Usage Declaration

Artificial intelligence tools, primarily ChatGPT & Claude, were used throughout the project to assist with the following tasks:

- **Conceptual understanding:** Understanding statistical concepts, including the Student-t distribution, Bayesian inference, prior and posterior distributions, Metropolis-within-Gibbs sampling, convergence diagnostics, Value at Risk, and Expected Shortfall.

- **Mathematical formulation:** Assisting with the formulation, derivation, and verification of mathematical equations used throughout the project, including the probability density function, likelihood function, posterior distribution, and risk measures.

- **Programming and implementation:** Assisting with the development, review, debugging, and improvement of Python code used for data preparation, statistical analysis, Bayesian estimation, visualization, and financial risk estimation.

- **Interpretation of results:** Assisting with the interpretation of statistical results, diagnostic plots, posterior parameter estimates, model assumptions, and limitations.

- **Report preparation:** Assisting with the revision and improvement of the clarity and presentation of the final report.

