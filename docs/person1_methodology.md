# Person 1 — Data Preparation, Exploratory Data Analysis and Model Assumption Assessment

## 1. Data Collection and Preparation

The objective of this part of the project is to prepare financial return data for Bayesian Student-t modeling and evaluate the assumptions and limitations of the fitted Student-t model.

### 1.1 Data collection

Historical daily price data for the SPDR Gold Shares ETF (GLD)
were obtained from Yahoo Finance using the `yfinance` package
in Python. Approximately three years of daily price data were
collected, covering November 2023 to November 2026.

GLD was selected to investigate the financial risk associated
with gold market returns.

### 1.2 Original price time series

![Time series of GLD adjusted closing prices](../figures/eda/prices_time_series.png)

The original adjusted closing prices are plotted over the
three-year observation period to visualize the historical
performance of GLD before transforming the data into daily
log returns.

The price time series provides an overview of long-term price
movements and periods of market fluctuations. However, rather
than modeling absolute prices, daily log returns are used to
analyze relative price changes and estimate financial risk.

### 1.3 Log return calculation

Adjusted closing prices were extracted from `../data/GLD.csv` and converted into daily log returns:

$$r_t=\log\left(\frac{P_t}{P_{t-1}}\right).$$

Here, $P_t$ denotes the adjusted closing price on trading day $t$. The first observation has no preceding price and is removed. Log returns are additive over time and express price movements relative to the preceding trading day's price.

The resulting dataset contains 753 daily log returns from November 14, 2023 through November 13, 2026. Returns are expressed in decimal units and saved in `../data/GLD_returns.csv`.

## 2. Exploratory Data Analysis

### 2.1 Descriptive statistics

| Statistic | Value |
|---|---:|
| Observations | 753 |
| Mean | 0.000900 |
| Sample standard deviation | 0.013890 |
| Minimum | -0.108412 |
| First quartile | -0.005751 |
| Median | 0.001676 |
| Third quartile | 0.008660 |
| Maximum | 0.061647 |
| Skewness | -0.9490 |
| Excess kurtosis | 6.5216 |

The negative skewness indicates asymmetry toward negative returns. The positive excess kurtosis indicates substantially greater sample kurtosis than that of a Normal distribution. These observations motivate the use of a heavy-tailed distribution but do not establish that a Student-t distribution is an adequate fit.

The most extreme negative log return occurred on January 30, 2026, with a value of approximately -0.1084. This observation is retained in the analysis because extreme returns are relevant to financial risk estimation.

### 2.2 Return time series

![Time series of GLD daily log returns](../figures/eda/returns_time_series.png)

Daily returns generally fluctuate around zero. Larger fluctuations appear more frequently in 2025 and 2026, and periods of large fluctuations suggest potential volatility clustering. This is relevant because the proposed Student-t model assumes a constant scale parameter throughout the observation period.

### 2.3 Return distribution

![Histogram of GLD returns with fitted Normal density](../figures/eda/returns_histogram.png)

The histogram compares the empirical distribution with a Normal density fitted using the sample mean and maximum-likelihood standard deviation. Returns are concentrated near the center, with extreme observations in both tails, particularly the negative tail. The Normal distribution may not adequately represent these extreme observations. A Student-t distribution can accommodate heavier tails, although its symmetry remains a potential limitation.

### 2.4 Normal Q-Q plot (supplementary EDA)

![Normal Q-Q plot](../figures/eda/normal_qq_plot.png)

Most observations approximately follow the reference line near the center, while the tails deviate from the Normal reference, especially the left tail. This provides additional exploratory evidence of departures from normality. This plot is supplementary and does not assess the fit of the estimated Student-t model.

### 2.5 Serial dependence and volatility clustering

Autocorrelation measures the linear association between observations
separated by a given number of trading days.

![Autocorrelation of GLD returns](../figures/eda/returns_acf.png)

The autocorrelation of daily log returns remains close to zero
across most lags, with most values falling within the confidence
bounds. The lag-one autocorrelation is -0.0433, suggesting weak
linear dependence between consecutive returns. However, low
autocorrelation alone does not establish independence.

![Autocorrelation of squared GLD returns](../figures/eda/squared_returns_acf.png)

In contrast, squared returns exhibit positive autocorrelation
across several lags, particularly at shorter lags. The lag-one
autocorrelation is 0.1381, while the lag-two autocorrelation
is approximately 0.29.

Several autocorrelation values exceed the confidence bounds,
providing evidence of volatility clustering. This suggests
that periods of large price fluctuations tend to be followed
by further large fluctuations.

These findings suggest potential violations of the independence
and constant scale assumptions of the fitted Student-t model.

## 3. Fitted Model Assessment

This section assesses the statistical assumptions of the fitted return model, rather than convergence of the MCMC sampler. Sampler convergence is addressed separately in the Bayesian estimation methodology.

### 3.1 Estimated parameters

The model assumes that daily log returns are independently and identically distributed as a Student-t distribution with location $\mu$, scale $\sigma$ and degrees of freedom $\nu$:

$$r_t\overset{\mathrm{iid}}{\sim}t_\nu(\mu,\sigma^2).$$

The baseline MCMC output (`../results/mcmc/lambda_0.10/chain_1.csv`) contains 9,000 retained joint posterior draws. Posterior means are used as plug-in estimates for the following diagnostics.

| Parameter | Posterior mean |
|---|---:|
| Location $\mu$ | 0.00157349 |
| Scale $\sigma$ | 0.00988776 |
| Degrees of freedom $\nu$ | 4.02492730 |

The scale parameter is not the standard deviation. For $\nu>2$, the conditional variance is $\sigma^2\nu/(\nu-2)$.

### 3.2 Residual analysis

Because the model has a constant conditional mean, raw residuals are calculated as $e_t=r_t-\hat\mu$. The scale-standardized residuals are

$$z_t=\frac{r_t-\hat\mu}{\hat\sigma}.$$

Under the plug-in fitted model, these residuals should approximately follow a standard Student-t distribution with $\hat\nu$ degrees of freedom, rather than a standard Normal distribution.

![Scale-Standardized Residual](../figures/eda/residual_time_series.png)

Residuals generally fluctuate around zero without an obvious persistent trend. Their magnitude appears to vary over time, particularly in 2026. The minimum and maximum standardized residuals are -11.1234 and 6.0756, respectively. The residual skewness remains -0.9490 because shifting and positively rescaling the returns does not change skewness.

The lag-one autocorrelation of squared residuals is approximately 0.1382, consistent with the exploratory evidence of volatility clustering. Since the fitted location and scale are constant, the residual plot is a shifted and rescaled version of the original return series; it cannot remove temporal volatility patterns.

### 3.3 Tail probability comparison

To assess the fitted model's representation of extreme returns, theoretical lower and upper quantiles are calculated using the posterior mean parameters. For tail probability $\alpha$, define

$$q_L=\hat\mu+\hat\sigma t_{\hat\nu}^{-1}(\alpha),\qquad q_U=\hat\mu+\hat\sigma t_{\hat\nu}^{-1}(1-\alpha).$$

Under the fitted model, the expected number of observations in each tail is $753\alpha$. The following results were calculated directly from the saved returns and baseline posterior draws.

| Tail probability | Lower threshold | Upper threshold | Expected per tail | Observed lower | Observed upper |
|---|---:|---:|---:|---:|---:|
| 5% | -0.019468 | 0.022615 | 37.65 | 47 (6.24%) | 31 (4.12%) |
| 1% | -0.035349 | 0.038496 | 7.53 | 11 (1.46%) | 2 (0.27%) |

At both probability levels, more observations fall below the fitted lower threshold than expected, while fewer observations exceed the upper threshold. This is consistent with the negative skewness observed during EDA and suggests that the symmetric Student-t model may underestimate downside tail frequency at these thresholds.

This comparison is descriptive and in-sample. It is not formal out-of-sample VaR backtesting, a hypothesis test, or a full Bayesian posterior predictive check. It does not establish the accuracy of ES, which also depends on the magnitude of losses beyond the threshold.

## 4. Model Assumptions and Limitations

| Assumption | Evidence | Interpretation |
|---|---|---|
| Constant location | Return and residual time series | No obvious persistent trend; constancy is not formally established. |
| Constant scale | Residual time series and squared-return autocorrelation | Changing volatility suggests that a single scale parameter may be inadequate. |
| Independence | Return and squared-return autocorrelation | Potential dependence in return magnitudes challenges the iid assumption. |
| Symmetry | Negative skewness and unequal tail counts | A symmetric Student-t distribution cannot explicitly represent negative skewness. |
| Student-t distributional form | Heavy-tailed observations and fitted tail comparison | Heavy tails are accommodated, but the overall goodness of fit is not formally established. |


## 5. Summary

The GLD return series exhibits heavy tails, negative skewness and evidence consistent with volatility clustering. The Student-t distribution addresses heavy tails but does not explicitly account for asymmetry or time-varying volatility. These limitations should be acknowledged when interpreting the estimated VaR and ES and their uncertainty intervals. No alternative return model is required for this project.

## 6. Implementation and Reproducibility

| File | Purpose |
|---|---|
| `../data/data.py` | Download historical GLD prices using `yfinance` |
| `../src/data_prep.py` | Calculate and save daily log returns |
| `../src/eda.py` | Descriptive statistics and exploratory plots |
| `src/eda.py` | Residual analysis and tail probability comparison |
| `../results/mcmc/lambda_0.10/chain_1.csv` | Baseline posterior draws used for validation |