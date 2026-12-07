# STATS211 Group Project: Bayesian Student-t Risk Model for GLD

Bayesian estimation of Value at Risk (VaR) and Expected Shortfall (ES) for the SPDR Gold Shares ETF (GLD). Daily log returns (14 Nov 2023 to 13 Nov 2026, 753 observations) are modelled as iid Student-t with location \(\mu\), scale \(\sigma\) and degrees of freedom \(\nu\). The posterior is sampled with a Metropolis-within-Gibbs sampler written from scratch.

## Main results (baseline prior, \(\lambda = 0.10\))

| Quantity | Result |
| :--- | :--- |
| Degrees of freedom \(\nu\) | posterior median about 3.94, 95% credible interval about \([2.97, 5.52]\) (heavy tails) |
| VaR 95% / ES 95% (daily loss) | \(1.963\%\) / \(3.053\%\) |
| VaR 99% / ES 99% (daily loss) | \(3.597\%\) / \(5.131\%\) |
| Convergence (4 chains) | split \(\hat{R}\) below 1.01 for every parameter and prior |
| Prior sensitivity | conclusions stable across \(\lambda = 0.05, 0.10, 0.20\) and tighter \(\mu\)/\(\sigma\) priors |

The model is an iid, symmetric, constant-scale Student-t. It does not capture the negative skewness or volatility clustering seen in the data, so risk estimates are conditional on those assumptions. See each report for details.

## Who did what

| Person | Part | Report |
| :---: | :--- | :--- |
| 1 | Data preparation, EDA, model assumption checks | `docs/person1_methodology.md` |
| 2 | Bayesian model and Metropolis-within-Gibbs sampler | `docs/person2_methodology.md` |
| 3 | MCMC diagnostics, posterior summaries, prior sensitivity | `docs/person3_methodology.md` |
| 4 | VaR and ES | `docs/person4_risk_analysis.md` |

## Repository layout

data/        GLD prices and daily log returns
src/         all code (run from the repository root)
results/     mcmc/ (Person 2 chains), person3/ (Person 3 chains and tables), risk_analysis/
figures/     eda/, mcmc/, person3/, risk_analysis/
docs/        the four written reports
Setup

Python 3.10 or newer is needed (the code uses list[...] and X | None type hints).

bash
pip install numpy pandas scipy matplotlib statsmodels yfinance

yfinance is only needed to re-download the data. The repository already contains data/GLD.csv and data/GLD_returns.csv.

How to run

Run everything from the repository root, in this order. The committed results already exist, so you only need to re-run a step if you change something.

Step	Command	Time	Produces
1. Download prices (optional)	cd data && python data.py && cd ..	seconds	data/GLD.csv
2. Log returns	python src/data_prep.py	seconds	data/GLD_returns.csv
3. MCMC (Person 2)	python src/run_mcmc.py	about 10 min	results/mcmc/lambda_*/chain_1.csv, figures/mcmc/
4. EDA (Person 1)	python src/eda.py	seconds	figures/eda/
5. VaR and ES (Person 4)	python src/var_es.py	seconds	results/risk_analysis/, figures/risk_analysis/
6. Four-chain reruns (Person 3)	python src/person3_run_chains.py	about 2 min	results/person3/*_chain_*.csv
7. Diagnostics (Person 3)	python src/person3_diagnostics.py	seconds	results/person3/ tables, figures/person3/
8. Risk cross-check (Person 3)	python src/person3_risk_comparison.py	seconds	results/risk_analysis/person3_*.csv

Notes:

Step 3 must run before step 4: the residual and tail checks in eda.py read results/mcmc/lambda_0.10/chain_1.csv.
eda.py calls plt.show(). When running without a display, use MPLBACKEND=Agg python src/eda.py.
RUN_MCMC_FAST=1 python src/run_mcmc.py runs a short debug pass (baseline only) and writes to results/mcmc_debug/, which is git-ignored.
All sampling uses fixed seeds, so re-running reproduces the committed chains up to floating-point rounding.
Data

data/GLD.csv holds daily adjusted closing prices from Yahoo Finance (yfinance, auto_adjust=True). data/GLD_returns.csv holds the log returns log(P_t / P_{t-1}) in decimal units.
