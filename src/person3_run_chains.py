from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import norm, halfnorm, expon

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "GLD_returns.csv"

DATA = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
#Validation check
if "Log_Return" not in DATA.columns:
    raise ValueError("GLD_returns.csv must contain a 'Log_Return' column.")

Y = DATA["Log_Return"].dropna().to_numpy(dtype=float)

if len(Y) == 0 or not np.isfinite(Y).all():
    raise ValueError("Log_Return contains no usable data or non-finite values.")

N = len(Y)

RESULTS = PROJECT_DIR / "results" / "person3"
FIGURES = PROJECT_DIR / "figures" / "person3"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

N_ITER, BURN = 15000, 3000
PARAMS = ["mu", "sigma", "nu"]
LAMBDAS = [0.05, 0.10, 0.20]
SAMPLE_MEAN, SAMPLE_SD = Y.mean(), Y.std(ddof=1)
INITS = [
    [SAMPLE_MEAN, SAMPLE_SD, 4.0],
    [SAMPLE_MEAN + 0.002, SAMPLE_SD*1.3, 8.0],
    [SAMPLE_MEAN - 0.002, SAMPLE_SD*0.8, 15.0],
    [0.0, SAMPLE_SD*1.6, 5.5],
]

def log_posterior(mu, sigma, nu, lam, mu_sd, sigma_scale):
    if sigma <= 0 or nu <= 2:
        return -np.inf
    z = (Y-mu)/sigma
    loglik = (
        N*(gammaln((nu+1)/2)-gammaln(nu/2)
           -0.5*np.log(nu*np.pi)-np.log(sigma))
        -((nu+1)/2)*np.log1p(z*z/nu).sum()
    )
    return (loglik + norm.logpdf(mu, loc=0, scale=mu_sd)
            + halfnorm.logpdf(sigma, loc=0, scale=sigma_scale)
            + expon.logpdf(nu, loc=2, scale=1/lam))

def run_chain(lam, seed, init, mu_sd=10.0, sigma_scale=10.0):
    rng = np.random.default_rng(seed)
    mu, sigma, nu = map(float, init)
    steps = np.array([0.005, 0.3, 0.3], dtype=float)
    draws = np.empty((N_ITER-BURN, 3))
    window_accepts = np.zeros(3)
    total_accepts = np.zeros(3)
    retained_accepts = np.zeros(3)
    current_lp = log_posterior(mu,sigma,nu,lam,mu_sd,sigma_scale)
    retained = 0

    for it in range(N_ITER):
        # mu: symmetric random walk
        proposal = mu + rng.normal(0, steps[0])
        proposed_lp = log_posterior(proposal,sigma,nu,lam,mu_sd,sigma_scale)
        if np.log(rng.random()) < proposed_lp-current_lp:
            mu, current_lp = proposal, proposed_lp
            window_accepts[0] += 1
            if it >= BURN:
                retained_accepts[0] += 1

        # sigma: log random walk with Jacobian
        proposal = sigma*np.exp(rng.normal(0,steps[1]))
        proposed_lp = log_posterior(mu,proposal,nu,lam,mu_sd,sigma_scale)
        if np.log(rng.random()) < proposed_lp-current_lp+np.log(proposal/sigma):
            sigma, current_lp = proposal, proposed_lp
            window_accepts[1] += 1
            if it >= BURN:
                retained_accepts[1] += 1

        # nu: shifted-log random walk with Jacobian
        proposal = 2+(nu-2)*np.exp(rng.normal(0,steps[2]))
        proposed_lp = log_posterior(mu,sigma,proposal,lam,mu_sd,sigma_scale)
        if np.log(rng.random()) < proposed_lp-current_lp+np.log((proposal-2)/(nu-2)):
            nu, current_lp = proposal, proposed_lp
            window_accepts[2] += 1
            if it >= BURN:
                retained_accepts[2] += 1

        if it >= BURN:
            draws[retained] = [mu,sigma,nu]
            retained += 1

        # Adapt proposal scales during burn-in only.
        if it < BURN and (it+1) % 50 == 0:
            rates = window_accepts/50
            steps *= np.where(rates>0.44,np.exp(0.1),np.exp(-0.1))
            window_accepts[:] = 0

    acceptance = retained_accepts / (N_ITER - BURN)
    return draws, acceptance

def main():
    acceptance_rows = []

    # Three sensitivity configurations for the shifted-exponential nu prior.
    for li, lam in enumerate(LAMBDAS):
        for ci, init in enumerate(INITS, 1):
            chain, acceptance = run_chain(
                lam,
                seed=2000 + li*100 + ci,
                init=init
            )

            pd.DataFrame(chain, columns=PARAMS).to_csv(
                RESULTS / f"lambda_{lam:.2f}_chain_{ci}.csv",
                index=False
            )

            for parameter, rate in zip(PARAMS, acceptance):
                acceptance_rows.append({
                    "configuration": f"lambda_{lam:.2f}",
                    "chain": ci,
                    "parameter": parameter,
                    "acceptance_rate": rate
                })

            print(f"Saved lambda={lam:.2f}, chain={ci}")

    # Alternative, more concentrated priors for mu and sigma.
    for ci, init in enumerate(INITS, 1):
        chain, acceptance = run_chain(
            0.10,
            seed=9000 + ci,
            init=init,
            mu_sd=0.02,
            sigma_scale=0.03
        )

        pd.DataFrame(chain, columns=PARAMS).to_csv(
            RESULTS / f"tighter_prior_chain_{ci}.csv",
            index=False
        )

        for parameter, rate in zip(PARAMS, acceptance):
            acceptance_rows.append({
                "configuration": "tighter_mu_sigma",
                "chain": ci,
                "parameter": parameter,
                "acceptance_rate": rate
            })

        print(f"Saved tighter-prior chain={ci}")

    pd.DataFrame(acceptance_rows).to_csv(
        RESULTS / "person3_acceptance_rates.csv",
        index=False
    )

    print("Saved acceptance rates.")


if __name__ == "__main__":
    main()
