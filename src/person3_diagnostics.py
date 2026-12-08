from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent

RESULTS = PROJECT_DIR / "results" / "person3"
FIGURES = PROJECT_DIR / "figures" / "person3"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

PARAMS = ["mu", "sigma", "nu"]
CONFIGS = {
    "lambda_0.05": [RESULTS / f"lambda_0.05_chain_{i}.csv" for i in range(1,5)],
    "lambda_0.10": [RESULTS / f"lambda_0.10_chain_{i}.csv" for i in range(1,5)],
    "lambda_0.20": [RESULTS / f"lambda_0.20_chain_{i}.csv" for i in range(1,5)],
    "tighter_mu_sigma": [RESULTS / f"tighter_prior_chain_{i}.csv" for i in range(1,5)],
}

def split_rhat(chains):
    m, n = chains.shape
    half = n // 2
    split = np.concatenate(
        [chains[:, :half], chains[:, -half:]], axis=0
    )
    n2 = split.shape[1]
    W = split.var(axis=1, ddof=1).mean()
    B = n2 * split.mean(axis=1).var(ddof=1)
    var_hat = ((n2-1)/n2)*W + B/n2
    return float(np.sqrt(var_hat/W))

def ess_geyer(chains):
    m, n = chains.shape
    rhos = []

    for x in chains:
        x = x - x.mean()
        f = np.fft.rfft(x, n=2*n)
        acov = np.fft.irfft(f*np.conjugate(f))[:n] / np.arange(n,0,-1)
        rhos.append(acov/acov[0])

    rho = np.mean(np.stack(rhos), axis=0)
    total = 0.0

    for k in range(1, len(rho)-1, 2):
        pair = rho[k] + rho[k+1]
        if pair <= 0:
            break
        total += pair

    tau = max(1.0, 1.0 + 2.0*total)
    return float(min(m*n, m*n/tau))

def acf(x, max_lag=50):
    x = np.asarray(x, float)
    x -= x.mean()
    denom = np.dot(x,x)
    return np.array([1.0] + [np.dot(x[:-k],x[k:])/denom
                             for k in range(1,max_lag+1)])

summary_rows, diagnostic_rows = [], []
loaded = {}
for config, files in CONFIGS.items():
    for f in files:
        if not f.exists():
            raise FileNotFoundError(
                f"Missing chain file: {f}\n"
                "Run person3_run_chains.py first."
            )
    
        df = pd.read_csv(f)
    
        missing = [p for p in PARAMS if p not in df.columns]
        if missing:
            raise ValueError(f"{f} is missing columns: {missing}")
    
    chains = np.stack([
        pd.read_csv(f)[PARAMS].to_numpy(dtype=float)
        for f in files
    ])
    loaded[config] = chains
    for j, p in enumerate(PARAMS):
        vals = chains[:,:,j].ravel()
        lo, hi = np.quantile(vals, [0.025, 0.975])
        summary_rows.append({
            "configuration": config, "parameter": p,
            "mean": vals.mean(), "median": np.median(vals),
            "sd": vals.std(ddof=1), "ci95_lower": lo, "ci95_upper": hi
        })
        diagnostic_rows.append({
            "configuration": config, "parameter": p,
            "split_Rhat": split_rhat(chains[:,:,j]),
            "ESS_autocorr": ess_geyer(chains[:,:,j]),
            "total_draws": vals.size
        })

pd.DataFrame(summary_rows).to_csv(RESULTS/"person3_posterior_summary_rebuilt.csv", index=False)
pd.DataFrame(diagnostic_rows).to_csv(RESULTS/"person3_diagnostics_rebuilt.csv", index=False)

base = loaded["lambda_0.10"]
for j, p in enumerate(PARAMS):
    fig, ax = plt.subplots(figsize=(11,4))
    for c in range(4):
        ax.plot(base[c,:,j], linewidth=.45, label=f"Chain {c+1}")
    ax.set(title=f"Baseline trace: {p}", xlabel="Retained iteration", ylabel=p)
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES/f"trace_{p}_lambda_0.10_rebuilt.png", dpi=180)
    plt.close(fig)

    acfs = np.stack([acf(base[c,:,j].copy(), 50) for c in range(4)])
    mean_acf = acfs.mean(axis=0)
    band = 1.96/np.sqrt(base.shape[1])
    fig, ax = plt.subplots(figsize=(10,4))
    ax.bar(np.arange(51), mean_acf, width=.65)
    ax.axhline(band, color="gray", linestyle="--")
    ax.axhline(-band, color="gray", linestyle="--")
    ax.axhline(0, color="black", linewidth=.8)
    ax.set(title=f"Baseline ACF: {p}", xlabel="Lag", ylabel="Autocorrelation")
    fig.tight_layout()
    fig.savefig(FIGURES/f"acf_{p}_lambda_0.10_rebuilt.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9,4.5))
    for config, chains in loaded.items():
        vals = chains[:,:,j].ravel()
        ax.hist(vals, bins=70, density=True, histtype="step",
                linewidth=1.5, label=config)
    ax.set(title=f"Posterior sensitivity: {p}", xlabel=p, ylabel="Density")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES/f"posterior_{p}_sensitivity_rebuilt.png", dpi=180)
    plt.close(fig)
baseline = loaded["lambda_0.10"]

posterior_samples = pd.DataFrame({
    "chain": np.repeat(
        np.arange(1, baseline.shape[0] + 1),
        baseline.shape[1]
    ),
    "mu": baseline[:, :, 0].reshape(-1),
    "sigma": baseline[:, :, 1].reshape(-1),
    "nu": baseline[:, :, 2].reshape(-1)
})

posterior_samples.to_csv(
    RESULTS / "person3_baseline_posterior_samples.csv",
    index=False
)
print("Rebuilt Person 3 posterior and diagnostic summaries.")
print("\nDiagnostic method:")
print("- R-hat: classical split-Rhat")
print("- ESS: custom autocorrelation-based Geyer approximation")
print("- These are not rank-normalized R-hat or ArviZ bulk/tail ESS.")

