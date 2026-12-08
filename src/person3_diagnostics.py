
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Project paths and settings
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

MCMC_DIR = PROJECT_DIR / "results" / "mcmc"
RESULTS = PROJECT_DIR / "results" / "person3"
FIGURES = PROJECT_DIR / "figures" / "person3"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

PARAMS = ["mu", "sigma", "nu"]

CONFIGS = {
    "lambda_0.05": MCMC_DIR / "lambda_0.05" / "chain_1.csv",
    "lambda_0.10": MCMC_DIR / "lambda_0.10" / "chain_1.csv",
    "lambda_0.20": MCMC_DIR / "lambda_0.20" / "chain_1.csv",
}


# --------------------------------------------------
# 2. Load and validate posterior samples
# --------------------------------------------------

loaded = {}

for config, file_path in CONFIGS.items():

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing file: {file_path}\n"
            "Check that Person 2's MCMC code has been run."
        )

    df = pd.read_csv(file_path)

    missing = [p for p in PARAMS if p not in df.columns]

    if missing:
        raise ValueError(
            f"{file_path} is missing columns: {missing}"
        )

    samples = df[PARAMS].to_numpy(dtype=float)

    if len(samples) < 4:
        raise ValueError(f"Not enough samples in {file_path}")

    if not np.isfinite(samples).all():
        raise ValueError(f"Non-finite values found in {file_path}")

    loaded[config] = samples

    print(f"Loaded {config}: {len(samples)} retained draws")


# --------------------------------------------------
# 3. Posterior summaries
# --------------------------------------------------

summary_rows = []

for config, samples in loaded.items():

    for j, parameter in enumerate(PARAMS):

        values = samples[:, j]

        lower, upper = np.quantile(values, [0.025, 0.975])

        summary_rows.append({
            "configuration": config,
            "parameter": parameter,
            "mean": np.mean(values),
            "median": np.median(values),
            "sd": np.std(values, ddof=1),
            "ci95_lower": lower,
            "ci95_upper": upper,
            "total_draws": len(values)
        })

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    RESULTS / "person3_posterior_summary.csv",
    index=False
)


# --------------------------------------------------
# 4. Autocorrelation function
# --------------------------------------------------

def calculate_acf(values, max_lag=50):

    values = np.asarray(values, dtype=float)

    if len(values) <= max_lag:
        max_lag = len(values) - 1

    values = values - values.mean()
    denominator = np.dot(values, values)

    if denominator == 0:
        return np.ones(max_lag + 1)

    return np.array(
        [1.0] + [
            np.dot(values[:-lag], values[lag:]) / denominator
            for lag in range(1, max_lag + 1)
        ]
    )


# --------------------------------------------------
# 5. Approximate Effective Sample Size
# --------------------------------------------------

def calculate_ess(values):

    values = np.asarray(values, dtype=float)
    n = len(values)

    if n < 4:
        return float(n)

    values = values - values.mean()

    fft_values = np.fft.rfft(values, n=2 * n)

    autocovariance = np.fft.irfft(
        fft_values * np.conjugate(fft_values)
    )[:n]

    autocovariance /= np.arange(n, 0, -1)

    if autocovariance[0] <= 0:
        return float(n)

    rho = autocovariance / autocovariance[0]

    total = 0.0

    # Initial positive sequence approximation:
    # sum adjacent pairs of autocorrelations until
    # the first non-positive pair.
    for lag in range(0, n - 1, 2):

        pair_sum = rho[lag] + rho[lag + 1]

        if pair_sum <= 0:
            break

        total += pair_sum

    integrated_autocorrelation = max(
        1.0,
        -1.0 + 2.0 * total
    )

    return float(
        min(n, n / integrated_autocorrelation)
    )


# --------------------------------------------------
# 5B. Four-segment variance-based stability diagnostic
# --------------------------------------------------

def calculate_four_segment_variance_ratio(values, n_segments=4):

    values = np.asarray(values, dtype=float)

    n_total = len(values)
    segment_length = n_total // n_segments

    if segment_length < 2:
        return np.nan

    # Keep equal-length consecutive segments
    usable_length = segment_length * n_segments
    values = values[:usable_length]

    segments = values.reshape(n_segments, segment_length)

    # Calculate segment means and variances
    segment_means = np.mean(segments, axis=1)
    segment_variances = np.var(segments, axis=1, ddof=1)

    # Within-segment variance
    W = np.mean(segment_variances)

    if W <= 0:
        return np.nan

    # Between-segment variance
    B = segment_length * np.var(segment_means, ddof=1)

    # Estimated variance
    var_hat = (
        ((segment_length - 1) / segment_length) * W
        + B / segment_length
    )

    return float(np.sqrt(var_hat / W))

# --------------------------------------------------
# 6. Baseline-chain diagnostics and MCSE
# --------------------------------------------------

baseline = loaded["lambda_0.10"]

diagnostic_rows = []

for j, parameter in enumerate(PARAMS):

    values = baseline[:, j]

    ess = calculate_ess(values)
    posterior_sd = np.std(values, ddof=1)

    # Approximate MCSE of the posterior mean
    mcse = posterior_sd / np.sqrt(ess)

    # Supplementary four-segment stability diagnostic
    four_segment_ratio = calculate_four_segment_variance_ratio(
        values,
        n_segments=4
    )

    diagnostic_rows.append({
        "configuration": "lambda_0.10",
        "parameter": parameter,
        "ESS_autocorr": ess,
        "ESS_fraction": ess / len(values),
        "posterior_sd": posterior_sd,
        "MCSE_mean": mcse,
        "four_segment_variance_ratio": four_segment_ratio,
        "total_draws": len(values)
    })

diagnostics_df = pd.DataFrame(diagnostic_rows)

diagnostics_df.to_csv(
    RESULTS / "person3_diagnostics.csv",
    index=False
)


# --------------------------------------------------
# 7. First-half vs second-half chain stability
# --------------------------------------------------

stability_rows = []

for j, parameter in enumerate(PARAMS):

    values = baseline[:, j]
    midpoint = len(values) // 2

    first_half = values[:midpoint]
    second_half = values[midpoint:]

    stability_rows.append({
        "parameter": parameter,
        "first_half_mean": np.mean(first_half),
        "second_half_mean": np.mean(second_half),
        "first_half_sd": np.std(first_half, ddof=1),
        "second_half_sd": np.std(second_half, ddof=1),
        "mean_difference": (
            np.mean(second_half) - np.mean(first_half)
        ),
        "first_half_draws": len(first_half),
        "second_half_draws": len(second_half)
    })

stability_df = pd.DataFrame(stability_rows)

stability_df.to_csv(
    RESULTS / "person3_chain_stability.csv",
    index=False
)


# --------------------------------------------------
# 8. Posterior parameter correlations
# --------------------------------------------------

correlation_df = pd.DataFrame(
    np.corrcoef(baseline.T),
    index=PARAMS,
    columns=PARAMS
)

correlation_df.to_csv(
    RESULTS / "person3_posterior_correlation.csv"
)


# --------------------------------------------------
# 9. Baseline trace plots
# --------------------------------------------------

for j, parameter in enumerate(PARAMS):

    values = baseline[:, j]

    fig, ax = plt.subplots(figsize=(11, 4))

    ax.plot(values, linewidth=0.5)

    ax.set_title(f"Baseline Trace Plot: {parameter}")
    ax.set_xlabel("Retained iteration")
    ax.set_ylabel(parameter)

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"trace_{parameter}_lambda_0.10.png",
        dpi=180
    )

    plt.close(fig)


# --------------------------------------------------
# 10. Baseline autocorrelation plots
# --------------------------------------------------

for j, parameter in enumerate(PARAMS):

    values = baseline[:, j]

    acf_values = calculate_acf(values, max_lag=50)

    confidence_band = 1.96 / np.sqrt(len(values))

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.bar(
        np.arange(len(acf_values)),
        acf_values,
        width=0.65
    )

    ax.axhline(
        confidence_band,
        color="gray",
        linestyle="--"
    )

    ax.axhline(
        -confidence_band,
        color="gray",
        linestyle="--"
    )

    ax.axhline(0, color="black", linewidth=0.8)

    ax.set_title(f"Baseline ACF: {parameter}")
    ax.set_xlabel("Lag")
    ax.set_ylabel("Autocorrelation")

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"acf_{parameter}_lambda_0.10.png",
        dpi=180
    )

    plt.close(fig)


# --------------------------------------------------
# 11. Prior sensitivity posterior plots
# --------------------------------------------------

for j, parameter in enumerate(PARAMS):

    fig, ax = plt.subplots(figsize=(9, 4.5))

    for config, samples in loaded.items():

        values = samples[:, j]

        ax.hist(
            values,
            bins=70,
            density=True,
            histtype="step",
            linewidth=1.5,
            label=config
        )

    ax.set_title(f"Posterior Sensitivity: {parameter}")
    ax.set_xlabel(parameter)
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"posterior_{parameter}_sensitivity.png",
        dpi=180
    )

    plt.close(fig)


# --------------------------------------------------
# 12. Export baseline posterior samples
# --------------------------------------------------

posterior_samples = pd.DataFrame({
    "mu": baseline[:, 0],
    "sigma": baseline[:, 1],
    "nu": baseline[:, 2]
})

posterior_samples.to_csv(
    RESULTS / "person3_baseline_posterior_samples.csv",
    index=False
)


# --------------------------------------------------
# 13. Final output
# --------------------------------------------------

print("\nPosterior summaries:")
print(summary_df.to_string(index=False))

print("\nBaseline diagnostics:")
print(diagnostics_df.to_string(index=False))

print("\nChain stability:")
print(stability_df.to_string(index=False))

print("\nPosterior parameter correlations:")
print(correlation_df)

print("\nPerson 3 analysis completed successfully.")

print("\nImportant methodological notes:")
print("- One chain is used for each prior configuration.")
print("- ESS is an autocorrelation-based approximation.")
print("- MCSE is calculated using the approximate ESS.")
print("- ACF confidence bands are approximate reference bounds.")
print("- Half-chain comparisons are descriptive stability checks.")
print("- A four-segment variance-based diagnostic is reported as a supplementary stability check.")
print("- The diagnostic compares between-segment and within-segment variability.")
print("- The four segments come from one consecutive MCMC chain and are not independent chains.")
print("- This diagnostic is not conventional multi-chain split-Rhat and does not establish convergence.")
