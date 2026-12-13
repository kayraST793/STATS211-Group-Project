"""
Person 4 (Audrey Ngoc Tran): Value at Risk (VaR) and Expected Shortfall (ES).

Calculates posterior distributions of VaR and ES from the existing
Bayesian Student-t MCMC samples.

The input CSVs already contain retained, post-burn-in, thinned draws.
No additional burn-in filtering or MCMC rerunning is performed.

Convention:
    VaR and ES are reported as positive losses.
    Returns are modeled using Student-t(mu, sigma, nu).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy.stats import t


# Project paths and configuration

PROJECT_DIR = Path(__file__).resolve().parent.parent

MCMC_DIR = PROJECT_DIR / "results" / "mcmc"
OUTPUT_DIR = PROJECT_DIR / "results" / "risk_analysis"
FIGURES_DIR = PROJECT_DIR / "figures" / "risk_analysis"

CONFIDENCE_LEVELS = [0.95, 0.99]
CREDIBLE_LEVEL = 0.95

REQUIRED_COLUMNS = ["mu", "sigma", "nu"]


# Calculate VaR and ES for posterior parameter draws

def calculate_var_es(
    mu: np.ndarray,
    sigma: np.ndarray,
    nu: np.ndarray,
    confidence: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate positive-loss VaR and ES for each posterior draw.

    Parameters
    mu : array
        Student-t location parameter.
    sigma : array
        Student-t scale parameter.
    nu : array
        Student-t degrees of freedom.
    confidence : float
        Confidence level, e.g. 0.95 or 0.99.

    Returns
    var : array
        Posterior draws of positive-loss VaR.
    es : array
        Posterior draws of positive-loss ES.
    """

    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1.")

    if np.any(sigma <= 0):
        raise ValueError("All sigma values must be positive.")

    if np.any(nu <= 2):
        raise ValueError("All nu values must be greater than 2.")

    alpha = 1.0 - confidence

    # Lower-tail Student-t quantile for each posterior draw.
    quantile = t.ppf(alpha, df=nu)

    # Student-t density evaluated at the lower-tail quantile.
    density = t.pdf(quantile, df=nu)

    # VaR expressed as a positive loss.
    var = -(mu + sigma * quantile)

    # Expected Shortfall expressed as a positive conditional loss.
    es = (
        -mu
        + sigma
        * ((nu + quantile**2) / (nu - 1))
        * (density / alpha)
    )

    return var, es


# Load existing MCMC posterior samples

def load_posterior_samples() -> dict[str, pd.DataFrame]:
    """
    Load retained posterior draws from all lambda configurations.
    """

    if not MCMC_DIR.exists():
        raise FileNotFoundError(
            f"MCMC directory not found: {MCMC_DIR}"
        )

    configurations = {}

    for folder in sorted(MCMC_DIR.glob("lambda_*")):

        if not folder.is_dir():
            continue

        lambda_label = folder.name
        chain_files = sorted(folder.glob("chain_*.csv"))

        if not chain_files:
            continue

        frames = []

        for chain_file in chain_files:

            df = pd.read_csv(chain_file)

            missing = set(REQUIRED_COLUMNS) - set(df.columns)

            if missing:
                raise ValueError(
                    f"{chain_file} is missing columns: {missing}"
                )

            df = df[REQUIRED_COLUMNS].copy()

            if not np.isfinite(df.to_numpy()).all():
                raise ValueError(
                    f"Non-finite posterior values in {chain_file}"
                )

            df["chain"] = chain_file.stem
            df["draw"] = np.arange(1, len(df) + 1)

            frames.append(df)

        combined = pd.concat(frames, ignore_index=True)

        if (combined["sigma"] <= 0).any():
            raise ValueError(
                f"Non-positive sigma in {lambda_label}"
            )

        if (combined["nu"] <= 2).any():
            raise ValueError(
                f"Degrees of freedom <= 2 in {lambda_label}"
            )

        configurations[lambda_label] = combined

        print(
            f"Loaded {lambda_label}: "
            f"{len(combined):,} posterior draws "
            f"from {len(chain_files)} chain(s)"
        )

    if not configurations:
        raise FileNotFoundError(
            "No lambda_*/chain_*.csv files were found."
        )

    return configurations


# Calculate posterior distributions of VaR and ES

def calculate_all_risk_measures(
    configurations: dict[str, pd.DataFrame]
) -> pd.DataFrame:

    results = []

    for lambda_label, samples in configurations.items():

        mu = samples["mu"].to_numpy()
        sigma = samples["sigma"].to_numpy()
        nu = samples["nu"].to_numpy()

        for confidence in CONFIDENCE_LEVELS:

            var, es = calculate_var_es(
                mu, sigma, nu, confidence
            )

            result = pd.DataFrame({
                "lambda": lambda_label,
                "chain": samples["chain"].to_numpy(),
                "draw": samples["draw"].to_numpy(),
                "confidence": confidence,
                "tail_probability": 1 - confidence,
                "VaR": var,
                "ES": es,
                "VaR_percent": var * 100,
                "ES_percent": es * 100,
            })

            results.append(result)

    return pd.concat(results, ignore_index=True)


# Summarize posterior uncertainty

def summarize_risk(
    posterior_risk: pd.DataFrame
) -> pd.DataFrame:
    """
    Calculate posterior means, medians, standard deviations,
    and equal-tailed 95% credible intervals.
    """

    rows = []

    for (lambda_label, confidence), group in (
        posterior_risk.groupby(["lambda", "confidence"])
    ):

        row = {
            "lambda": lambda_label,
            "confidence": confidence,
            "posterior_draws": len(group),
        }

        for measure in ["VaR_percent", "ES_percent"]:

            values = group[measure].to_numpy()

            row[f"{measure}_mean"] = np.mean(values)
            row[f"{measure}_median"] = np.median(values)
            row[f"{measure}_sd"] = np.std(values, ddof=1)

            lower, upper = np.quantile(
                values,
                [
                    (1 - CREDIBLE_LEVEL) / 2,
                    1 - (1 - CREDIBLE_LEVEL) / 2,
                ],
            )

            row[f"{measure}_ci_lower"] = lower
            row[f"{measure}_ci_upper"] = upper

        rows.append(row)

    return pd.DataFrame(rows)


# Plot posterior distributions

def plot_posterior_distributions(
    posterior_risk: pd.DataFrame
) -> None:

    fig, axes = plt.subplots(
        2, 2, figsize=(13, 9)
    )

    measures = [
        ("VaR_percent", "VaR"),
        ("ES_percent", "Expected Shortfall"),
    ]

    for row, (column, label) in enumerate(measures):

        for col, confidence in enumerate(CONFIDENCE_LEVELS):

            ax = axes[row, col]

            subset = posterior_risk[
                posterior_risk["confidence"] == confidence
            ]

            for lambda_label, group in subset.groupby("lambda"):

                ax.hist(
                    group[column],
                    bins=45,
                    density=True,
                    histtype="step",
                    linewidth=1.5,
                    label=lambda_label,
                )

            ax.set_title(
                f"{label} — {confidence:.0%} Confidence"
            )

            ax.set_xlabel("Daily loss (%)")
            ax.set_ylabel("Posterior density")
            ax.legend()

    fig.suptitle(
        "Posterior Distributions of Financial Risk Measures"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "var_es_distributions.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


# Plot risk estimates and credible intervals

def plot_risk_summary(summary: pd.DataFrame) -> None:

    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5)
    )

    measures = [
        ("VaR_percent", "VaR"),
        ("ES_percent", "Expected Shortfall"),
    ]

    lambda_labels = sorted(summary["lambda"].unique())

    for ax, (column, title) in zip(axes, measures):

        for confidence in CONFIDENCE_LEVELS:

            subset = (
                summary[
                    summary["confidence"] == confidence
                ]
                .set_index("lambda")
                .loc[lambda_labels]
            )

            mean = subset[f"{column}_mean"].to_numpy()
            lower = subset[f"{column}_ci_lower"].to_numpy()
            upper = subset[f"{column}_ci_upper"].to_numpy()

            x = np.arange(len(lambda_labels))

            offset = -0.08 if confidence == 0.95 else 0.08

            ax.errorbar(
                x + offset,
                mean,
                yerr=[
                    mean - lower,
                    upper - mean,
                ],
                fmt="o",
                capsize=5,
                label=f"{confidence:.0%} confidence",
            )

        ax.set_xticks(np.arange(len(lambda_labels)))
        ax.set_xticklabels(lambda_labels)
        ax.set_title(title)
        ax.set_xlabel("Prior sensitivity configuration")
        ax.set_ylabel("Daily loss (%)")
        ax.legend()

    fig.suptitle(
        "VaR and ES Posterior Means with 95% Credible Intervals"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "risk_comparison.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

#---------------------------------------------------------------------------------------------------------
# NEW: Posterior distributions for baseline model

def plot_baseline_distributions(posterior_risk):

    baseline = posterior_risk[
        posterior_risk["lambda"].str.replace(
            "lambda_", "", regex=False
        ).astype(float).eq(0.10)
    ]

    if baseline.empty:
        raise ValueError("Baseline lambda = 0.10 not found.")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    measures = [
        ("VaR_percent", "Value at Risk", "steelblue"),
        ("ES_percent", "Expected Shortfall", "indianred"),
    ]

    for row, (column, label, color) in enumerate(measures):

        for col, confidence in enumerate(CONFIDENCE_LEVELS):

            ax = axes[row, col]

            values = baseline.loc[
                baseline["confidence"] == confidence,
                column
            ].to_numpy()

            mean = np.mean(values)
            lower, upper = np.quantile(values, [0.025, 0.975])

            ax.hist(
                values,
                bins=45,
                density=True,
                color=color,
                alpha=0.65,
                edgecolor="white",
            )

            ax.axvspan(
                lower, upper,
                color=color,
                alpha=0.15,
                label="95% credible interval",
            )

            ax.axvline(
                mean,
                color="black",
                linewidth=2,
                label=f"Mean: {mean:.2f}%",
            )

            ax.axvline(
                lower,
                color=color,
                linestyle="--",
                linewidth=1.5,
            )

            ax.axvline(
                upper,
                color=color,
                linestyle="--",
                linewidth=1.5,
            )

            ax.set_title(f"{confidence:.0%} {label}")
            ax.set_xlabel("Daily loss (%)")
            ax.set_ylabel("Posterior density")
            ax.legend()
            ax.grid(alpha=0.15)

    fig.suptitle(
        "Posterior Distributions of Financial Risk Measures",
        fontsize=16,
        fontweight="bold",
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "var_es_distributions_baseline.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# NEW: Posterior means and credible intervals for baseline model

def plot_baseline_risk_summary(summary):

    baseline = summary[
        summary["lambda"].str.replace(
            "lambda_", "", regex=False
        ).astype(float).eq(0.10)
    ].sort_values("confidence")

    if baseline.empty:
        raise ValueError("Baseline lambda = 0.10 not found.")

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5), sharey=True
    )

    measures = [
        ("VaR_percent", "Value at Risk", "steelblue"),
        ("ES_percent", "Expected Shortfall", "indianred"),
    ]

    for ax, (column, title, color) in zip(axes, measures):

        mean = baseline[f"{column}_mean"].to_numpy()
        lower = baseline[f"{column}_ci_lower"].to_numpy()
        upper = baseline[f"{column}_ci_upper"].to_numpy()

        x = np.arange(len(baseline))

        ax.vlines(
            x, lower, upper,
            color=color,
            linewidth=2,
        )

        ax.scatter(
            x, mean,
            color=color,
            s=65,
            zorder=3,
            label="Posterior mean",
        )

        ax.hlines(
            lower, x - 0.06, x + 0.06,
            color=color,
            linewidth=2,
        )

        ax.hlines(
            upper, x - 0.06, x + 0.06,
            color=color,
            linewidth=2,
        )

        for i, value in enumerate(mean):

            ax.annotate(
                f"{value:.2f}%",
                (x[i], value),
                xytext=(12, 0),
                textcoords="offset points",
                va="center",
                fontsize=11,
                fontweight="bold",
            )

        ax.set_xticks(x)

        ax.set_xticklabels([
            f"{c:.0%}"
            for c in baseline["confidence"]
        ])

        ax.set_xlim(-0.5, len(x) - 0.5)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("Confidence level")
        ax.set_ylabel("Daily loss (%)")
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "VaR and ES Posterior Means with 95% Credible Intervals",
        fontsize=15,
        fontweight="bold",
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "risk_comparison_baseline.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)
#---------------------------------------------------------------------------------------------

# Main execution

def main() -> None:

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("\nPERSON 4: VaR AND ES ANALYSIS")
    print("=" * 55)

    # Load existing posterior samples.
    configurations = load_posterior_samples()

    # Calculate VaR and ES for every posterior draw.
    posterior_risk = calculate_all_risk_measures(
        configurations
    )

    # Summarize posterior uncertainty.
    summary = summarize_risk(posterior_risk)

    # Save detailed posterior risk draws.
    posterior_path = (
        OUTPUT_DIR / "posterior_var_es.csv"
    )

    posterior_risk.to_csv(
        posterior_path,
        index=False,
    )

    # Save risk summary.
    summary_path = (
        OUTPUT_DIR / "risk_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    # Generate figures.
    plot_posterior_distributions(posterior_risk)
    plot_risk_summary(summary)

    # NEW: Generate additional baseline figures.
    plot_baseline_distributions(posterior_risk)
    plot_baseline_risk_summary(summary)

    print("\nRISK SUMMARY")
    print("=" * 75)

    display_columns = [
        "lambda",
        "confidence",
        "VaR_percent_mean",
        "VaR_percent_ci_lower",
        "VaR_percent_ci_upper",
        "ES_percent_mean",
        "ES_percent_ci_lower",
        "ES_percent_ci_upper",
    ]

    print(
        summary[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nFile created")
    print(f"Posterior draws: {posterior_path}")
    print(f"Risk summary: {summary_path}")
    print(f"Figures: {FIGURES_DIR}")

    print("\nAnalysis completed successfully")


if __name__ == "__main__":
    main()