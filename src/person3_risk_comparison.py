
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


PROJECT_DIR = Path(__file__).resolve().parent.parent

PERSON3_DIR = PROJECT_DIR / "results" / "person3"
RISK_DIR = PROJECT_DIR / "results" / "risk_analysis"

AUDREY_SUMMARY = RISK_DIR / "risk_summary.csv"

CONFIGS = ["lambda_0.05", "lambda_0.10", "lambda_0.20"]
PARAMS = ["mu", "sigma", "nu"]
CONFIDENCE_LEVELS = [0.95, 0.99]
N_CHAINS = 4

REQUIRED_COLUMNS = ["mu", "sigma", "nu"]


def calculate_var_es(mu, sigma, nu, confidence):
    """Use the same positive-loss VaR and ES formulas as Person 4."""

    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1.")

    if np.any(sigma <= 0):
        raise ValueError("All sigma values must be positive.")

    if np.any(nu <= 2):
        raise ValueError("All nu values must be greater than 2.")

    alpha = 1.0 - confidence

    quantile = t.ppf(alpha, df=nu)
    density = t.pdf(quantile, df=nu)

    var = -(mu + sigma * quantile)

    es = (
        -mu
        + sigma
        * ((nu + quantile**2) / (nu - 1))
        * (density / alpha)
    )

    return var, es


def load_person3_samples():
    """Load and pool the four retained chains for each lambda."""

    configurations = {}

    for config in CONFIGS:
        frames = []

        for chain_number in range(1, N_CHAINS + 1):
            path = (
                PERSON3_DIR
                / f"{config}_chain_{chain_number}.csv"
            )

            if not path.exists():
                raise FileNotFoundError(
                    f"Missing chain file: {path}"
                )

            df = pd.read_csv(path)

            missing = set(REQUIRED_COLUMNS) - set(df.columns)
            if missing:
                raise ValueError(
                    f"{path} is missing columns: {missing}"
                )

            df = df[REQUIRED_COLUMNS].copy()

            if not np.isfinite(df.to_numpy()).all():
                raise ValueError(
                    f"Non-finite values found in {path}"
                )

            df["chain"] = chain_number
            df["draw"] = np.arange(1, len(df) + 1)

            frames.append(df)

        combined = pd.concat(frames, ignore_index=True)

        if (combined["sigma"] <= 0).any():
            raise ValueError(
                f"Non-positive sigma values in {config}"
            )

        if (combined["nu"] <= 2).any():
            raise ValueError(
                f"Degrees of freedom <= 2 in {config}"
            )

        configurations[config] = combined

        print(
            f"{config}: loaded {len(combined):,} draws "
            f"from {N_CHAINS} chains"
        )

    return configurations


def summarize_person3_risk(configurations):
    """Calculate posterior risk summaries from Person 3 samples."""

    rows = []

    for config, samples in configurations.items():
        mu = samples["mu"].to_numpy()
        sigma = samples["sigma"].to_numpy()
        nu = samples["nu"].to_numpy()

        for confidence in CONFIDENCE_LEVELS:
            var, es = calculate_var_es(
                mu, sigma, nu, confidence
            )

            var_pct = var * 100
            es_pct = es * 100

            row = {
                "lambda": config,
                "confidence": confidence,
                "posterior_draws": len(samples),
                "VaR_percent_mean": np.mean(var_pct),
                "VaR_percent_median": np.median(var_pct),
                "VaR_percent_sd": np.std(var_pct, ddof=1),
                "VaR_percent_ci_lower": np.quantile(var_pct, 0.025),
                "VaR_percent_ci_upper": np.quantile(var_pct, 0.975),
                "ES_percent_mean": np.mean(es_pct),
                "ES_percent_median": np.median(es_pct),
                "ES_percent_sd": np.std(es_pct, ddof=1),
                "ES_percent_ci_lower": np.quantile(es_pct, 0.025),
                "ES_percent_ci_upper": np.quantile(es_pct, 0.975),
            }

            rows.append(row)

    return pd.DataFrame(rows)


def compare_with_person4(person3_summary):
    """Compare Person 3 risk estimates with Person 4's existing results."""

    if not AUDREY_SUMMARY.exists():
        raise FileNotFoundError(
            f"Person 4 risk summary not found: {AUDREY_SUMMARY}"
        )

    person4 = pd.read_csv(AUDREY_SUMMARY)

    required = {
        "lambda",
        "confidence",
        "VaR_percent_mean",
        "ES_percent_mean",
    }

    missing = required - set(person4.columns)
    if missing:
        raise ValueError(
            f"Person 4 summary is missing columns: {missing}"
        )

    person4 = person4[
        person4["lambda"].isin(CONFIGS)
    ].copy()

    comparison = person3_summary.merge(
        person4,
        on=["lambda", "confidence"],
        suffixes=("_person3", "_person4"),
        validate="one_to_one",
    )

    for measure in ["VaR_percent", "ES_percent"]:
        p3_col = f"{measure}_mean_person3"
        p4_col = f"{measure}_mean_person4"

        comparison[f"{measure}_absolute_difference"] = (
            comparison[p3_col] - comparison[p4_col]
        )

        comparison[f"{measure}_relative_difference_pct"] = (
            comparison[f"{measure}_absolute_difference"]
            / comparison[p4_col].abs()
            * 100
        )

    return comparison


def main():
    RISK_DIR.mkdir(parents=True, exist_ok=True)

    print("\nPERSON 3: ADDITIONAL VaR/ES COMPARISON")
    print("=" * 60)

    configurations = load_person3_samples()

    person3_summary = summarize_person3_risk(configurations)

    comparison = compare_with_person4(person3_summary)

    summary_path = (
        RISK_DIR / "person3_risk_summary.csv"
    )
    comparison_path = (
        RISK_DIR / "person3_vs_person4_risk_comparison.csv"
    )

    person3_summary.to_csv(summary_path, index=False)
    comparison.to_csv(comparison_path, index=False)

    display_columns = [
        "lambda",
        "confidence",
        "VaR_percent_mean_person3",
        "VaR_percent_mean_person4",
        "VaR_percent_absolute_difference",
        "ES_percent_mean_person3",
        "ES_percent_mean_person4",
        "ES_percent_absolute_difference",
    ]

    print("\nCOMPARISON OF POSTERIOR MEAN RISK ESTIMATES")
    print("=" * 100)

    print(
        comparison[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}",
        )
    )

    print("\nOUTPUT FILES")
    print(f"Person 3 risk summary: {summary_path}")
    print(f"Comparison with Person 4: {comparison_path}")

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()
