import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PATH
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_FILE = os.path.join(
    BASE_DIR,
    "research_dataset_final.csv"
)


# ============================================================
# 2. FEATURES
# ============================================================
# These are the 9 telemetry channels in our final dataset.

FEATURES = [
    "channel_45",
    "channel_43",
    "channel_44",
    "channel_21",
    "channel_19",
    "channel_20",
    "channel_33",
    "channel_31",
    "channel_32"
]

TARGET = "anomaly_class"

CHUNK_SIZE = 100_000


# ============================================================
# 3. FUNCTION TO ACCUMULATE CORRELATION STATISTICS
# ============================================================

def accumulate_statistics(
    csv_file,
    features,
    target=None,
    target_value=None,
    chunksize=100_000
):
    """
    Calculates exact Pearson correlation statistics
    without loading the entire CSV into memory.

    If target is None:
        uses all rows.

    If target and target_value are provided:
        uses only rows where target == target_value.
    """

    n_features = len(features)

    # Number of observations
    n = 0

    # Sum of every feature
    sum_x = np.zeros(n_features, dtype=np.float64)

    # Sum of x_i^2
    sum_x2 = np.zeros(n_features, dtype=np.float64)

    # Sum of x_i * x_j
    sum_xy = np.zeros(
        (n_features, n_features),
        dtype=np.float64
    )

    usecols = features.copy()

    if target is not None:
        usecols.append(target)

    print("\nReading:", csv_file)

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            csv_file,
            usecols=usecols,
            chunksize=chunksize
        ),
        start=1
    ):

        # ----------------------------------------------------
        # Select rows if a target condition is requested
        # ----------------------------------------------------

        if target is not None:

            chunk = chunk[
                chunk[target] == target_value
            ]

            if len(chunk) == 0:
                continue

        # ----------------------------------------------------
        # Extract feature values
        # ----------------------------------------------------

        X = chunk[features].to_numpy(
            dtype=np.float64
        )

        current_n = X.shape[0]

        if current_n == 0:
            continue

        # ----------------------------------------------------
        # Accumulate statistics
        # ----------------------------------------------------

        n += current_n

        sum_x += X.sum(axis=0)

        sum_x2 += np.sum(
            X * X,
            axis=0
        )

        sum_xy += X.T @ X

        if chunk_number % 10 == 0:

            if target is None:
                print(
                    f"Processed chunk {chunk_number}"
                )
            else:
                print(
                    f"Processed chunk {chunk_number} "
                    f"for target={target_value}"
                )

    return n, sum_x, sum_x2, sum_xy


# ============================================================
# 4. CONVERT STATISTICS TO CORRELATION MATRIX
# ============================================================

def statistics_to_correlation(
    n,
    sum_x,
    sum_x2,
    sum_xy,
    feature_names
):

    if n < 2:
        raise ValueError(
            "Not enough observations to calculate correlation."
        )

    # --------------------------------------------------------
    # Covariance numerator
    #
    # sum(xy) - sum(x)sum(y)/n
    # --------------------------------------------------------

    covariance_numerator = (
        sum_xy
        - np.outer(sum_x, sum_x) / n
    )

    # --------------------------------------------------------
    # Variance numerator
    # --------------------------------------------------------

    variance_numerator = (
        sum_x2
        - (sum_x ** 2) / n
    )

    # Small numerical errors can produce tiny negative values.
    variance_numerator = np.maximum(
        variance_numerator,
        0
    )

    # --------------------------------------------------------
    # Denominator
    # --------------------------------------------------------

    denominator = np.sqrt(
        np.outer(
            variance_numerator,
            variance_numerator
        )
    )

    # --------------------------------------------------------
    # Correlation
    # --------------------------------------------------------

    correlation = np.full(
        (len(feature_names), len(feature_names)),
        np.nan,
        dtype=np.float64
    )

    valid = denominator > 0

    correlation[valid] = (
        covariance_numerator[valid]
        / denominator[valid]
    )

    # Diagonal should be exactly 1 for non-constant features.
    for i in range(len(feature_names)):

        if variance_numerator[i] > 0:
            correlation[i, i] = 1.0

    return pd.DataFrame(
        correlation,
        index=feature_names,
        columns=feature_names
    )


# ============================================================
# 5. FIND STRONGEST CORRELATED PAIRS
# ============================================================

def strongest_pairs(corr_df, top_n=15):

    pairs = []

    columns = corr_df.columns

    for i in range(len(columns)):

        for j in range(i + 1, len(columns)):

            value = corr_df.iloc[i, j]

            if pd.isna(value):
                continue

            pairs.append(
                (
                    columns[i],
                    columns[j],
                    value,
                    abs(value)
                )
            )

    pairs.sort(
        key=lambda x: x[3],
        reverse=True
    )

    result = pd.DataFrame(
        pairs[:top_n],
        columns=[
            "Feature 1",
            "Feature 2",
            "Correlation",
            "Absolute Correlation"
        ]
    )

    return result


# ============================================================
# 6. HEATMAP
# ============================================================

def save_heatmap(
    corr_df,
    title,
    output_file
):

    plt.figure(
        figsize=(10, 8)
    )

    plt.imshow(
        corr_df.values,
        vmin=-1,
        vmax=1,
        aspect="auto"
    )

    plt.colorbar(
        label="Pearson / Phi correlation"
    )

    plt.xticks(
        range(len(corr_df.columns)),
        corr_df.columns,
        rotation=45,
        ha="right"
    )

    plt.yticks(
        range(len(corr_df.index)),
        corr_df.index
    )

    # --------------------------------------------------------
    # Put correlation values inside cells
    # --------------------------------------------------------

    for i in range(
        len(corr_df.index)
    ):

        for j in range(
            len(corr_df.columns)
        ):

            value = corr_df.iloc[i, j]

            if not pd.isna(value):

                plt.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=9
                )

    plt.title(title)

    plt.tight_layout()

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    plt.close()


# ============================================================
# 7. OVERALL CORRELATION
# ============================================================

print("\n")
print("=" * 70)
print("OVERALL FEATURE CORRELATION")
print("=" * 70)

(
    n_all,
    sum_all,
    sum2_all,
    cross_all
) = accumulate_statistics(
    INPUT_FILE,
    FEATURES,
    target=None,
    target_value=None,
    chunksize=CHUNK_SIZE
)

print(
    "\nTotal observations used:",
    f"{n_all:,}"
)

corr_all = statistics_to_correlation(
    n_all,
    sum_all,
    sum2_all,
    cross_all,
    FEATURES
)

print("\nOVERALL CORRELATION MATRIX:")
print(
    corr_all.round(4)
)


# ============================================================
# 8. SAVE OVERALL CORRELATION
# ============================================================

overall_csv = os.path.join(
    BASE_DIR,
    "feature_correlation_overall.csv"
)

corr_all.to_csv(
    overall_csv
)

print(
    "\nSaved:",
    overall_csv
)


# ============================================================
# 9. STRONGEST OVERALL PAIRS
# ============================================================

print("\n")
print("=" * 70)
print("STRONGEST OVERALL FEATURE PAIRS")
print("=" * 70)

pairs_all = strongest_pairs(
    corr_all,
    top_n=15
)

print(
    pairs_all.to_string(index=False)
)


pairs_all_csv = os.path.join(
    BASE_DIR,
    "strongest_feature_pairs_overall.csv"
)

pairs_all.to_csv(
    pairs_all_csv,
    index=False
)


# ============================================================
# 10. OVERALL HEATMAP
# ============================================================

overall_png = os.path.join(
    BASE_DIR,
    "feature_correlation_overall.png"
)

save_heatmap(
    corr_all,
    "Overall Telemetry Feature Correlation",
    overall_png
)


# ============================================================
# 11. ANOMALY-ONLY CORRELATION
# ============================================================

print("\n")
print("=" * 70)
print("ANOMALY-ONLY FEATURE CORRELATION")
print("=" * 70)

(
    n_anomaly,
    sum_anomaly,
    sum2_anomaly,
    cross_anomaly
) = accumulate_statistics(
    INPUT_FILE,
    FEATURES,
    target=TARGET,
    target_value=1,
    chunksize=CHUNK_SIZE
)

print(
    "\nAnomaly observations used:",
    f"{n_anomaly:,}"
)

corr_anomaly = statistics_to_correlation(
    n_anomaly,
    sum_anomaly,
    sum2_anomaly,
    cross_anomaly,
    FEATURES
)

print("\nANOMALY-ONLY CORRELATION MATRIX:")
print(
    corr_anomaly.round(4)
)


# ============================================================
# 12. SAVE ANOMALY CORRELATION
# ============================================================

anomaly_csv = os.path.join(
    BASE_DIR,
    "feature_correlation_anomaly_only.csv"
)

corr_anomaly.to_csv(
    anomaly_csv
)

print(
    "\nSaved:",
    anomaly_csv
)


# ============================================================
# 13. STRONGEST ANOMALY PAIRS
# ============================================================

print("\n")
print("=" * 70)
print("STRONGEST ANOMALY-PERIOD FEATURE PAIRS")
print("=" * 70)

pairs_anomaly = strongest_pairs(
    corr_anomaly,
    top_n=15
)

print(
    pairs_anomaly.to_string(index=False)
)


pairs_anomaly_csv = os.path.join(
    BASE_DIR,
    "strongest_feature_pairs_anomaly_only.csv"
)

pairs_anomaly.to_csv(
    pairs_anomaly_csv,
    index=False
)


# ============================================================
# 14. ANOMALY HEATMAP
# ============================================================

anomaly_png = os.path.join(
    BASE_DIR,
    "feature_correlation_anomaly_only.png"
)

save_heatmap(
    corr_anomaly,
    "Telemetry Feature Correlation During Anomalies",
    anomaly_png
)


# ============================================================
# 15. CROSS-SUBSYSTEM CORRELATION
# ============================================================

SUBSYSTEM_1 = [
    "channel_45",
    "channel_21",
    "channel_33"
]

SUBSYSTEM_5 = [
    "channel_43",
    "channel_44",
    "channel_19",
    "channel_20",
    "channel_31",
    "channel_32"
]

print("\n")
print("=" * 70)
print("SUBSYSTEM 1 ↔ SUBSYSTEM 5 CORRELATION")
print("=" * 70)

cross_subsystem = pd.DataFrame(
    index=SUBSYSTEM_1,
    columns=SUBSYSTEM_5,
    dtype=float
)

for s1 in SUBSYSTEM_1:

    for s5 in SUBSYSTEM_5:

        cross_subsystem.loc[
            s1,
            s5
        ] = corr_all.loc[
            s1,
            s5
        ]

print(
    cross_subsystem.round(4)
)


# ============================================================
# 16. SAVE CROSS-SUBSYSTEM MATRIX
# ============================================================

cross_csv = os.path.join(
    BASE_DIR,
    "cross_subsystem_correlation.csv"
)

cross_subsystem.to_csv(
    cross_csv
)

print(
    "\nSaved:",
    cross_csv
)


# ============================================================
# 17. FINISHED
# ============================================================

print("\n")
print("=" * 70)
print("CORRELATION ANALYSIS COMPLETE")
print("=" * 70)

print("\nFiles generated:")

print(
    "1.",
    overall_csv
)

print(
    "2.",
    pairs_all_csv
)

print(
    "3.",
    overall_png
)

print(
    "4.",
    anomaly_csv
)

print(
    "5.",
    pairs_anomaly_csv
)

print(
    "6.",
    anomaly_png
)

print(
    "7.",
    cross_csv
)

print("\nDone.")