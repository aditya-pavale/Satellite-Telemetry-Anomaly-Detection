import os
import gc
import numpy as np
import pandas as pd


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CHANNEL_DIR = os.path.join(
    BASE_DIR,
    "channels"
)

LABELS_FILE = os.path.join(
    BASE_DIR,
    "labels.csv"
)

ANOMALY_TYPES_FILE = os.path.join(
    BASE_DIR,
    "anomaly_types.csv"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR,
    "research_dataset_2min.csv"
)


# ============================================================
# 2. SELECTED 9 CHANNELS
# ============================================================

CHANNEL_NAMES = [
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


# ============================================================
# 3. FINAL LABEL DEFINITIONS
# ============================================================

CATEGORY_TO_LABEL = {
    "Anomaly": 1,
    "Rare Event": 2,
    "Communication Gap": 3
}


# ============================================================
# 4. MISSION TIME RANGE
# ============================================================
# Same mission range used in the existing dataset.
#
# 2000-01-01 00:00:00 UTC
# →
# 2008-01-03 23:59:59 UTC
#
# With a 2-minute grid, the final timestamp is the last
# 2-minute boundary within this mission range.
# ============================================================

MISSION_START = pd.Timestamp(
    "2000-01-01 00:00:00",
    tz="UTC"
)

MISSION_END = pd.Timestamp(
    "2008-01-03 23:59:59",
    tz="UTC"
)


# ============================================================
# 5. CREATE 2-MINUTE COMMON TIMELINE
# ============================================================

RESOLUTION = "2min"

timeline = pd.date_range(
    start=MISSION_START.floor("min"),
    end=MISSION_END.floor("min"),
    freq=RESOLUTION,
    tz="UTC"
)


print("\n" + "=" * 70)
print("2-MINUTE COMMON TIMELINE")
print("=" * 70)

print("Start :", timeline[0])
print("End   :", timeline[-1])
print("Rows  :", len(timeline))
print("Freq  :", RESOLUTION)


# ============================================================
# 6. LOAD LABEL METADATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING LABEL METADATA")
print("=" * 70)

labels = pd.read_csv(
    LABELS_FILE
)

anomaly_types = pd.read_csv(
    ANOMALY_TYPES_FILE
)

print(
    "labels.csv:",
    labels.shape
)

print(
    "anomaly_types.csv:",
    anomaly_types.shape
)


# ============================================================
# 7. CONVERT LABEL TIMES TO UTC
# ============================================================

labels["StartTime"] = pd.to_datetime(
    labels["StartTime"],
    utc=True
)

labels["EndTime"] = pd.to_datetime(
    labels["EndTime"],
    utc=True
)


# ============================================================
# 8. JOIN ID → CATEGORY
# ============================================================

labels = labels.merge(
    anomaly_types[
        ["ID", "Category"]
    ],
    on="ID",
    how="left"
)


# ============================================================
# 9. KEEP ONLY OUR 9 CHANNELS
# ============================================================

labels = labels[
    labels["Channel"].isin(
        CHANNEL_NAMES
    )
].copy()


# ============================================================
# 10. CHECK CATEGORIES
# ============================================================

valid_categories = {
    "Anomaly",
    "Rare Event",
    "Communication Gap"
}

invalid_categories = set(
    labels["Category"].dropna().unique()
) - valid_categories

if invalid_categories:

    raise ValueError(
        f"Unexpected categories found: "
        f"{invalid_categories}"
    )


print("\nLabel records for selected channels:")
print(
    labels[
        ["Channel", "ID", "Category",
         "StartTime", "EndTime"]
    ].head()
)


# ============================================================
# 11. ALIGN EACH RAW CHANNEL USING 2-MINUTE ZOH
# ============================================================
#
# Raw telemetry:
#
# timestamp                  value
# 2000-01-01 00:00:09       value_0
# 2000-01-01 00:00:25       value_0
# 2000-01-01 00:00:40       value_1
#
# Convert:
#
# value_0 -> 0
# value_1 -> 1
#
# Then:
#
# 2-minute timeline
#        ↓
# Last Observation Carried Forward
#
# No averaging.
# No interpolation.
# ============================================================

print("\n" + "=" * 70)
print("ALIGNING TELEMETRY USING 2-MINUTE ZOH")
print("=" * 70)


aligned_channels = {}


for channel in CHANNEL_NAMES:

    print(
        f"\nProcessing {channel}..."
    )

    channel_file = os.path.join(
        CHANNEL_DIR,
        channel + ".csv"
    )

    if not os.path.exists(channel_file):

        raise FileNotFoundError(
            f"Channel file not found: "
            f"{channel_file}"
        )


    # --------------------------------------------------------
    # Read raw telemetry
    # --------------------------------------------------------

    df = pd.read_csv(
        channel_file
    )


    # --------------------------------------------------------
    # Identify timestamp/value columns
    # --------------------------------------------------------

    if "timestamp" not in df.columns:

        raise ValueError(
            f"{channel}: timestamp column "
            f"not found."
        )


    value_columns = [
        col
        for col in df.columns
        if col != "timestamp"
    ]


    if len(value_columns) != 1:

        raise ValueError(
            f"{channel}: expected exactly one "
            f"value column, found: "
            f"{value_columns}"
        )


    value_column = value_columns[0]


    # --------------------------------------------------------
    # Convert timestamps to UTC
    # --------------------------------------------------------

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
        errors="raise"
    )


    # --------------------------------------------------------
    # Sort timestamps
    # --------------------------------------------------------

    df = df.sort_values(
        "timestamp"
    )


    # --------------------------------------------------------
    # Remove duplicate timestamps
    #
    # This follows the same assumption as the original
    # pipeline: timestamps are expected to be unique.
    # We explicitly check instead of silently assuming.
    # --------------------------------------------------------

    duplicate_count = (
        df["timestamp"]
        .duplicated()
        .sum()
    )

    if duplicate_count > 0:

        raise ValueError(
            f"{channel}: found "
            f"{duplicate_count:,} duplicate "
            f"timestamps."
        )


    # --------------------------------------------------------
    # Validate raw values
    # --------------------------------------------------------

    raw_values = set(
        df[value_column]
        .dropna()
        .unique()
    )

    allowed_values = {
        "value_0",
        "value_1"
    }

    unexpected_values = (
        raw_values - allowed_values
    )

    if unexpected_values:

        raise ValueError(
            f"{channel}: unexpected raw values: "
            f"{unexpected_values}"
        )


    # --------------------------------------------------------
    # Convert discrete states to binary values
    # --------------------------------------------------------

    values = df[
        value_column
    ].map({
        "value_0": 0,
        "value_1": 1
    })


    if values.isna().any():

        raise ValueError(
            f"{channel}: NaN appeared during "
            f"value conversion."
        )


    values = values.astype(
        np.float32
    )


    # --------------------------------------------------------
    # Create time series
    # --------------------------------------------------------

    series = pd.Series(
        values.to_numpy(),
        index=df["timestamp"]
    )


    # --------------------------------------------------------
    # 2-MINUTE ZERO-ORDER HOLD
    #
    # Last Observation Carried Forward
    #
    # IMPORTANT:
    # This does NOT average values.
    # It keeps the latest observed state.
    # --------------------------------------------------------

    aligned = series.reindex(
        timeline,
        method="ffill"
    )


    # --------------------------------------------------------
    # Rows before first telemetry observation
    # --------------------------------------------------------

    initial_missing = int(
        aligned.isna().sum()
    )

    if initial_missing > 0:

        print(
            f"{channel}: "
            f"{initial_missing:,} initial "
            f"timeline rows had no previous "
            f"telemetry observation."
        )

        print(
            "These initial unavailable rows "
            "are assigned 0, consistent with "
            "the existing pipeline."
        )


    # --------------------------------------------------------
    # Fill ONLY initial unavailable rows
    # --------------------------------------------------------

    aligned = aligned.fillna(
        0
    )


    aligned = aligned.astype(
        np.float32
    )


    # --------------------------------------------------------
    # Verify binary values
    # --------------------------------------------------------

    unique_values = set(
        aligned.unique()
    )

    if not unique_values.issubset(
        {0.0, 1.0}
    ):

        raise ValueError(
            f"{channel}: aligned values "
            f"are not binary: "
            f"{unique_values}"
        )


    # --------------------------------------------------------
    # Store aligned channel
    # --------------------------------------------------------

    aligned_channels[channel] = (
        aligned.to_numpy()
    )


    print(
        f"{channel}: "
        f"{len(aligned):,} aligned rows"
    )

    print(
        f"{channel}: values = "
        f"{sorted(unique_values)}"
    )


    # --------------------------------------------------------
    # Free memory
    # --------------------------------------------------------

    del df
    del values
    del series
    del aligned

    gc.collect()


# ============================================================
# 12. BUILD TELEMETRY DATAFRAME
# ============================================================

print("\n" + "=" * 70)
print("BUILDING 2-MINUTE TELEMETRY DATASET")
print("=" * 70)


data = {
    "timestamp": timeline
}


for channel in CHANNEL_NAMES:

    data[channel] = aligned_channels[
        channel
    ]


telemetry = pd.DataFrame(
    data
)


print(
    "Telemetry shape:",
    telemetry.shape
)


# ============================================================
# 13. ASSIGN EVENT LABELS
# ============================================================
#
# IMPORTANT:
#
# We evaluate every 2-minute timestamp against the original
# labelled event intervals.
#
# Priority:
#
# Anomaly (1)
#     >
# Rare Event (2)
#     >
# Communication Gap (3)
#     >
# Normal (0)
#
# This is the same label hierarchy used in the existing
# dataset pipeline.
# ============================================================

print("\n" + "=" * 70)
print("ASSIGNING EVENT LABELS")
print("=" * 70)


# Start everything as Normal.

final_labels = np.zeros(
    len(timeline),
    dtype=np.int8
)


# ------------------------------------------------------------
# Store labels separately by priority.
# ------------------------------------------------------------

anomaly_mask = np.zeros(
    len(timeline),
    dtype=bool
)

rare_mask = np.zeros(
    len(timeline),
    dtype=bool
)

communication_mask = np.zeros(
    len(timeline),
    dtype=bool
)


# ============================================================
# 14. APPLY EVENT INTERVALS
# ============================================================

for _, event in labels.iterrows():

    start = event["StartTime"]
    end = event["EndTime"]
    category = event["Category"]

    # --------------------------------------------------------
    # Use inclusive start and exclusive end:
    #
    # start <= timestamp < end
    #
    # This avoids double-counting timestamps when intervals
    # touch each other.
    # --------------------------------------------------------

    mask = (
        (timeline >= start)
        &
        (timeline < end)
    )


    if category == "Anomaly":

        anomaly_mask |= mask


    elif category == "Rare Event":

        rare_mask |= mask


    elif category == "Communication Gap":

        communication_mask |= mask


# ============================================================
# 15. APPLY PRIORITY
# ============================================================

# Normal is already 0.

# Communication Gap
final_labels[
    communication_mask
] = 3

# Rare Event overrides Communication Gap
final_labels[
    rare_mask
] = 2

# Anomaly overrides everything
final_labels[
    anomaly_mask
] = 1


# ============================================================
# 16. ADD FINAL LABEL
# ============================================================

telemetry["anomaly_class"] = (
    final_labels
)


# ============================================================
# 17. VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("VALIDATION")
print("=" * 70)


# ------------------------------------------------------------
# Timeline length
# ------------------------------------------------------------

print(
    "Rows:",
    len(telemetry)
)


# ------------------------------------------------------------
# Expected columns
# ------------------------------------------------------------

expected_columns = (
    ["timestamp"]
    + CHANNEL_NAMES
    + ["anomaly_class"]
)


if list(telemetry.columns) != expected_columns:

    raise ValueError(
        "Final columns are not as expected.\n"
        f"Expected: {expected_columns}\n"
        f"Actual: {list(telemetry.columns)}"
    )


# ------------------------------------------------------------
# Check channel values
# ------------------------------------------------------------

for channel in CHANNEL_NAMES:

    unique_values = set(
        telemetry[channel].unique()
    )

    if not unique_values.issubset(
        {0.0, 1.0}
    ):

        raise ValueError(
            f"{channel}: invalid values "
            f"{unique_values}"
        )


# ------------------------------------------------------------
# Check target values
# ------------------------------------------------------------

target_values = set(
    telemetry["anomaly_class"].unique()
)

if not target_values.issubset(
    {0, 1, 2, 3}
):

    raise ValueError(
        f"Invalid anomaly_class values: "
        f"{target_values}"
    )


# ============================================================
# 18. CLASS DISTRIBUTION
# ============================================================

print("\nClass distribution:")

class_counts = (
    telemetry["anomaly_class"]
    .value_counts()
    .sort_index()
)


class_names = {
    0: "Normal",
    1: "Anomaly",
    2: "Rare Event",
    3: "Communication Gap"
}


for label, count in class_counts.items():

    percentage = (
        count / len(telemetry)
    ) * 100

    print(
        f"{label} - "
        f"{class_names[label]}: "
        f"{count:,} "
        f"({percentage:.2f}%)"
    )


# ============================================================
# 19. SAVE DATASET
# ============================================================

print("\n" + "=" * 70)
print("SAVING DATASET")
print("=" * 70)


telemetry.to_csv(
    OUTPUT_FILE,
    index=False
)


print(
    "\nSaved successfully:"
)

print(
    OUTPUT_FILE
)


# ============================================================
# 20. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL 2-MINUTE DATASET")
print("=" * 70)

print(
    "Rows    :",
    f"{len(telemetry):,}"
)

print(
    "Columns :",
    len(telemetry.columns)
)

print(
    "Grid    :",
    "2 minutes"
)

print(
    "Channels:",
    len(CHANNEL_NAMES)
)

print(
    "Target  :",
    "anomaly_class"
)

print(
    "ZOH     :",
    "Last Observation Carried Forward"
)

print(
    "Averaging/interpolation:",
    "NOT USED"
)

print(
    "\nDataset creation completed."
)