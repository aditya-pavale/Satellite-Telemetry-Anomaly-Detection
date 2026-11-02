import os
import gc
import zipfile
import pickle
import numpy as np
import pandas as pd


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CHANNEL_DIR = os.path.join(BASE_DIR, "channels")
LABELS_FILE = os.path.join(BASE_DIR, "labels.csv")
ANOMALY_TYPES_FILE = os.path.join(
    BASE_DIR,
    "anomaly_types.csv"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR,
    "research_dataset_final.csv"
)


# ============================================================
# 2. CHANNELS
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
# 3. LABEL ENCODING
#
# 0 = Normal
# 1 = Anomaly
# 2 = Rare Event
# 3 = Communication Gap
# ============================================================

CATEGORY_TO_CLASS = {
    "Anomaly": 1,
    "Rare Event": 2,
    "Communication Gap": 3
}

CLASS_TO_CATEGORY = {
    0: "Normal",
    1: "Anomaly",
    2: "Rare Event",
    3: "Communication Gap"
}


# ============================================================
# 4. VERIFIED MISSION TIME RANGE
#
# Already checked from the real channel files.
# We therefore don't load all channels again just to find
# their minimum and maximum timestamps.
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
# 5. FINAL RESOLUTION
# ============================================================

RESOLUTION = "1min"

timeline = pd.date_range(
    start=MISSION_START.floor("min"),
    end=MISSION_END.floor("min"),
    freq=RESOLUTION,
    tz="UTC"
)

print("\n================================================")
print("TIMELINE")
print("================================================")

print("Start :", timeline[0])
print("End   :", timeline[-1])
print("Rows  :", len(timeline))
print("Freq  :", RESOLUTION)


# ============================================================
# 6. LOAD METADATA
# ============================================================

print("\n================================================")
print("LOADING METADATA")
print("================================================")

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
# 7. PREPARE LABELS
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
# 8. ID -> CATEGORY JOIN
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
# 10. CHECK CATEGORY VALUES
# ============================================================

valid_categories = {
    "Anomaly",
    "Rare Event",
    "Communication Gap"
}

found_categories = set(
    labels["Category"].dropna().unique()
)

unexpected_categories = (
    found_categories - valid_categories
)

if unexpected_categories:

    raise ValueError(
        "Unexpected categories found: "
        + str(unexpected_categories)
    )


print("\nRelevant label distribution:")
print(
    labels["Category"].value_counts()
)


# ============================================================
# 11. STATE VALIDATION FUNCTION
#
# THIS IS THE IMPORTANT NEW CHECK.
#
# If any channel contains value_2, value_3, etc.,
# the program STOPS instead of silently converting
# the value to zero.
# ============================================================

def validate_channel_states(
    df,
    channel
):

    value_column = df.columns[0]

    seen = set(
        df[value_column]
        .dropna()
        .unique()
    )

    allowed = {
        "value_0",
        "value_1"
    }

    unexpected = (
        seen - allowed
    )

    print(
        "\n",
        channel,
        "states:",
        sorted(seen)
    )

    if unexpected:

        raise ValueError(
            "\n"
            "UNEXPECTED CHANNEL STATE\n"
            f"Channel: {channel}\n"
            f"Unexpected states: {unexpected}\n"
            f"Allowed states: {allowed}\n"
            "\n"
            "Processing stopped to prevent silent "
            "data corruption."
        )

    print(
        "State validation: PASSED"
    )


# ============================================================
# 12. LOAD ONE CHANNEL
# ============================================================

def load_channel(
    zip_path
):

    with zipfile.ZipFile(
        zip_path,
        "r"
    ) as z:

        files = z.namelist()

        if not files:

            raise ValueError(
                f"No file inside {zip_path}"
            )

        with z.open(
            files[0]
        ) as f:

            df = pickle.load(f)

    return df


# ============================================================
# 13. TEMPORARY DIRECTORY
# ============================================================

TEMP_DIR = os.path.join(
    BASE_DIR,
    "temporary_aligned_channels"
)

os.makedirs(
    TEMP_DIR,
    exist_ok=True
)


# ============================================================
# 14. PROCESS CHANNELS
# ============================================================

print("\n================================================")
print("PROCESSING CHANNELS")
print("================================================")


for channel in CHANNEL_NAMES:

    print("\n--------------------------------------------")
    print("Processing:", channel)
    print("--------------------------------------------")

    zip_path = os.path.join(
        CHANNEL_DIR,
        channel + ".zip"
    )

    if not os.path.exists(zip_path):

        raise FileNotFoundError(
            f"Missing channel file: {zip_path}"
        )


    # --------------------------------------------------------
    # Load channel
    # --------------------------------------------------------

    df = load_channel(
        zip_path
    )

    print(
        "Raw rows:",
        len(df)
    )


    # --------------------------------------------------------
    # Find value column
    # --------------------------------------------------------

    value_column = df.columns[0]


    # --------------------------------------------------------
    # NEW HARD STATE VALIDATION
    # --------------------------------------------------------

    validate_channel_states(
        df,
        channel
    )


    # --------------------------------------------------------
    # Convert timestamps
    # --------------------------------------------------------

    df.index = pd.to_datetime(
        df.index,
        utc=True
    )


    # --------------------------------------------------------
    # Sort timestamps
    # --------------------------------------------------------

    df = df.sort_index()


    # --------------------------------------------------------
    # Remove duplicate timestamps
    # --------------------------------------------------------

    duplicate_count = (
        df.index.duplicated()
        .sum()
    )

    if duplicate_count > 0:

        print(
            "Removing duplicate timestamps:",
            duplicate_count
        )

        df = df[
            ~df.index.duplicated(
                keep="last"
            )
        ]


    # --------------------------------------------------------
    # Convert states
    # --------------------------------------------------------

    values = df[
        value_column
    ].map({
        "value_0": 0,
        "value_1": 1
    })


    # --------------------------------------------------------
    # HARD CHECK AFTER MAPPING
    # --------------------------------------------------------

    if values.isna().any():

        raise ValueError(
            f"{channel}: NaN appeared during "
            "value conversion."
        )


    values = values.astype(
        np.float32
    )


    # --------------------------------------------------------
    # Create time series
    # --------------------------------------------------------

    series = pd.Series(
        values.to_numpy(),
        index=df.index
    )


    # --------------------------------------------------------
    # 1-minute ZOH / Forward Fill
    # --------------------------------------------------------

    aligned = series.reindex(
        timeline,
        method="ffill"
    )


    # --------------------------------------------------------
    # Check how many values existed before
    # first telemetry reading
    # --------------------------------------------------------

    initial_missing = int(
        aligned.isna().sum()
    )

    if initial_missing > 0:

        print(
            "Initial timeline rows without "
            "previous telemetry:",
            initial_missing
        )

        print(
            "These are explicitly treated as 0."
        )


    # --------------------------------------------------------
    # Fill only the initial unavailable rows
    # --------------------------------------------------------

    aligned = aligned.fillna(
        0
    )


    aligned = aligned.astype(
        np.float32
    )


    # --------------------------------------------------------
    # Verify values are still binary
    # --------------------------------------------------------

    unique_values = set(
        aligned.unique()
    )

    if not unique_values.issubset(
        {0.0, 1.0}
    ):

        raise ValueError(
            f"{channel}: aligned values are not "
            f"binary: {unique_values}"
        )


    # --------------------------------------------------------
    # Save temporary aligned array
    # --------------------------------------------------------

    temp_file = os.path.join(
        TEMP_DIR,
        channel + ".npy"
    )

    np.save(
        temp_file,
        aligned.to_numpy()
    )


    print(
        "Aligned rows:",
        len(aligned)
    )

    print(
        "Unique aligned values:",
        sorted(unique_values)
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
# 15. CHECK LABEL DURATIONS
#
# This tells us whether 1-minute resolution can potentially
# miss very short events.
# ============================================================

print("\n================================================")
print("EVENT DURATION CHECK")
print("================================================")

labels["duration_seconds"] = (
    labels["EndTime"]
    - labels["StartTime"]
).dt.total_seconds()

for category in [
    "Anomaly",
    "Rare Event",
    "Communication Gap"
]:

    subset = labels[
        labels["Category"] == category
    ]

    if len(subset) == 0:

        print(
            category,
            ": no events"
        )

        continue


    shortest = subset[
        "duration_seconds"
    ].min()

    longest = subset[
        "duration_seconds"
    ].max()

    print(
        f"{category}:"
    )

    print(
        f"   Events : {len(subset):,}"
    )

    print(
        f"   Shortest : {shortest:.3f} seconds"
    )

    print(
        f"   Longest  : {longest:.3f} seconds"
    )

    if shortest < 60:

        print(
            "   WARNING: At least one event is "
            "shorter than the 1-minute resolution."
        )

    else:

        print(
            "   1-minute resolution is sufficient "
            "to represent the minimum event duration."
        )


# ============================================================
# 16. CREATE FINAL ANOMALY CLASS
#
# Initially everything is NORMAL = 0
# ============================================================

print("\n================================================")
print("CREATING ANOMALY CLASS")
print("================================================")

anomaly_class = np.zeros(
    len(timeline),
    dtype=np.int8
)


# ============================================================
# 17. APPLY LABEL PRIORITY
#
# Weakest -> strongest
#
# Communication Gap = 3
# Rare Event        = 2
# Anomaly           = 1
#
# Anomaly is applied last, therefore it overwrites
# the weaker categories if windows overlap.
# ============================================================

priority_order = [
    "Communication Gap",
    "Rare Event",
    "Anomaly"
]


for category in priority_order:

    category_labels = labels[
        labels["Category"] == category
    ]

    class_number = (
        CATEGORY_TO_CLASS[
            category
        ]
    )

    print(
        f"\nApplying {category}: "
        f"{len(category_labels):,} events"
    )


    for row in category_labels.itertuples():

        start = row.StartTime
        end = row.EndTime


        # ----------------------------------------------------
        # Convert event window to timeline positions
        # ----------------------------------------------------

        start_idx = timeline.searchsorted(
            start,
            side="left"
        )

        end_idx = timeline.searchsorted(
            end,
            side="right"
        )


        if end_idx <= start_idx:

            continue


        anomaly_class[
            start_idx:end_idx
        ] = class_number


# ============================================================
# 18. LABEL DISTRIBUTION BEFORE CSV
# ============================================================

print("\n================================================")
print("FINAL LABEL DISTRIBUTION")
print("================================================")

unique, counts = np.unique(
    anomaly_class,
    return_counts=True
)

for value, count in zip(
    unique,
    counts
):

    percentage = (
        count /
        len(anomaly_class)
    ) * 100

    print(
        f"{value} = "
        f"{CLASS_TO_CATEGORY[value]:20s} "
        f"{count:,} rows "
        f"({percentage:.4f}%)"
    )


# ============================================================
# 19. LOAD ALIGNED CHANNELS AS MEMORY MAPS
# ============================================================

print("\n================================================")
print("PREPARING FINAL CSV")
print("================================================")

channel_arrays = {}

for channel in CHANNEL_NAMES:

    temp_file = os.path.join(
        TEMP_DIR,
        channel + ".npy"
    )

    channel_arrays[channel] = np.load(
        temp_file,
        mmap_mode="r"
    )


# ============================================================
# 20. FINAL COLUMN ORDER
# ============================================================

FINAL_COLUMNS = (
    ["timestamp"]
    + CHANNEL_NAMES
    + ["anomaly_class"]
)

print(
    "\nFinal columns:"
)

for column in FINAL_COLUMNS:

    print(
        " ",
        column
    )


# ============================================================
# 21. REMOVE OLD OUTPUT
# ============================================================

if os.path.exists(
    OUTPUT_FILE
):

    os.remove(
        OUTPUT_FILE
    )


# ============================================================
# 22. WRITE CSV IN CHUNKS
# ============================================================

CHUNK_SIZE = 100_000

first_chunk = True


for start in range(
    0,
    len(timeline),
    CHUNK_SIZE
):

    end = min(
        start + CHUNK_SIZE,
        len(timeline)
    )

    print(
        f"Writing "
        f"{start:,} - {end:,}"
    )


    data = {}


    # --------------------------------------------------------
    # Timestamp
    # --------------------------------------------------------

    data["timestamp"] = (
        timeline[start:end]
        .strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    )


    # --------------------------------------------------------
    # Channels
    # --------------------------------------------------------

    for channel in CHANNEL_NAMES:

        data[channel] = (
            channel_arrays[
                channel
            ][start:end]
        )


    # --------------------------------------------------------
    # Final anomaly class
    # --------------------------------------------------------

    data["anomaly_class"] = (
        anomaly_class[
            start:end
        ]
    )


    # --------------------------------------------------------
    # DataFrame
    # --------------------------------------------------------

    chunk_df = pd.DataFrame(
        data,
        columns=FINAL_COLUMNS
    )


    # --------------------------------------------------------
    # Write
    # --------------------------------------------------------

    chunk_df.to_csv(
        OUTPUT_FILE,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False
    )

    first_chunk = False


    del chunk_df
    del data

    gc.collect()


# ============================================================
# 23. CLEAN TEMPORARY FILES
# ============================================================

print("\n================================================")
print("CLEANING TEMPORARY FILES")
print("================================================")

for channel in CHANNEL_NAMES:

    temp_file = os.path.join(
        TEMP_DIR,
        channel + ".npy"
    )

    if os.path.exists(
        temp_file
    ):

        os.remove(
            temp_file
        )


try:

    os.rmdir(
        TEMP_DIR
    )

except OSError:

    pass


# ============================================================
# 24. BASIC OUTPUT CHECK
# ============================================================

print("\n================================================")
print("OUTPUT CHECK")
print("================================================")

file_size_mb = (
    os.path.getsize(
        OUTPUT_FILE
    ) / (1024 * 1024)
)

print(
    "File:",
    OUTPUT_FILE
)

print(
    f"Size: {file_size_mb:.2f} MB"
)

print(
    "Expected rows:",
    len(timeline)
)

print(
    "Expected columns:",
    len(FINAL_COLUMNS)
)


# ============================================================
# 25. READ ONLY FIRST FEW ROWS TO VERIFY FORMAT
# ============================================================

sample = pd.read_csv(
    OUTPUT_FILE,
    nrows=5
)

print("\nFirst 5 rows:")
print(
    sample.to_string(
        index=False
    )
)


# ============================================================
# 26. VERIFY COLUMN NAMES
# ============================================================

if list(sample.columns) != FINAL_COLUMNS:

    raise ValueError(
        "\nFINAL COLUMN VALIDATION FAILED\n"
        f"Expected: {FINAL_COLUMNS}\n"
        f"Found:    {list(sample.columns)}"
    )

print(
    "\nColumn validation: PASSED"
)


# ============================================================
# 27. FINAL SUMMARY
# ============================================================

print("\n================================================")
print("PROCESSING COMPLETE")
print("================================================")

print(
    "\nOutput:"
)

print(
    OUTPUT_FILE
)

print(
    "\nLabel encoding:"
)

print(
    "0 = Normal"
)

print(
    "1 = Anomaly"
)

print(
    "2 = Rare Event"
)

print(
    "3 = Communication Gap"
)

print(
    "\nAll 9 channel state validations passed."
)

print(
    "Final dataset is ready for ML preprocessing."
)