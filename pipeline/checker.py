import os
import zipfile
import pickle
import numpy as np
import pandas as pd


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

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
# 2. LOAD LABELS
# ============================================================

print("\n================ DIAGNOSTIC ================\n")

labels = pd.read_csv(
    LABELS_FILE
)

anomaly_types = pd.read_csv(
    ANOMALY_TYPES_FILE
)


# ============================================================
# 3. CONVERT TIMES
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
# 4. JOIN ID -> CATEGORY
# ============================================================

labels = labels.merge(
    anomaly_types[
        ["ID", "Category"]
    ],
    on="ID",
    how="left"
)


# ============================================================
# 5. KEEP ONLY OUR 9 CHANNELS
# ============================================================

labels = labels[
    labels["Channel"].isin(
        CHANNEL_NAMES
    )
].copy()


# ============================================================
# 6. LABEL INFORMATION
# ============================================================

print("LABEL CHANNELS:")
print(
    labels["Channel"].value_counts()
)


print("\nLABEL CATEGORIES:")
print(
    labels["Category"].value_counts()
)


print("\nFIRST 10 LABELS:")

print(
    labels[
        [
            "Channel",
            "ID",
            "StartTime",
            "EndTime",
            "Category"
        ]
    ].head(10).to_string(index=False)
)


# ============================================================
# 7. TIMELINE
# ============================================================

timeline = pd.date_range(
    start=pd.Timestamp(
        "2000-01-01 00:00:00",
        tz="UTC"
    ),
    end=pd.Timestamp(
        "2008-01-03 23:59:00",
        tz="UTC"
    ),
    freq="1min"
)


print("\nTIMELINE:")

print(
    "Start:",
    timeline[0]
)

print(
    "End:",
    timeline[-1]
)

print(
    "Rows:",
    len(timeline)
)


# ============================================================
# 8. LABEL TIME RANGE
# ============================================================

print("\nLABEL TIME RANGE:")

print(
    "Earliest label:",
    labels["StartTime"].min()
)

print(
    "Latest label:",
    labels["EndTime"].max()
)


# ============================================================
# 9. LABEL OVERLAP WITH TIMELINE
# ============================================================

print("\nLABEL OVERLAP CHECK:")

for category in [
    "Communication Gap",
    "Rare Event",
    "Anomaly"
]:

    subset = labels[
        labels["Category"] == category
    ]

    overlap = (
        (subset["EndTime"] >= timeline[0])
        &
        (subset["StartTime"] <= timeline[-1])
    )

    print(
        category,
        "events:",
        len(subset),
        "overlapping timeline:",
        overlap.sum()
    )


# ============================================================
# 10. LOAD ONE REAL CHANNEL
# ============================================================

def load_channel(zip_path):

    with zipfile.ZipFile(
        zip_path,
        "r"
    ) as z:

        files = z.namelist()

        print(
            "\nFiles inside ZIP:",
            files
        )

        with z.open(files[0]) as f:

            df = pickle.load(f)

    return df


channel = "channel_45"

zip_path = os.path.join(
    CHANNEL_DIR,
    channel + ".zip"
)


print(
    "\n================================================"
)

print(
    "CHECKING:",
    channel
)

print(
    "================================================"
)


df_test = load_channel(
    zip_path
)


# ============================================================
# 11. RAW CHANNEL VALUES
# ============================================================

value_column = df_test.columns[0]

print(
    "\nValue column:",
    value_column
)

print(
    "\nRAW VALUE COUNTS:"
)

print(
    df_test[
        value_column
    ].value_counts()
)


# ============================================================
# 12. RAW TIMESTAMP RANGE
# ============================================================

df_test.index = pd.to_datetime(
    df_test.index,
    utc=True
)


print(
    "\nRAW TIMESTAMP RANGE:"
)

print(
    "Start:",
    df_test.index.min()
)

print(
    "End:",
    df_test.index.max()
)

print(
    "Rows:",
    len(df_test)
)


# ============================================================
# 13. CHECK CHANNEL STATES
# ============================================================

seen = set(
    df_test[
        value_column
    ].dropna().unique()
)

print(
    "\nSTATES FOUND:"
)

print(
    seen
)

allowed = {
    "value_0",
    "value_1"
}

unexpected = (
    seen - allowed
)

if unexpected:

    print(
        "\n!!! PROBLEM !!!"
    )

    print(
        "Unexpected states:",
        unexpected
    )

else:

    print(
        "State validation: PASSED"
    )


# ============================================================
# 14. MAP TO 0 / 1
# ============================================================

values_test = (
    df_test[
        value_column
    ].map({
        "value_0": 0,
        "value_1": 1
    })
)


print(
    "\nMAPPED VALUE COUNTS:"
)

print(
    values_test.value_counts(
        dropna=False
    )
)


# ============================================================
# 15. ALIGN TO 1-MINUTE GRID
# ============================================================

series_test = pd.Series(
    values_test.to_numpy(),
    index=df_test.index
)

series_test = series_test.sort_index()

series_test = series_test[
    ~series_test.index.duplicated(
        keep="last"
    )
]


aligned_test = series_test.reindex(
    timeline,
    method="ffill"
)


print(
    "\nALIGNED VALUE COUNTS BEFORE fillna:"
)

print(
    aligned_test.value_counts(
        dropna=False
    )
)


# ============================================================
# 16. INITIAL MISSING VALUES
# ============================================================

initial_missing = (
    aligned_test.isna().sum()
)

print(
    "\nInitial missing:",
    initial_missing
)


aligned_test = aligned_test.fillna(
    0
)


print(
    "\nALIGNED VALUE COUNTS AFTER fillna:"
)

print(
    aligned_test.value_counts()
)


# ============================================================
# 17. TEST ANOMALY ASSIGNMENT
# ============================================================

test_anomaly = np.zeros(
    len(timeline),
    dtype=np.int8
)


anomaly_labels = labels[
    labels["Category"] == "Anomaly"
]


print(
    "\n================================================"
)

print(
    "ANOMALY EVENTS:"
)

print(
    len(anomaly_labels)
)


# ============================================================
# 18. APPLY ANOMALY WINDOWS
# ============================================================

for row in anomaly_labels.itertuples():

    start_idx = timeline.searchsorted(
        row.StartTime,
        side="left"
    )

    end_idx = timeline.searchsorted(
        row.EndTime,
        side="right"
    )


    print(
        "\nEvent:",
        row.ID
    )

    print(
        "Channel:",
        row.Channel
    )

    print(
        "Start:",
        row.StartTime
    )

    print(
        "End:",
        row.EndTime
    )

    print(
        "Timeline indexes:",
        start_idx,
        end_idx
    )


    if end_idx > start_idx:

        test_anomaly[
            start_idx:end_idx
        ] = 1

        print(
            "Rows assigned:",
            end_idx - start_idx
        )

    else:

        print(
            "WARNING: event produced zero rows"
        )


# ============================================================
# 19. FINAL TEST
# ============================================================

print(
    "\n================================================"
)

print(
    "TEST ANOMALY COUNTS:"
)

unique, counts = np.unique(
    test_anomaly,
    return_counts=True
)

for value, count in zip(
    unique,
    counts
):

    print(
        value,
        ":",
        count
    )


# ============================================================
# 20. SUMMARY
# ============================================================

print(
    "\n================================================"
)

print(
    "DIAGNOSTIC SUMMARY"
)

print(
    "================================================"
)

print(
    "Timeline rows:",
    len(timeline)
)

print(
    "Channel:",
    channel
)

print(
    "Raw channel rows:",
    len(df_test)
)

print(
    "Raw states:",
    seen
)

print(
    "Mapped states:",
    sorted(
        values_test.dropna().unique()
    )
)

print(
    "Aligned states:",
    sorted(
        aligned_test.unique()
    )
)

print(
    "Anomaly events:",
    len(anomaly_labels)
)

print(
    "Final anomaly rows:",
    int(
        (test_anomaly == 1).sum()
    )
)

print(
    "\n================ END DIAGNOSTIC ================\n"
)