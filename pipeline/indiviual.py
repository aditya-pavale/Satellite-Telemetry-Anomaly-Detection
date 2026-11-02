import os
import gc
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

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "individual_channel_csvs"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# 2. CHANNELS
# ============================================================

CHANNEL_NAMES = [
    "channel_1",

]


# ============================================================
# 3. LABEL ENCODING
# ============================================================

CATEGORY_TO_CLASS = {
    "Anomaly": 1,
    "Rare Event": 2,
    "Communication Gap": 3
}


# ============================================================
# 4. COMMON 1-MINUTE TIMELINE
# ============================================================

MISSION_START = pd.Timestamp(
    "2000-01-01 00:00:00",
    tz="UTC"
)

MISSION_END = pd.Timestamp(
    "2008-01-03 23:59:00",
    tz="UTC"
)

timeline = pd.date_range(
    start=MISSION_START,
    end=MISSION_END,
    freq="1min",
    tz="UTC"
)

print(
    "Timeline rows:",
    len(timeline)
)


# ============================================================
# 5. LOAD LABELS
# ============================================================

print("\nLoading labels...")

labels = pd.read_csv(
    LABELS_FILE
)

anomaly_types = pd.read_csv(
    ANOMALY_TYPES_FILE
)


# ============================================================
# 6. CONVERT TIMESTAMPS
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
# 7. JOIN ID -> CATEGORY
# ============================================================

labels = labels.merge(
    anomaly_types[
        ["ID", "Category"]
    ],
    on="ID",
    how="left"
)


# ============================================================
# 8. KEEP ONLY OUR 9 CHANNELS
# ============================================================

labels = labels[
    labels["Channel"].isin(
        CHANNEL_NAMES
    )
].copy()


# ============================================================
# 9. LOAD FUNCTION
# ============================================================

def load_channel(zip_path):

    with zipfile.ZipFile(
        zip_path,
        "r"
    ) as z:

        files = z.namelist()

        if not files:
            raise ValueError(
                f"No file found in {zip_path}"
            )

        with z.open(
            files[0]
        ) as f:

            df = pickle.load(f)

    return df


# ============================================================
# 10. PROCESS EACH CHANNEL
# ============================================================

for channel in CHANNEL_NAMES:

    print("\n========================================")
    print("Processing:", channel)
    print("========================================")

    zip_path = os.path.join(
        CHANNEL_DIR,
        channel + ".zip"
    )

    if not os.path.exists(zip_path):

        raise FileNotFoundError(
            f"Missing file: {zip_path}"
        )


    # --------------------------------------------------------
    # Load raw telemetry
    # --------------------------------------------------------

    df = load_channel(
        zip_path
    )

    print(
        "Raw rows:",
        len(df)
    )


    # --------------------------------------------------------
    # Timestamp preparation
    # --------------------------------------------------------

    df.index = pd.to_datetime(
        df.index,
        utc=True
    )

    df = df.sort_index()

    df = df[
        ~df.index.duplicated(
            keep="last"
        )
    ]


    # --------------------------------------------------------
    # Value column
    # --------------------------------------------------------

    value_column = df.columns[0]


    # --------------------------------------------------------
    # HARD STATE CHECK
    # --------------------------------------------------------

    states = set(
        df[value_column]
        .dropna()
        .unique()
    )

    allowed = {
        "value_0",
        "value_1"
    }

    unexpected = states - allowed

    if unexpected:

        raise ValueError(
            f"{channel} contains unexpected states: "
            f"{unexpected}"
        )


    print(
        "States:",
        states
    )


    # --------------------------------------------------------
    # Convert value_0/value_1 -> 0/1
    # --------------------------------------------------------

    values = df[
        value_column
    ].map({
        "value_0": 0,
        "value_1": 1
    }).astype(
        np.float32
    )


    # --------------------------------------------------------
    # Create series
    # --------------------------------------------------------

    series = pd.Series(
        values.to_numpy(),
        index=df.index
    )


    # --------------------------------------------------------
    # 1-minute Zero Order Hold
    # --------------------------------------------------------

    aligned = series.reindex(
        timeline,
        method="ffill"
    )


    # IMPORTANT:
    # Do NOT fill initial NaN with 0.
    #
    # NaN = no actual telemetry reading existed yet.
    #
    # value_0 = 0
    # value_1 = 1


    # --------------------------------------------------------
    # Create channel-specific anomaly label
    # --------------------------------------------------------

    channel_labels = labels[
        labels["Channel"] == channel
    ]


    anomaly_class = np.zeros(
        len(timeline),
        dtype=np.int8
    )


    # --------------------------------------------------------
    # Priority:
    #
    # Communication Gap = 3
    # Rare Event        = 2
    # Anomaly           = 1
    #
    # Stronger category overwrites weaker category.
    # --------------------------------------------------------

    for category in [
        "Communication Gap",
        "Rare Event",
        "Anomaly"
    ]:

        subset = channel_labels[
            channel_labels["Category"] == category
        ]

        class_number = CATEGORY_TO_CLASS[
            category
        ]


        for row in subset.itertuples():

            start_idx = timeline.searchsorted(
                row.StartTime,
                side="left"
            )

            end_idx = timeline.searchsorted(
                row.EndTime,
                side="right"
            )


            if end_idx <= start_idx:
                continue


            anomaly_class[
                start_idx:end_idx
            ] = class_number


    # --------------------------------------------------------
    # Build individual CSV
    # --------------------------------------------------------

    output_file = os.path.join(
        OUTPUT_DIR,
        channel + ".csv"
    )


    # --------------------------------------------------------
    # Write in chunks
    # --------------------------------------------------------

    CHUNK_SIZE = 100_000

    if os.path.exists(
        output_file
    ):
        os.remove(
            output_file
        )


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


        chunk = pd.DataFrame({

            "timestamp":
                timeline[
                    start:end
                ].strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),

            channel:
                aligned.iloc[
                    start:end
                ].to_numpy(),

            "anomaly_class":
                anomaly_class[
                    start:end
                ]
        })


        chunk.to_csv(
            output_file,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False
        )


        first_chunk = False

        del chunk

        gc.collect()


    # --------------------------------------------------------
    # Print label distribution
    # --------------------------------------------------------

    unique, counts = np.unique(
        anomaly_class,
        return_counts=True
    )


    print("\nLabel distribution:")

    for value, count in zip(
        unique,
        counts
    ):

        if value == 0:
            name = "Normal"

        elif value == 1:
            name = "Anomaly"

        elif value == 2:
            name = "Rare Event"

        else:
            name = "Communication Gap"


        print(
            f"{value} = {name:20s} : "
            f"{count:,}"
        )


    print(
        "\nCreated:",
        output_file
    )


    # --------------------------------------------------------
    # Free memory
    # --------------------------------------------------------

    del df
    del values
    del series
    del aligned
    del anomaly_class
    del channel_labels

    gc.collect()


# ============================================================
# FINAL
# ============================================================

print("\n========================================")
print("ALL CHANNEL CSVs CREATED")
print("========================================")

print(
    "Location:",
    OUTPUT_DIR
)

print("\nFiles:")

for channel in CHANNEL_NAMES:

    print(
        " ",
        channel + ".csv"
    )