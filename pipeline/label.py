import pandas as pd

file = "research_dataset_final.csv"

df = pd.read_csv(file, usecols=["anomaly_class"])

counts = df["anomaly_class"].value_counts().sort_index()

print("\nLABEL COUNTS")
print("============")

labels = {
    0: "Normal",
    1: "Anomaly",
    2: "Rare Event",
    3: "Communication Gap"
}

for label, name in labels.items():
    count = counts.get(label, 0)
    percentage = count / len(df) * 100

    print(
        f"{label} = {name:20s} : "
        f"{count:,} rows ({percentage:.4f}%)"
    )

print("\nTOTAL ROWS:", len(df))