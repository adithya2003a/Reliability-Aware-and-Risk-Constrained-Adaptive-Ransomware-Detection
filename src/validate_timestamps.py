
import pandas as pd
from pathlib import Path

manifest_path = Path("outputs/ransmap_manifest.csv")

df = pd.read_csv(manifest_path)

streams = [
    "ata_read",
    "ata_write",
    "mem_read",
    "mem_write",
    "mem_readwrite",
    "mem_exec",
]

results = []

for _, row in df.iterrows():

    first_timestamps = []
    last_timestamps = []

    for stream in streams:

        first = row[f"{stream}_first_timestamp_ns"]
        last = row[f"{stream}_last_timestamp_ns"]

        if pd.notna(first) and pd.notna(last):
            first_timestamps.append(int(first))
            last_timestamps.append(int(last))

    if not first_timestamps:
        continue

    recording_start = min(first_timestamps)
    recording_end = max(last_timestamps)

    duration = (
        recording_end - recording_start
    ) / 1_000_000_000

    results.append({
        "recording_id": row["recording_id"],
        "category": row["category"],
        "duration_seconds": duration,
    })

duration_df = pd.DataFrame(results)

print("\nRECORDING DURATION SUMMARY")
print("===========================")

print("Recordings analysed:", len(duration_df))

print("\nDuration statistics (seconds):")
print(duration_df["duration_seconds"].describe())

print("\nShortest recordings:")
print(
    duration_df.nsmallest(5, "duration_seconds")
    .to_string(index=False)
)

print("\nLongest recordings:")
print(
    duration_df.nlargest(5, "duration_seconds")
    .to_string(index=False)
)

print("\nRecordings shorter than 30 seconds:")
print(
    (duration_df["duration_seconds"] < 30).sum()
)

print("\nRecordings with invalid duration:")
print(
    (duration_df["duration_seconds"] <= 0).sum()
)

output_path = Path("outputs/recording_durations.csv")
duration_df.to_csv(output_path, index=False)

print(f"\nSaved duration report: {output_path}")
